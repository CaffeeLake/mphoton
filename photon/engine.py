"""PhotonEngine: serve a PHOTON adapter on top of the frozen, still-quantised LLM in vLLM.

The LLM never sees more than one token chunk at a time. Every chunk is a vLLM
request whose prompt is ``R_1`` embedding rows (converter output, passed as
``prompt_embeds``) followed by the tokens already in the chunk; vLLM decodes the
rest of the chunk. Sequences are *not* in lockstep: the engine is stepped
continuously, a sequence whose chunk finished immediately gets its hierarchy
updated (RecGen or HierGen) and its next chunk request queued, while the others
keep decoding. EOS / stop tokens end a sequence mid-chunk.

Memory: vLLM's KV cache holds at most ``R_1 + C_1`` tokens per active sequence,
whatever the prompt length; the context lives in the hierarchy's own caches
(``GenState``), which are plain torch tensors in this process.

Overlap: vLLM schedules asynchronously (the forward of step N+1 is already on the GPU
when ``step()`` returns the tokens of step N), so the engine must never synchronise
with the GPU between steps: generated ids are kept on the host until a chunk closes,
the per-token hierarchy update is a list append, and the one host<->device round trip
(the converter prefix handed to vLLM as ``prompt_embeds``) happens once per chunk for
all sequences that closed a chunk in the same step. ``timing()`` reports host time.

  engine = PhotonEngine.from_adapter("models/photon-ink16x4-s1700")
  for req_id, new_ids, finished in engine.run([...]): ...
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import torch

from .export import load_adapter
from .inkling_vllm import InklingVLLMBackbone
from .model import GenState, PhotonModel


@dataclass
class GenParams:
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int | None = None
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    mode: str = "rec"            # "rec" (RecGen) | "hier" (HierGen)


@dataclass
class Seq:
    req_id: str
    params: GenParams
    state: GenState
    prompt_len: int
    generated: list[int] = field(default_factory=list)
    sub_id: str | None = None          # current vLLM request id
    sub_seen: int = 0                  # tokens of the current sub-request already consumed
    sub_budget: int = 0
    finished: bool = False
    finish_reason: str | None = None
    t_start: float = field(default_factory=time.time)
    t_first: float | None = None


class PhotonEngine:
    def __init__(self, model: PhotonModel, backbone: InklingVLLMBackbone, eos_token_id: int | None,
                 max_total_tokens: int | None = None):
        self.max_total_tokens = max_total_tokens
        self.model = model
        self.backbone = backbone
        self.llm_engine = backbone.llm.llm_engine
        self.SamplingParams = backbone.SamplingParams
        self.eos_token_id = eos_token_id
        self.seqs: dict[str, Seq] = {}
        self.sub_to_seq: dict[str, str] = {}
        self._ids = itertools.count()
        self.C1, self.R1 = model.C(1), model.R(1)
        self.t_engine = self.t_hier = 0.0
        self.n_steps = 0
        self.device = next(p for n, p in model.named_parameters() if not n.startswith("backbone.")).device

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_adapter(cls, adapter_dir: str | Path, max_num_seqs: int = 128, kv_headroom_gib: float = 4.0,
                     max_model_len: int | None = None, enforce_eager: bool = False,
                     max_total_tokens: int | None = None, kv_cache_memory_bytes: int | None = None,
                     block_size: int | None = None, max_latent_context: int = 65536) -> "PhotonEngine":
        """``max_total_tokens`` (SGLang's --max-total-tokens): cap on context tokens (prompt + max_tokens,
        reserved at admission) summed over live sequences; also sizes vLLM's KV pool so that it holds one
        token window per possible live sequence, unless ``kv_cache_memory_bytes`` is given explicitly."""
        cfg, weights, meta = load_adapter(adapter_dir)
        if getattr(cfg, "encoder_layers", 0):
            raise NotImplementedError("adapter uses mid-layer encoder input (encoder_layers > 0); the vLLM backbone "
                                      "cannot compute it - use the HF backbone (eval.py / --photon-backend hf)")
        window = cfg.prefix_lens[0] + cfg.chunk_sizes[0]
        kvm = {k[len("kvmem."):]: v for k, v in weights.items() if k.startswith("kvmem.")}
        weights = {k: v for k, v in weights.items() if not k.startswith("kvmem.")}
        if getattr(cfg, "llm_encoder", False) and getattr(cfg, "llm_encoder_layers", 0):
            raise NotImplementedError("adapter uses a partial-layer LLM encoder (llm_encoder_layers > 0); HF backbone only")
        if getattr(cfg, "llm_encoder", False):
            # the LLM also runs over the top-level latent stream: one position per meta-context,
            # so the engine must admit prompts of (context / meta_context) latents
            lvl = getattr(cfg, "llm_encoder_level", 0) or cfg.num_levels
            max_model_len = max(max_model_len or 0, window + 16, (max_latent_context // cfg.cumulative_chunk(lvl)) + 16)
        if max_total_tokens is not None and kv_cache_memory_bytes is None:
            # the LLM holds at most `window` tokens per live sequence; blocks are up to 64 tokens, so
            # budget one 64-token block per sequence, for as many sequences as the token cap allows
            n_seqs = max(1, min(max_num_seqs, max_total_tokens // window))
            per_tok = InklingVLLMBackbone.estimate_kv_bytes_per_token(meta["base_model"])
            page = block_size or 64
            kv_cache_memory_bytes = n_seqs * -(-window // page) * page * per_tok + 256 * 2**20
        backbone = InklingVLLMBackbone(meta["base_model"], max_model_len=max_model_len or max(64, window + 16),
                                       max_num_seqs=max_num_seqs, kv_headroom_gib=kv_headroom_gib,
                                       enforce_eager=enforce_eager, kv_cache_memory_bytes=kv_cache_memory_bytes,
                                       block_size=block_size, lora_path=meta.get("lora_path"),
                                       max_lora_rank=max(16, int(meta.get("lora", {}).get("rank", 16))),
                                       kvmem_state=kvm or None, kv_slots=getattr(cfg, "kv_slots", 0),
                                       kv_rank=getattr(cfg, "kv_rank", 256), kv_mass=getattr(cfg, "kv_mass", 16.0),
                                       kv_latent_dim=cfg.dims[1])
        model = PhotonModel(cfg, backbone)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected, unexpected[:5]
        assert all(k.startswith("backbone.") for k in missing), missing[:5]
        for n, p in model.named_parameters():
            if not n.startswith("backbone."):
                p.data = p.data.to("cuda", torch.bfloat16)
        model.eval()
        eos = backbone.llm.llm_engine.model_config.hf_config.eos_token_id
        eng = cls(model, backbone, eos if isinstance(eos, int) else None, max_total_tokens=max_total_tokens)
        eng.meta = meta
        eng.window = window
        return eng

    # ------------------------------------------------------------- admission
    def reserved_tokens(self) -> int:
        """Context tokens reserved by live sequences (prompt + max_tokens each)."""
        return sum(s.prompt_len + s.params.max_tokens for s in self.seqs.values() if not s.finished)

    def fits(self, prompt_len: int, params: GenParams) -> bool:
        if self.max_total_tokens is None:
            return True
        return self.reserved_tokens() + prompt_len + params.max_tokens <= self.max_total_tokens

    def too_large(self, prompt_len: int, params: GenParams) -> bool:
        """A request that could never be admitted, even on an idle engine."""
        return self.max_total_tokens is not None and prompt_len + params.max_tokens > self.max_total_tokens

    @property
    def tokenizer(self):
        return self.backbone.llm.get_tokenizer()

    # --------------------------------------------------------------- requests
    def add_request(self, prompt_ids: list[int], params: GenParams, req_id: str | None = None) -> str:
        req_id = req_id or f"photon-{next(self._ids)}"
        ids = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.model.init_state(ids, params.mode)
        state.tokens_in_chunk = [t.cpu() for t in state.tokens_in_chunk]   # engine states keep open-chunk ids on the host
        seq = Seq(req_id=req_id, params=params, state=state, prompt_len=len(prompt_ids))
        self.seqs[req_id] = seq
        self._start_chunks([seq])
        return req_id

    def abort(self, req_id: str) -> None:
        seq = self.seqs.pop(req_id, None)
        if seq and seq.sub_id:
            self.llm_engine.abort_request([seq.sub_id])
            self.sub_to_seq.pop(seq.sub_id, None)

    def _start_chunks(self, seqs: list[Seq]) -> None:
        """Open the next token chunk of every sequence in ``seqs``: one converter pass and one
        host copy for all of them, then one vLLM request each."""
        todo: list[tuple[Seq, list[int], int]] = []
        for seq in seqs:
            remaining = seq.params.max_tokens - len(seq.generated)
            known = self.model.open_chunk_tokens(seq.state)[0].tolist()                  # r ids, host
            n_new = min(self.C1 - len(known), remaining)
            if n_new <= 0:
                self._finish(seq, "length")
            else:
                todo.append((seq, known, n_new))
        if not todo:
            return
        kvmem = getattr(self.backbone, "kvmem", None) is not None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = torch.cat([self.model._cond1(seq.state) for seq, _, _ in todo], 0)   # (n, D_1)
            prefix = self.model.converter(1)(cond.unsqueeze(1))[:, 0].to(self.backbone.model_dtype)   # (n, R, dim)
            rows = self.backbone.kvmem_rows_many(cond) if kvmem else None
        prefix = prefix.cpu()                                                             # the one sync per chunk
        for i, (seq, known, n_new) in enumerate(todo):
            p = seq.params
            r = len(known)
            embeds = prefix[i] if r == 0 else torch.cat([prefix[i], torch.zeros(r, prefix.shape[2], dtype=prefix.dtype)], 0)
            prompt = {"prompt_embeds": embeds, "prompt_token_ids": [0] * self.R1 + known,
                      "prompt_is_token_ids": [False] * self.R1 + [True] * r}
            stops = list(p.stop_token_ids)
            if not p.ignore_eos and self.eos_token_id is not None and self.eos_token_id not in stops:
                stops.append(self.eos_token_id)
            # ignore_eos: suppress EOS inside the chunk (min_tokens), as the lockstep path does, instead of
            # sampling and ignoring it, which would feed <|content_model_end_sampling|> tokens into the hierarchy
            sp = self.SamplingParams(max_tokens=n_new, min_tokens=n_new if p.ignore_eos else 0,
                                     temperature=p.temperature, top_p=p.top_p, top_k=p.top_k,
                                     seed=p.seed, stop_token_ids=stops or None, ignore_eos=p.ignore_eos,
                                     skip_special_tokens=False, detokenize=False)
            sub_id = f"{seq.req_id}/c{len(seq.generated) // self.C1}"
            if rows is not None:
                self.backbone.vllm_kvmem.register_rows(sub_id, rows[i])
            self.llm_engine.add_request(sub_id, prompt, sp, lora_request=self.backbone.lora_request)
            seq.sub_id, seq.sub_seen, seq.sub_budget = sub_id, 0, n_new
            self.sub_to_seq[sub_id] = seq.req_id

    def _start_chunk(self, seq: Seq) -> None:
        self._start_chunks([seq])

    def _finish(self, seq: Seq, reason: str) -> None:
        seq.finished, seq.finish_reason = True, reason
        if seq.sub_id:
            self.sub_to_seq.pop(seq.sub_id, None)
            seq.sub_id = None

    # ------------------------------------------------------------------- step
    def has_unfinished(self) -> bool:
        return any(not s.finished for s in self.seqs.values())

    def step(self) -> list[tuple[str, list[int], bool]]:
        """One vLLM step; returns (req_id, new token ids, finished) for sequences that progressed."""
        if not self.llm_engine.has_unfinished_requests():
            return []
        events: list[tuple[str, list[int], bool]] = []
        t0 = time.time()
        outs = self.llm_engine.step()
        self.t_engine += time.time() - t0
        t0 = time.time()
        progressed: list[tuple] = []
        for out in outs:
            req_id = self.sub_to_seq.get(out.request_id)
            if req_id is None:
                continue
            seq = self.seqs[req_id]
            toks = list(out.outputs[0].token_ids)
            new = toks[seq.sub_seen:]
            seq.sub_seen = len(toks)
            if new:
                if seq.t_first is None:
                    seq.t_first = time.time()
                seq.generated.extend(new)
            progressed.append((seq, new, out))
        # hierarchy update for every sequence that produced tokens this step, batched where the states agree.
        # Ids stay on the host (a device tensor here would wait for the forward vLLM already has in flight).
        todo = [(seq, new) for seq, new, _ in progressed if new]
        if todo:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.model.push_tokens_many([s.state for s, _ in todo],
                                            [torch.tensor(n, dtype=torch.long)[None] for _, n in todo])
        to_start: list[Seq] = []
        for seq, new, out in progressed:
            if out.finished:
                self.sub_to_seq.pop(out.request_id, None)
                if getattr(self.backbone, "kvmem", None) is not None:
                    self.backbone.vllm_kvmem.drop_rows(out.request_id)
                seq.sub_id = None
                stop_hit = (out.outputs[0].finish_reason == "stop") or (
                    bool(new) and not seq.params.ignore_eos and new[-1] == self.eos_token_id)
                if stop_hit:
                    self._finish(seq, "stop")
                elif len(seq.generated) >= seq.params.max_tokens:
                    self._finish(seq, "length")
                else:
                    to_start.append(seq)
        if to_start:
            self._start_chunks(to_start)
        for seq, new, out in progressed:
            if new or seq.finished:
                events.append((seq.req_id, new, seq.finished))
        self.t_hier += time.time() - t0
        self.n_steps += 1
        return events

    def timing(self) -> dict:
        """Host-side time per step: inside ``llm_engine.step()`` and in the engine's own bookkeeping /
        hierarchy update. Both overlap the GPU (vLLM's forward of the next step runs meanwhile), so they
        bound the throughput only when their sum exceeds the GPU time of a step."""
        n = max(1, self.n_steps)
        return {"steps": self.n_steps, "engine_ms_per_step": 1000 * self.t_engine / n,
                "hierarchy_ms_per_step": 1000 * self.t_hier / n}

    def run(self, prompts: list[list[int]], params: GenParams | list[GenParams]) -> Iterator[tuple[str, list[int], bool]]:
        """Submit all prompts, then yield events until every sequence has finished."""
        plist = params if isinstance(params, list) else [params] * len(prompts)
        ids = [self.add_request(p, pr) for p, pr in zip(prompts, plist)]
        pending = set(ids)
        while pending:
            for ev in self.step():
                yield ev
                if ev[2]:
                    pending.discard(ev[0])
            if pending and not self.llm_engine.has_unfinished_requests():
                raise RuntimeError("engine idle with pending sequences")

    def generate(self, prompts: list[list[int]], params: GenParams | list[GenParams]) -> list[Seq]:
        ids = []
        for ev in self.run(prompts, params):
            pass
        return [self.seqs[r] for r in list(self.seqs)[-len(prompts):]]

    def pop(self, req_id: str) -> Seq:
        return self.seqs.pop(req_id)

    # ---------------------------------------------------------------- memory
    def hierarchy_kv_bytes(self, req_id: str) -> int:
        d = self.seqs[req_id].state.cache_bytes(self.model)
        return d["encoder"] + d["decoder"]
