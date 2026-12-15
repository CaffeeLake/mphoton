"""Inkling-2-Mini through vLLM (NVFP4 kept packed) as the PHOTON token level.

Inference only. The engine lives in this process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``)
so the embedding table is reachable and the Inkling2 ``enable_prompt_embeds``
refusal can be patched out. Each token chunk is one vLLM request in *mixed*
prompt mode: ``R_1`` converter rows as ``prompt_embeds`` (``is_token_ids=False``)
followed by the already-known tokens of the chunk as ids; the engine then decodes
``n_new`` tokens. Many sequences = many requests in one ``generate`` call.

Prefix caching is disabled: cached blocks are keyed by token ids and the
placeholder ids under the embedding rows would alias.

``logits`` is not available and ``decode``/``decode_step`` serve only the ``llm_encoder`` path
(latent rows in, final hidden states out); token-level decoding goes through ``generate_chunk``.
Drive the model with ``PhotonModel.generate(..., chunked=True)`` or ``PhotonEngine``.
"""

from __future__ import annotations

import os
import re

import torch

from .backbone import Backbone, Sampler


def mem_available_gib() -> float:
    m = re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())
    return int(m.group(1)) / 2**20


def _patch_prompt_embeds_refusal():
    from vllm.models.inkling2.nvidia import model as m

    cls = m.Inkling2ForConditionalGeneration
    if getattr(cls, "_photon_patched", False):
        return
    orig = cls.__init__

    def __init__(self, *, vllm_config, prefix=""):
        mc = vllm_config.model_config
        flag = mc.enable_prompt_embeds
        mc.enable_prompt_embeds = False      # the check is the only consumer during __init__
        try:
            orig(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            mc.enable_prompt_embeds = flag

    cls.__init__ = __init__
    cls._photon_patched = True


def reach_model(llm):
    for path in ("engine_core.engine_core.model_executor.driver_worker.model_runner.model",
                 "engine_core.model_executor.driver_worker.model_runner.model",
                 "model_executor.driver_worker.model_runner.model"):
        node = llm.llm_engine
        try:
            for part in path.split("."):
                node = getattr(node, part)
            return node
        except AttributeError:
            continue
    raise RuntimeError("cannot find vLLM's model object; print dir(llm.llm_engine)")


class InklingVLLMBackbone(Backbone):
    trainable = False

    def __init__(self, model_id: str = "../Inkling-2-Mini-Uncensored-V1", max_model_len: int = 4096,
                 gpu_memory_utilization: float | None = None, max_num_seqs: int = 64,
                 kv_headroom_gib: float = 6.0, enforce_eager: bool = False,
                 kv_cache_memory_bytes: int | None = None, block_size: int | None = None,
                 lora_path: str | None = None, max_lora_rank: int = 64, kvmem_state: dict | None = None,
                 kv_slots: int = 0, kv_rank: int = 256, kv_mass: float = 16.0, kv_latent_dim: int = 1024):
        super().__init__()
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        _patch_prompt_embeds_refusal()
        from vllm import LLM, SamplingParams

        extra = {}
        self.lora_request = None
        if lora_path is not None:
            from vllm.lora.request import LoRARequest
            extra.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
            self.lora_request = LoRARequest("mphoton", 1, str(lora_path))
        if block_size is not None:
            # smaller KV pages: the token window is R_1 + C_1 (~20) tokens, vLLM's default 64-token
            # pages for the attention groups waste ~3/4 of every window's allocation
            extra["block_size"] = int(block_size)
        if kv_cache_memory_bytes is not None:
            # explicit KV pool (vLLM's --kv-cache-memory-bytes); gpu_memory_utilization is then ignored by vLLM
            extra["kv_cache_memory_bytes"] = int(kv_cache_memory_bytes)
        if gpu_memory_utilization is None:
            # fraction of *total* memory vLLM may hold: weights (~20 GiB) + KV + headroom, bounded by
            # what is available right now (MemAvailable is the honest figure on this unified machine)
            total = torch.cuda.get_device_properties(0).total_memory / 2**30
            want = 20 + kv_headroom_gib
            avail = mem_available_gib() - 4
            gpu_memory_utilization = max(0.15, min(want, avail) / total)
        self.llm = LLM(model=model_id, trust_remote_code=True, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, max_num_seqs=max_num_seqs,
                       attention_backend="TRITON_ATTN", limit_mm_per_prompt={"image": 0, "video": 0},
                       skip_mm_profiling=True, enable_prompt_embeds=True, enable_prefix_caching=False,
                       enforce_eager=enforce_eager, **extra)
        self.SamplingParams = SamplingParams
        self.model = reach_model(self.llm)
        self.text = self.model.model
        self.dim = self.text.embed_tokens.weight.shape[1]
        self.enc_dim = self.dim
        self.vocab_size = self.llm.llm_engine.model_config.hf_config.text_config.vocab_size
        self.model_dtype = self.text.embed_tokens.weight.dtype
        self.temperature = 0.0
        self.kv_cfg = self.llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_config
        self.kvmem = None
        if kv_slots > 0:
            from . import kvmem as K, vllm_kvmem as VK
            tc = self.llm.llm_engine.model_config.hf_config.text_config
            self.kvmem = K.KVMemProjector(kv_latent_dim, tc.num_hidden_layers, tc.num_key_value_heads,
                                          tc.num_attention_heads, tc.head_dim, slots=kv_slots, mass=kv_mass, rank=kv_rank).cuda()
            if kvmem_state:
                self.kvmem.load_state_dict({k: v.float() for k, v in kvmem_state.items()})
            runner = self.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner
            VK.install(runner)
            VK.set_spec(tc.num_hidden_layers, tc.num_key_value_heads, tc.num_attention_heads, tc.head_dim, kv_slots,
                        torch.device("cuda"), self.model_dtype)
            self.vllm_kvmem = VK

    # -- embeddings ---------------------------------------------------------
    # NOTE: adapters trained with `encoder_layers > 0` (mid-layer X^(0)) need the HF backbone for
    # the encoder side; vLLM exposes no partial forward. PhotonEngine refuses such adapters.
    @torch.no_grad()
    def encoder_embed(self, ids):
        shape = ids.shape
        return self.text.embed_input_ids(ids.reshape(-1).to(self.text.embed_tokens.weight.device)).view(*shape, -1)

    decoder_embed = encoder_embed

    def decoder_embed_scale(self):
        return self.text.embed_norm.weight.detach().float().cpu()

    @torch.no_grad()
    def kvmem_rows(self, latent: torch.Tensor):
        """Per-request slot rows (K (L, n_kv, S, hd), V, bias (L, H, S)) for one sequence's level-1 latent (D,)."""
        rows = self.kvmem_rows_many(latent[None])
        return None if rows is None else rows[0]

    @torch.no_grad()
    def kvmem_rows_many(self, latents: torch.Tensor):
        """Slot rows for several sequences at once: latents (n, D) -> list of n (K, V, bias) tuples.
        One projector pass per layer for the whole batch (the engine starts the chunks of all sequences
        that closed one in the same step together)."""
        if self.kvmem is None:
            return None
        lat = latents.float().cuda()
        Ks, Vs, Bs = [], [], []
        for l in range(self.kvmem.n_layers):
            k, v, b = self.kvmem.layer_kv(lat, l)
            Ks.append(k); Vs.append(v); Bs.append(b)
        K = torch.stack(Ks, 1); V = torch.stack(Vs, 1); B = torch.stack(Bs)       # (n, L, n_kv, S, hd), (L, H, S)
        return [(K[i], V[i], B) for i in range(lat.shape[0])]

    # -- chunk generation ---------------------------------------------------
    def sampling(self, n_new: int):
        return self.SamplingParams(max_tokens=n_new, min_tokens=n_new, ignore_eos=True,
                                   temperature=self.temperature, skip_special_tokens=False, detokenize=False)

    @torch.no_grad()
    def generate_chunk(self, prefix: torch.Tensor, known: torch.Tensor, n_new: int,
                       sampler: Sampler | None = None) -> torch.Tensor:
        B, R, _ = prefix.shape
        r = known.shape[1]
        device = known.device
        prefix = prefix.to(self.model_dtype).cpu()
        known = known.cpu().tolist()
        reqs = []
        for b in range(B):
            embeds = prefix[b]
            if r:
                embeds = torch.cat([embeds, torch.zeros(r, self.dim, dtype=prefix.dtype)], 0)
            reqs.append({"prompt_embeds": embeds, "prompt_token_ids": [0] * R + known[b],
                         "prompt_is_token_ids": [False] * R + [True] * r})
        outs = self.llm.generate(reqs, self.sampling(n_new), use_tqdm=False, lora_request=self.lora_request)
        ids = [list(o.outputs[0].token_ids)[:n_new] for o in outs]
        assert all(len(x) == n_new for x in ids), [len(x) for x in ids]
        return torch.tensor(ids, dtype=torch.long, device=device)

    @torch.no_grad()
    def generate_vanilla(self, prompt_ids: torch.Tensor, n_new: int) -> torch.Tensor:
        reqs = [{"prompt_token_ids": row} for row in prompt_ids.cpu().tolist()]
        outs = self.llm.generate(reqs, self.sampling(n_new), use_tqdm=False)
        return torch.tensor([list(o.outputs[0].token_ids)[:n_new] for o in outs], dtype=torch.long)

    # -- top-level encoder through the LLM (llm_encoder variant) --------------
    class _LatentCache:
        """The vLLM backbone keeps no KV across calls for this path; the cache is the latent
        history itself and the LLM is re-run over it at every top-level step (O(M_L^2) total,
        M_L = T / meta_context, so cheap: 64k tokens = 1k latents)."""

        def __init__(self):
            self.latents: torch.Tensor | None = None   # (B, n, dim) bf16

        @property
        def seq_len(self):
            return 0 if self.latents is None else self.latents.shape[1]

        def num_bytes(self):
            return 0 if self.latents is None else self.latents.numel() * self.latents.element_size()

    def new_cache(self):
        return self._LatentCache()

    @torch.no_grad()
    def decode_step(self, embeds: torch.Tensor, cache: "_LatentCache") -> torch.Tensor:
        """Append latents (B, s, dim) and return the LLM's final hidden states for them (B, s, dim)."""
        embeds = embeds.to(self.model_dtype)
        cache.latents = embeds if cache.latents is None else torch.cat([cache.latents, embeds], 1)
        full = cache.latents
        B, n, _ = full.shape
        hidden = self._hidden_for_embeds([full[b].cpu() for b in range(B)])   # list of (n, dim)
        return torch.stack([h[-embeds.shape[1]:] for h in hidden]).to(embeds.device)

    @torch.no_grad()
    def decode(self, embeds: torch.Tensor) -> torch.Tensor:
        B = embeds.shape[0]
        hidden = self._hidden_for_embeds([embeds[b].to(self.model_dtype).cpu() for b in range(B)])
        return torch.stack(hidden).to(embeds.device)

    def _hidden_for_embeds(self, rows: list[torch.Tensor]) -> list[torch.Tensor]:
        """Run pure-embedding prompts and capture the final hidden state of every position via a
        forward hook on the inner model (vLLM returns no hidden states itself). One request per row,
        all in one engine call; the hook sees the flattened batch, split by the request lengths."""
        captured = []
        # hook the *outer* model: its forward returns the full hidden-state tensor eagerly (the inner
        # model may run under a CUDA graph, whose replay does not fire module hooks)
        handle = self.model.register_forward_hook(lambda m, i, o: captured.append((o[0] if isinstance(o, tuple) else o).detach()))
        try:
            sp = self.SamplingParams(max_tokens=1, temperature=0.0, detokenize=False)
            reqs = [{"prompt_embeds": r} for r in rows]
            self.llm.generate(reqs, sp, use_tqdm=False)
        finally:
            handle.remove()
        # The engine is otherwise idle (this call owns it), so the captured steps are: one or more
        # prefill steps covering exactly sum(len) rows in request order, then decode steps of
        # len(rows) rows each. Take rows until the prompt total is reached.
        total = sum(r.shape[0] for r in rows)
        flat = torch.cat([c for c in captured if c.dim() == 2], 0) if captured else None
        assert flat is not None and flat.shape[0] >= total, (None if flat is None else flat.shape, total)
        # CUDA-graph padding: a padded prefill step has more rows than tokens; rows beyond the
        # real tokens sit at the end of each step, so taking the first `total` rows stays correct
        # only if the prompt rows were not split across padded steps. Guard: lengths must fit one step.
        flat = flat[:total]
        out, off = [], 0
        for r in rows:
            out.append(flat[off: off + r.shape[0]].clone()); off += r.shape[0]
        return out

    # -- memory accounting --------------------------------------------------
    @staticmethod
    def estimate_kv_bytes_per_token(model_id: str) -> int:
        """Upper bound of vLLM's per-token KV footprint for this checkpoint, from its config only
        (needed before the engine exists). Every layer *execution* (24 layers, 12 of them 3x) caches
        K/V (bf16) and the 4 short-conv states; vLLM pads these into 2 MiB pages, which is what
        ``kv_groups()`` reports exactly once the engine is up."""
        import json
        from pathlib import Path
        cfg = json.loads((Path(model_id) / "config.json").read_text())["text_config"]
        loop = cfg.get("loop_config") or {}
        execs = cfg["num_hidden_layers"] + (loop.get("core_end", 0) - loop.get("core_start", 0)) * (loop.get("num_passes", 1) - 1)
        kv = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
        conv = 4 * cfg["hidden_size"] * 2
        return execs * (kv + conv)

    def kv_capacity_tokens(self) -> int:
        """Tokens the live pool can hold, by the smallest group (whole blocks)."""
        pool = self.llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
        blocks = pool.num_gpu_blocks // len(self.kv_cfg.kv_cache_groups)
        return min(blocks * g.block_size for g in self.kv_cfg.kv_cache_groups)

    def kv_groups(self):
        """[(group block_size, bytes per block across the group's layers, n_layers, sliding_window)]."""
        out = []
        for g in self.kv_cfg.kv_cache_groups:
            spec = next(iter(g.distinct_specs))
            reach = g.sliding_window_reach            # 0 = full attention
            out.append((g.block_size, g.page_size_bytes, len(g.layer_names), reach or None, type(spec).__name__))
        return out

    def kv_bytes_for_sequence(self, n_tokens: int) -> int:
        """KV bytes vLLM holds for one sequence of ``n_tokens`` at the end of decoding: whole blocks;
        sliding-window groups keep ``reach`` tokens plus the block being written (vLLM frees the rest)."""
        total = 0
        for block, page, _, reach, _ in self.kv_groups():
            kept = n_tokens if reach is None else min(n_tokens, reach + block)
            total += -(-kept // block) * page
        return total

    def kv_bytes_allocated(self) -> int:
        """Bytes of KV blocks currently in use by the engine (peak over a run must be sampled)."""
        sched = self.llm.llm_engine.engine_core.engine_core.scheduler
        mgr = sched.kv_cache_manager
        pool = mgr.block_pool
        used = pool.num_gpu_blocks - pool.get_num_free_blocks()
        return used * self.kv_cfg.kv_cache_groups[0].page_size_bytes   # uniform page size across groups
