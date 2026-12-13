"""Long-context evaluation with cached, resumable results (mPHOTON vs vanilla Inkling-2-Mini).

Tasks
  ctxloss  teacher-forced token loss on long documents: mean loss per 1024-token position bin,
           and the *context-ablation delta*: loss of the last 512 tokens given the whole document
           minus given only the preceding 512 (a 1024-token window). The delta is the information
           the model extracts from everything before the last 1 KiB. No decoding.
  ruler    RULER-style synthetic tasks (photon/ruler.py): <= 64 decoded tokens per sample,
           recall of the expected strings.
  mc       long-context multiple choice (QuALITY, LongBench-v2; photon/mc.py) scored by the
           log-prob of the answer letter; --lengths gives the context budget, --n questions each.

Caching (as ../transformers/benchmark_refusal.py): one JSON per (task, model, fingerprint) under
``bench_cache/``; the fingerprint hashes everything that defines the sample set, results are
stored per sample id, a partial file is resumed, and ``report`` never touches the GPU. Each model
is evaluated in a child process so two engines are never resident at once.

  .venv/bin/python longeval.py --task ctxloss --models vanilla,models/mphoton-ink16x4-s2600 --lengths 4096,8192,16384 --n 16
  .venv/bin/python longeval.py --task ruler   --models vanilla,models/mphoton-ink16x4-s2600 --lengths 4096,8192 --n 20
  .venv/bin/python longeval.py report --task ruler --models vanilla,models/mphoton-ink16x4-s2600 --lengths 4096,8192 --n 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "bench_cache"
BASE_MODEL = "../Inkling-2-Mini-Uncensored-V1"
BIN = 1024
TAIL, WINDOW = 512, 1024


# ----------------------------------------------------------------------------- config / cache
def task_config(args) -> dict:
    cfg = {"task": args.task, "lengths": [int(x) for x in args.lengths.split(",")], "n": args.n, "seed": args.seed,
           "lang": args.lang}
    if args.task == "ctxloss":
        cfg.update({"bin": BIN, "tail": TAIL, "window": WINDOW, "docs": f"long_{args.lang}"})
    elif args.task == "mc":
        cfg.update({"subtasks": args.subtasks.split(","), "lengths": [max(int(x) for x in args.lengths.split(","))]})
    else:
        cfg.update({"subtasks": args.subtasks.split(",")})
    return cfg


def fingerprint(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def model_tag(model: str) -> str:
    if model == "vanilla":
        return "vanilla"
    meta = json.loads((Path(model) / "photon_config.json").read_text())
    return f"{Path(model).name}@{meta.get('step')}"


def cache_path(task: str, model: str, cfg: dict) -> Path:
    return CACHE_DIR / task / f"{model_tag(model)}__{fingerprint(cfg)}.json"


def load_cache(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def write_cache(path: Path, model: str, cfg: dict, results: dict, complete: bool, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": model, "model_tag": model_tag(model), "config": cfg,
                               "fingerprint": fingerprint(cfg), "complete": complete,
                               "written": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {}),
                               "results": results}, ensure_ascii=False))
    tmp.replace(path)


def expected_ids(cfg: dict) -> list[str]:
    if cfg["task"] == "ctxloss":
        return [f"{cfg['docs']}/{L}/{i}" for L in cfg["lengths"] for i in range(cfg["n"])]
    if cfg["task"] == "mc":
        return [f"{s}/{cfg['seed']}/{i}" for s in cfg["subtasks"] for i in range(cfg["n"])]
    return [f"{t}/{cfg['lang']}/{L}/{cfg['seed']}/{i}" for t in cfg["subtasks"] for L in cfg["lengths"]
            for i in range(cfg["n"])]


# ----------------------------------------------------------------------------- scorers
class VanillaScorer:
    """Vanilla Inkling through vLLM: prompt_logprobs for scoring, plain decoding for generation."""

    def __init__(self, max_len: int, max_num_seqs: int = 16):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        import torch
        from vllm import LLM, SamplingParams
        # KV: ~1 MiB/token (12 groups x 2 MiB pages). vLLM validates weights+KV against
        # `mem_get_info` free memory, which page cache deflates on this unified machine, so keep the
        # pool at <= 24 GiB (weights 20 + KV 24 + slack < ~50 GiB) and let gpu_memory_utilization match.
        kv_gib = min(24.0, max(8.0, max_num_seqs * (max_len + 128) * 1.1 / 1024))
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        self.llm = LLM(model=BASE_MODEL, trust_remote_code=True, max_model_len=max_len + 128,
                       kv_cache_memory_bytes=int(kv_gib * 2**30), gpu_memory_utilization=min(0.6, (24 + kv_gib) / total),
                       max_num_seqs=max_num_seqs, attention_backend="TRITON_ATTN",
                       limit_mm_per_prompt={"image": 0, "video": 0}, skip_mm_profiling=True, enable_prefix_caching=True)
        self.SP = SamplingParams
        self.tok = self.llm.get_tokenizer()
        self.name = "vanilla"

    def logprobs(self, ids: list[int]) -> np.ndarray:
        """log p(ids[t] | ids[<t]) for t >= 1, shape (T-1,)."""
        out = self.llm.generate([{"prompt_token_ids": ids}], self.SP(max_tokens=1, prompt_logprobs=0, detokenize=False),
                                use_tqdm=False)[0]
        lp = out.prompt_logprobs
        return np.array([lp[t][ids[t]].logprob for t in range(1, len(ids))], dtype=np.float64)

    def generate(self, prompts: list[list[int]], max_new: int) -> list[list[int]]:
        sp = self.SP(max_tokens=max_new, temperature=0.0, skip_special_tokens=False, detokenize=False)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outs]

    def candidate_logprobs(self, ids: list[int], cands: list[int]) -> list[float]:
        """log p(c | ids) for each candidate next token (prefix caching makes the 2nd+ cheap)."""
        sp = self.SP(max_tokens=1, prompt_logprobs=0, detokenize=False)
        outs = self.llm.generate([{"prompt_token_ids": ids + [c]} for c in cands], sp, use_tqdm=False)
        return [o.prompt_logprobs[-1][c].logprob for o, c in zip(outs, cands)]


class PhotonScorer:
    """mPHOTON adapter. Scoring: HF teacher-forced forward (``backend=hf``) or vLLM windows with
    prompt_logprobs (``backend=vllm``). Generation always through PhotonEngine (vLLM)."""

    def __init__(self, adapter: str, backend: str = "vllm", max_len: int = 16384):
        import torch
        self.torch = torch
        self.backend = backend
        self.name = model_tag(adapter)
        if backend == "hf":
            from photon.export import load_adapter
            from photon.inkling_hf import InklingHFBackbone
            from photon.model import PhotonModel
            cfg, weights, meta = load_adapter(adapter)
            bb = InklingHFBackbone(meta["base_model"], activation_checkpointing=False, encoder_layers=getattr(cfg, "encoder_layers", 0),
                                   lora_rank=getattr(cfg, "lora_rank", 0), lora_alpha=getattr(cfg, "lora_alpha", None) or None,
                                   kv_slots=getattr(cfg, "kv_slots", 0), kv_rank=getattr(cfg, "kv_rank", 256),
                                   kv_mass=getattr(cfg, "kv_mass", 16.0), kv_latent_dim=cfg.dims[1])
            kvm = {k[len("kvmem."):]: v for k, v in weights.items() if k.startswith("kvmem.")}
            self.model = PhotonModel(cfg, bb)
            self.model.load_state_dict({k: v for k, v in weights.items() if not k.startswith("kvmem.")}, strict=False)
            if meta.get("lora_tensors"):
                bb.load_lora(meta["lora_tensors"])
            if kvm and bb.kvmem is not None:
                bb.kvmem.load_state_dict({k: v.float() for k, v in kvm.items()})
            for n, p in self.model.named_parameters():
                if not n.startswith("backbone."):
                    p.data = p.data.to("cuda")
            self.model.eval()
            self.tok = __import__("transformers").AutoTokenizer.from_pretrained(meta["base_model"])
            self.engine = None
        else:
            from photon.engine import PhotonEngine
            self.engine = PhotonEngine.from_adapter(adapter, max_num_seqs=64, max_total_tokens=max_len * 8)
            self.model = self.engine.model
            self.tok = self.engine.tokenizer
        self.cfg = self.model.cfg

    def _trim(self, ids: list[int], keep_end: bool = False) -> list[int]:
        m = self.cfg.meta_context
        n = (len(ids) // m) * m
        return ids[len(ids) - n:] if keep_end else ids[:n]

    def candidate_logprobs(self, ids: list[int], cands: list[int]) -> list[float]:
        """log p(c | ids): hierarchy once over the (left-trimmed) prompt, then the distribution of the
        first token of the next chunk from a window holding only the converter prefix."""
        torch, model = self.torch, self.model
        ids = self._trim(ids, keep_end=True)
        x = torch.tensor(ids, device="cuda")[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = model.init_state(x, "rec")
            prefix = model.token_prefix(state)                                  # (1, R1, dim)
            if self.backend == "hf":
                hidden = model.backbone.decode(prefix)
                lp = torch.log_softmax(model.backbone.logits(hidden[:, -1]).float(), -1)[0]
                return [float(lp[c]) for c in cands]
        bb = self.engine.backbone
        R1 = model.R(1)
        pre = prefix[0].to(bb.model_dtype).cpu()
        reqs = [{"prompt_embeds": torch.cat([pre, torch.zeros(1, pre.shape[-1], dtype=pre.dtype)]),
                 "prompt_token_ids": [0] * R1 + [c], "prompt_is_token_ids": [False] * R1 + [True]} for c in cands]
        outs = bb.llm.generate(reqs, bb.SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)
        return [o.prompt_logprobs[R1][c].logprob for o, c in zip(outs, cands)]

    def logprobs(self, ids: list[int]) -> np.ndarray:
        torch = self.torch
        ids = self._trim(ids)
        x = torch.tensor(ids, device="cuda")[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self.backend == "hf":
                logits = self.model(x, return_logits=True).logits[0].float()          # (T, V): logits[t] predicts ids[t]
                lp = torch.log_softmax(logits, -1).gather(-1, x[0, :, None])[:, 0]
                return lp[1:].cpu().numpy().astype(np.float64)
            return self._vllm_logprobs(x)[1:]

    def _vllm_logprobs(self, x):
        """Every token's log-prob from vLLM: one request per level-1 window (chunk-parallel)."""
        torch, model, bb = self.torch, self.model, self.engine.backbone
        B, T = x.shape
        emb0 = bb.encoder_embed(x)
        A, X = model.encode(emb0)
        Xhat = {}
        for l in range(model.L, 1, -1):
            cond = model.shifted_cond(l, X[l] if l == model.L else Xhat[l])
            Xhat[l - 1] = model.decode_level(l, cond, A[l - 1])
        cond1 = model.shifted_cond(1, Xhat[1] if model.L > 1 else X[1])
        prefix = model.converter(1)(cond1)[0].to(bb.model_dtype).cpu()                # (M1, R1, dim)
        R1, C1 = model.R(1), model.C(1)
        chunks = x[0].view(-1, C1).cpu().tolist()
        reqs = [{"prompt_embeds": torch.cat([prefix[g], torch.zeros(C1, prefix.shape[-1], dtype=prefix.dtype)]),
                 "prompt_token_ids": [0] * R1 + chunks[g], "prompt_is_token_ids": [False] * R1 + [True] * C1}
                for g in range(len(chunks))]
        sp = bb.SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
        outs = bb.llm.generate(reqs, sp, use_tqdm=False)
        lp = np.empty(T, dtype=np.float64)
        for g, o in enumerate(outs):
            for j in range(C1):
                lp[g * C1 + j] = o.prompt_logprobs[R1 + j][chunks[g][j]].logprob
        return lp

    def generate(self, prompts: list[list[int]], max_new: int) -> list[list[int]]:
        if self.engine is None:                       # HF backbone: lockstep greedy, one prompt at a time
            torch = self.torch
            eos = self.model.backbone.text.config.eos_token_id if hasattr(self.model.backbone, "text") else None
            outs = []
            for p in prompts:
                x = torch.tensor(p, device="cuda")[None]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    o = self.model.generate(x, max_new, mode="rec", chunked=False, eos_id=eos)[0].tolist()
                if eos is not None and eos in o:
                    o = o[: o.index(eos)]
                outs.append(o)
            return outs
        from photon.engine import GenParams
        seqs = self.engine.generate(prompts, GenParams(max_tokens=max_new))
        outs = [s.generated for s in seqs]
        for s in seqs:
            self.engine.pop(s.req_id)
        return outs


# ----------------------------------------------------------------------------- tasks
def run_ctxloss(scorer, cfg, results, save):
    from photon.data import load_long_docs
    from photon.progress import Progress
    docs = load_long_docs(cfg["docs"])
    todo = [i for i in expected_ids(cfg) if i not in results]
    prog = Progress(len(todo), label="ctxloss")
    for sid in todo:
        _, L, i = sid.rsplit("/", 2)
        L, i = int(L), int(i)
        doc = docs[i % len(docs)]
        if len(doc) < L:
            results[sid] = {"skipped": "short doc", "doc_tokens": int(len(doc))}
            continue
        ids = doc[:L].astype("int64").tolist()
        full = scorer.logprobs(ids)                                     # (L-1,)
        short = scorer.logprobs(ids[-WINDOW:])                          # (WINDOW-1,)
        loss_full = -full
        bins = {}
        for b in range(0, L, BIN):
            seg = loss_full[max(0, b - 1): b + BIN - 1]
            bins[str(b)] = float(seg.mean())
        tail_full = float(loss_full[-TAIL:].mean())
        tail_short = float((-short)[-TAIL:].mean())
        results[sid] = {"length": L, "doc": i % len(docs), "bins": bins, "tail_full": tail_full,
                        "tail_short": tail_short, "delta": tail_short - tail_full, "mean": float(loss_full.mean())}
        prog.update(prog.done + 1); print(prog.line(), f"L={L} mean {loss_full.mean():.3f} delta {tail_short - tail_full:+.3f}", flush=True)
        save(results, complete=False)


def run_ruler(scorer, cfg, results, save):
    from photon import ruler
    from photon.progress import Progress
    todo = [i for i in expected_ids(cfg) if i not in results]
    prog = Progress(len(todo), label="ruler")
    # generate samples per (subtask, length) group, batch the generation
    groups = {}
    for sid in todo:
        t, lang, L, seed, i = sid.split("/")
        groups.setdefault((t, int(L)), []).append(int(i))
    for (t, L), idxs in groups.items():
        samples = ruler.make_samples(t, L, cfg["n"], scorer.tok, cfg["lang"], cfg["seed"])
        samples = [s for s in samples if int(s["id"].rsplit("/", 1)[1]) in idxs]
        outs = scorer.generate([s["prompt_ids"] for s in samples], ruler.MAX_NEW[t])
        for s, o in zip(samples, outs):
            text = scorer.tok.decode(o, skip_special_tokens=True)
            results[s["id"]] = {"task": t, "length": L, "tokens": s["tokens"], "answers": s["answers"],
                                "output": text, "recall": ruler.score(text, s["answers"])}
        prog.update(prog.done + len(samples))
        acc = np.mean([results[s["id"]]["recall"] for s in samples])
        print(prog.line(), f"{t} L={L}: recall {acc:.2f}", flush=True)
        save(results, complete=False)


def run_mc(scorer, cfg, results, save):
    from photon import mc
    from photon.progress import Progress
    letters = mc.letter_tokens(scorer.tok)
    todo = [i for i in expected_ids(cfg) if i not in results]
    prog = Progress(len(todo), label="mc")
    for sub in cfg["subtasks"]:
        qs = mc.select_questions(sub, scorer.tok, cfg["lengths"][0], cfg["n"], cfg["seed"], cfg["lang"])
        for q in qs:
            if q["id"] in results or q["id"] not in todo:
                continue
            lp = scorer.candidate_logprobs(q["prompt_ids"], letters)
            pred = int(np.argmax(lp))
            results[q["id"]] = {"source": sub, "tokens": q["tokens"], "answer": q["answer"], "pred": pred,
                                "correct": pred == q["answer"], "logprobs": [float(v) for v in lp], "meta": q["meta"]}
            prog.update(prog.done + 1)
            acc = np.mean([r["correct"] for r in results.values() if r.get("source") == sub])
            print(prog.line(), f"{sub} acc so far {acc:.2f}", flush=True)
            save(results, complete=False)
        missing = [i for i in todo if i.startswith(sub + "/") and i not in results]
        for i in missing:
            results[i] = {"source": sub, "skipped": "no question fits the length budget"}


def run_model(args):
    cfg = task_config(args)
    path = cache_path(args.task, args.model, cfg)
    cached = load_cache(path)
    results = cached["results"] if cached and cached.get("fingerprint") == fingerprint(cfg) else {}
    if results:
        print(f"resuming {path}: {len(results)}/{len(expected_ids(cfg))} done", flush=True)
    max_len = max(cfg["lengths"])
    if args.model == "vanilla":
        scorer = VanillaScorer(max_len)
    else:
        scorer = PhotonScorer(args.model, backend=args.photon_backend, max_len=max_len)
    extra = {"photon_backend": args.photon_backend if args.model != "vanilla" else None}
    save = lambda res, complete: write_cache(path, args.model, cfg, res, complete, extra)
    {"ctxloss": run_ctxloss, "ruler": run_ruler, "mc": run_mc}[args.task](scorer, cfg, results, save)
    save(results, complete=True)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- report
def report(args):
    cfg = task_config(args)
    caches = {}
    for m in args.models.split(","):
        c = load_cache(cache_path(args.task, m, cfg))
        if c is None:
            print(f"[missing] {m}: {cache_path(args.task, m, cfg)}")
            continue
        caches[model_tag(m)] = c
    if not caches:
        return
    names = list(caches)
    if args.task == "ctxloss":
        for L in cfg["lengths"]:
            print(f"\n== ctxloss {cfg['docs']} L={L}: mean token loss per position bin (lower is better)")
            print(f"{'bin':>12} | " + " | ".join(f"{n:>22}" for n in names))
            for b in range(0, L, BIN):
                row = []
                for n in names:
                    vals = [r["bins"][str(b)] for sid, r in caches[n]["results"].items()
                            if "bins" in r and r["length"] == L]
                    row.append(f"{np.mean(vals):22.3f}" if vals else f"{'-':>22}")
                print(f"{b:>6}-{b + BIN:<5} | " + " | ".join(row))
            print(f"{'tail_full':>12} | " + " | ".join(_col(caches[n], L, "tail_full") for n in names))
            print(f"{'tail_short':>12} | " + " | ".join(_col(caches[n], L, "tail_short") for n in names))
            print(f"{'delta':>12} | " + " | ".join(_col(caches[n], L, "delta") for n in names)
                  + "   <- loss saved by context beyond the last 1024 tokens (higher = more context used)")
            print(f"{'n docs':>12} | " + " | ".join(f"{sum(1 for r in caches[n]['results'].values() if r.get('length') == L and 'bins' in r):>22}" for n in names))
    elif args.task == "mc":
        print(f"\n== mc (max {cfg['lengths'][0]} tokens, n={cfg['n']}): accuracy (chance 0.25)")
        print(f"{'source':>12} {'n':>4} {'mean tok':>9} | " + " | ".join(f"{n:>22}" for n in names))
        for sub in cfg["subtasks"]:
            row, cnt, toks = [], 0, 0
            for n in names:
                rs = [r for r in caches[n]["results"].values() if r.get("source") == sub and "correct" in r]
                cnt = max(cnt, len(rs)); toks = int(np.mean([r["tokens"] for r in rs])) if rs else toks
                row.append(f"{np.mean([r['correct'] for r in rs]):22.3f}" if rs else f"{'-':>22}")
            print(f"{sub:>12} {cnt:>4} {toks:>9} | " + " | ".join(row))
        for n in names:
            c = caches[n]
            print(f"  {n}: {sum('correct' in r for r in c['results'].values())} scored, complete={c['complete']}, written {c['written']}")
        return
    else:
        print(f"\n== ruler ({cfg['lang']}, n={cfg['n']}): recall")
        print(f"{'task':>18} {'L':>6} | " + " | ".join(f"{n:>22}" for n in names))
        for t in cfg["subtasks"]:
            for L in cfg["lengths"]:
                row = []
                for n in names:
                    vals = [r["recall"] for r in caches[n]["results"].values() if r.get("task") == t and r.get("length") == L]
                    row.append(f"{np.mean(vals):22.2f}" if vals else f"{'-':>22}")
                print(f"{t:>18} {L:>6} | " + " | ".join(row))
        for L in cfg["lengths"]:
            row = []
            for n in names:
                vals = [r["recall"] for r in caches[n]["results"].values() if r.get("length") == L]
                row.append(f"{np.mean(vals):22.2f}" if vals else f"{'-':>22}")
            print(f"{'ALL':>18} {L:>6} | " + " | ".join(row))
    for n in names:
        c = caches[n]
        print(f"  {n}: {len(c['results'])}/{len(expected_ids(cfg))} samples, complete={c['complete']}, written {c['written']}"
              + (f", backend {c.get('photon_backend')}" if c.get("photon_backend") else ""))


def _col(cache, L, key):
    vals = [r[key] for r in cache["results"].values() if key in r and r["length"] == L]
    return f"{np.mean(vals):22.3f}" if vals else f"{'-':>22}"


# ----------------------------------------------------------------------------- main
def add_args(ap):
    ap.add_argument("--task", choices=["ctxloss", "ruler", "mc"], required=True)
    ap.add_argument("--models", default="vanilla", help="comma list: vanilla and/or adapter directories")
    ap.add_argument("--lengths", default="4096,8192,16384")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--subtasks", default="niah_single,niah_multikey,niah_multivalue,vt,cwe,fwe")
    ap.add_argument("--photon-backend", choices=["vllm", "hf"], default="vllm")


def main():
    # `longeval.py run ...` / `longeval.py report ...` / `longeval.py ...` (orchestrate): one flat parser,
    # the optional leading word selects the mode (a required --task on both a parent and a subparser
    # made the child invocation fail before).
    argv = sys.argv[1:]
    cmd = argv.pop(0) if argv and argv[0] in ("run", "report") else None
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--model", default=None, help="(run) the one model to evaluate")
    args = ap.parse_args(argv)
    if cmd == "run":
        assert args.model, "--model required"
        return run_model(args)
    if cmd == "report":
        return report(args)
    cfg = task_config(args)
    for m in args.models.split(","):
        path = cache_path(args.task, m, cfg)
        c = load_cache(path)
        if c and c.get("complete") and c.get("fingerprint") == fingerprint(cfg):
            print(f"reusing {path}")
            continue
        print(f"\n=== {args.task}: {m} ===", flush=True)
        argv = [sys.executable, __file__, "run", "--task", args.task, "--model", m, "--lengths", args.lengths,
                "--n", str(args.n), "--seed", str(args.seed), "--lang", args.lang, "--subtasks", args.subtasks,
                "--photon-backend", args.photon_backend]
        r = subprocess.run(argv)
        if r.returncode != 0:
            raise SystemExit(f"{m} failed (exit {r.returncode}); partial results are cached and will be resumed")
    report(args)


if __name__ == "__main__":
    main()
