"""Inference benchmark: vanilla Inkling-2-Mini (vLLM, NVFP4) vs an mPHOTON adapter driven through
``PhotonEngine`` (the same path as ``photon.server``: LoRA, KV-memory slots, RecGen/HierGen).

Regimes follow the paper: PF = long prompt / short continuation (2048/128), DE = short prompt /
long continuation (128/2048); ``pf4k``/``pf8k`` extend the prompt. For each regime and mode the
batch is submitted at once and timed to the last token; reported are generated tokens/s over the
batch, time to first token (mean over the batch), per-sample KV bytes and TPM = tok/s per GiB.

KV accounting (per sample, end of generation):
  vanilla  : vLLM's page accounting for prompt + generated tokens (whole blocks; sliding-window
             groups keep their reach only).
  mPHOTON  : the hierarchy's own caches (F^(l), G^(l) windows) + one token window of R_1 + C_1
             tokens in vLLM (whole blocks) + the KV-memory rows of the open chunk if the adapter has
             them. The token window is all the LLM ever holds per sequence.

  .venv/bin/python bench.py --adapter models/mphoton-kv2 --batch 8 --regimes pf,de
  .venv/bin/python bench.py --adapter models/mphoton-kv2 --modes rec --regimes pf4k,pf8k --batch 4
Results are appended to <adapter>/bench.json (one entry per regime/mode/batch; a re-run replaces it).

Timing caveat: vLLM schedules asynchronously (the next forward is on the GPU when `step()` returns),
so host-side timers (`engine_timing`) overlap GPU work; a device tensor created between steps would
block on that forward and show up as "hierarchy time" (this inflated the 12-15 morning numbers).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from photon.data import load_corpus
from photon.engine import GenParams, PhotonEngine
from photon.inkling_vllm import mem_available_gib
from photon.progress import Progress

REGIMES = {"pf": (2048, 128), "de": (128, 2048), "pf4k": (4096, 128), "pf8k": (8192, 128), "pf16k": (16384, 128)}


def prompts(batch: int, length: int) -> list[list[int]]:
    src = load_corpus("val_en")
    return [src[5000 + b * length: 5000 + (b + 1) * length].astype("int64").tolist() for b in range(batch)]


@torch.no_grad()
def bench_vanilla(eng: PhotonEngine, ids: list[list[int]], n_new: int) -> dict:
    bb = eng.backbone
    sp = bb.SamplingParams(max_tokens=n_new, min_tokens=n_new, ignore_eos=True, temperature=0.0, detokenize=False)
    le = bb.llm.llm_engine
    torch.cuda.synchronize(); t0 = time.time()
    rids = [f"van-{time.time_ns()}-{i}" for i in range(len(ids))]
    for rid, p in zip(rids, ids):
        le.add_request(rid, {"prompt_token_ids": p}, sp)
    first, n_fin, seen = {}, 0, {}
    while n_fin < len(ids):
        for o in le.step():
            n = len(o.outputs[0].token_ids)
            if n > seen.get(o.request_id, 0) and o.request_id not in first:
                first[o.request_id] = time.time() - t0
            seen[o.request_id] = n
            if o.finished:
                n_fin += 1
    torch.cuda.synchronize(); dt = time.time() - t0
    B, P = len(ids), len(ids[0])
    kv = bb.kv_bytes_for_sequence(P + n_new)
    return {"sec": dt, "tok_s": B * n_new / dt, "ttft_s": sum(first.values()) / max(1, len(first)),
            "kv_bytes_per_sample": kv, "kv_token": kv, "kv_hierarchy": 0, "kv_memory": 0}


@torch.no_grad()
def bench_photon(eng: PhotonEngine, ids: list[list[int]], n_new: int, mode: str) -> dict:
    B, P = len(ids), len(ids[0])
    params = GenParams(max_tokens=n_new, ignore_eos=True, mode=mode)
    torch.cuda.synchronize(); t0 = time.time()
    req_ids = [eng.add_request(p, params) for p in ids]
    t_admit = time.time() - t0                                  # hierarchical prefill of the whole batch
    pending = set(req_ids); first = {}
    while pending:
        for rid, new, fin in eng.step():
            if new and rid not in first:
                first[rid] = time.time() - t0
            if fin:
                pending.discard(rid)
    torch.cuda.synchronize(); dt = time.time() - t0
    # KV per sample at the end: hierarchy caches of each sequence + one token window (+ memory rows)
    hier = sum(eng.hierarchy_kv_bytes(r) for r in req_ids) // B
    tok_kv = eng.backbone.kv_bytes_for_sequence(eng.window)
    mem_kv = 0
    if getattr(eng.backbone, "kvmem", None) is not None:
        k = eng.backbone.kvmem
        mem_kv = 2 * k.n_layers * k.S * k.n_kv * k.hd * 2          # K and V, bf16
    for r in req_ids:
        eng.pop(r)
    return {"sec": dt, "prefill_sec": t_admit, "tok_s": B * n_new / dt, "ttft_s": sum(first.values()) / len(first),
            "kv_bytes_per_sample": hier + tok_kv + mem_kv, "kv_token": tok_kv, "kv_hierarchy": hier, "kv_memory": mem_kv,
            "engine_timing": eng.timing()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--regimes", default="pf,de")
    ap.add_argument("--modes", default="vanilla,rec,hier")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--kv-block-size", type=int, default=16)
    args = ap.parse_args()
    regimes = [r for r in args.regimes.split(",") if r]
    modes = args.modes.split(",")
    max_prompt = max(REGIMES[r][0] + REGIMES[r][1] for r in regimes)
    print(f"MemAvailable {mem_available_gib():.1f} GiB; loading {args.adapter}", flush=True)
    # the vanilla rows need a long max_model_len; mPHOTON needs only a window, the engine sizes itself
    # one engine for both: the vanilla rows hold full-length sequences, so the KV pool is sized for them
    # (~1 MiB/token on this model); mPHOTON uses a window of it
    kv_bytes = int(min(48, max(8, args.batch * (max_prompt + 64) * 1.1 / 1024)) * 2**30)
    eng = PhotonEngine.from_adapter(args.adapter, max_num_seqs=max(args.batch, 8), max_model_len=max_prompt + 64,
                                    kv_cache_memory_bytes=kv_bytes, block_size=args.kv_block_size)
    print("vLLM KV groups (block, bytes/block, layers, window):", eng.backbone.kv_groups()[:2], "...", flush=True)
    out_path = Path(args.adapter) / "bench.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    results = {(k if k.count("/") == 2 else f"{k}/b{v['batch']}"): v for k, v in results.items()}   # old key format
    prog = Progress(len(regimes) * len(modes) * args.repeats, label="bench")
    for r in regimes:
        P, N = REGIMES[r]
        ids = prompts(args.batch, P)
        for mode in modes:
            best = None
            for _ in range(args.repeats):
                print(prog.line(), flush=True)
                res = bench_vanilla(eng, ids, N) if mode == "vanilla" else bench_photon(eng, ids, N, mode)
                prog.update(prog.done + 1)
                if best is None or res["tok_s"] > best["tok_s"]:
                    best = res
            gib = best["kv_bytes_per_sample"] / 2**30
            row = dict(best)
            row.update({"kv_gib_per_sample": gib, "tpm_ktok_s_gib": best["tok_s"] / 1000 / gib,
                        "prompt": P, "new": N, "batch": args.batch, "when": time.strftime("%Y-%m-%d %H:%M")})
            results[f"{r}/{mode}/b{args.batch}"] = row
            print(f"{r}/{mode}/b{args.batch}: tok/s {row['tok_s']:.1f}  ttft {row['ttft_s']:.2f}s  KV {gib*1024:.1f} MiB/sample  TPM {row['tpm_ktok_s_gib']:.2f}", flush=True)
    print(prog.line(), flush=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("wrote", out_path)
    report(results)


def report(results: dict):
    print(f"\n{'regime/mode/batch':>20} | {'tok/s':>7} | {'TTFT s':>7} | {'KV MiB/sample':>13} | {'TPM Ktok/s/GiB':>14}")
    for k, v in sorted(results.items(), key=lambda kv: (REGIMES[kv[0].split('/')[0]], kv[1]['batch'], kv[0])):
        print(f"{k:>20} | {v['tok_s']:7.1f} | {v['ttft_s']:7.2f} | {v['kv_gib_per_sample']*1024:13.1f} | {v['tpm_ktok_s_gib']:14.2f}")


if __name__ == "__main__":
    main()
