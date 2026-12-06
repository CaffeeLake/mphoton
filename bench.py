"""Inference benchmark: vanilla Inkling-2-Mini (vLLM, NVFP4) vs PHOTON HierGen / RecGen
driven through the same vLLM engine for the token level.

Regimes follow the paper: PF = long prompt / short continuation, DE = short
prompt / long continuation. Reports per-sample KV bytes (token-level KV from
vLLM's page accounting + the hierarchy's own caches), wall-clock throughput
(generated tokens/s over the whole batch) and TPM = throughput / GiB.

  .venv/bin/python bench.py --run runs/ink16x4 --batch 8 --regimes pf,de
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from photon.config import PhotonConfig
from photon.data import load_corpus
from photon.inkling_vllm import InklingVLLMBackbone, mem_available_gib
from photon.model import PhotonModel
from photon.progress import Progress

MODEL_ID = "../Inkling-2-Mini-Uncensored-V1"
REGIMES = {"pf": (2048, 128), "de": (128, 2048), "pf4k": (4096, 128), "pf8k": (8192, 128)}


def load_run(run: Path, max_model_len: int):
    cfg = PhotonConfig.load(run / "config.json")
    backbone = InklingVLLMBackbone(MODEL_ID, max_model_len=max_model_len)
    model = PhotonModel(cfg, backbone)
    state = torch.load(run / "last.pt", map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    for n, p in model.named_parameters():
        if not n.startswith("backbone."):
            p.data = p.data.to("cuda", torch.bfloat16)
    for m in model.modules():                       # fp32 RMSNorm maths inside; weights bf16 are fine
        pass
    model.eval()
    return cfg, model, backbone


def prompts(batch: int, length: int) -> torch.Tensor:
    src = load_corpus("val_en")
    rows = [torch.from_numpy(src[5000 + b * length: 5000 + (b + 1) * length].astype("int64")) for b in range(batch)]
    return torch.stack(rows)


def hierarchy_kv_bytes(model, state) -> int:
    d = state.cache_bytes(model)
    return d["encoder"] + d["decoder"]


@torch.no_grad()
def bench_vanilla(backbone, ids, n_new):
    torch.cuda.synchronize(); t0 = time.time()
    out = backbone.generate_vanilla(ids, n_new)
    torch.cuda.synchronize(); dt = time.time() - t0
    B, P = ids.shape
    kv = backbone.kv_bytes_for_sequence(P + n_new)
    return {"sec": dt, "tok_s": B * n_new / dt, "kv_bytes_per_sample": kv, "ids": out}


@torch.no_grad()
def bench_photon(model, backbone, ids, n_new, mode):
    cfg = model.cfg
    torch.cuda.synchronize(); t0 = time.time()
    state, _ = model.prefill(ids, mode, token_level=False)
    torch.cuda.synchronize(); t_pre = time.time() - t0
    out = model.generate(ids, n_new, mode=mode, chunked=True)
    torch.cuda.synchronize(); dt = time.time() - t0
    B, P = ids.shape
    # per-sample KV: the hierarchy caches after the whole run (re-run prefill+steps accounted in generate's
    # state is internal; approximate with a fresh prefill over prompt+generated) + one token window in vLLM
    full = torch.cat([ids, out.to(ids.device)], 1)
    st_full, _ = model.prefill(full[:, : (full.shape[1] // cfg.meta_context) * cfg.meta_context], mode, token_level=False)
    hier = hierarchy_kv_bytes(model, st_full) // B
    tok_kv = backbone.kv_bytes_for_sequence(cfg.prefix_lens[0] + cfg.chunk_sizes[0])
    return {"sec": dt, "prefill_sec": t_pre, "tok_s": B * n_new / dt, "kv_bytes_per_sample": hier + tok_kv,
            "kv_hierarchy": hier, "kv_token_window": tok_kv, "ids": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--regimes", default="pf,de")
    ap.add_argument("--modes", default="vanilla,rec,hier")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    regimes = [r for r in args.regimes.split(",") if r]
    modes = args.modes.split(",")
    max_len = max(sum(REGIMES[r]) for r in regimes) + 64
    print(f"MemAvailable {mem_available_gib():.1f} GiB; loading", flush=True)
    cfg, model, backbone = load_run(Path(args.run), max_len)
    print("vLLM KV groups (block, bytes/block, layers, window):", backbone.kv_groups(), flush=True)
    results = {}
    prog = Progress(len(regimes) * len(modes) * args.repeats, label="bench")
    for r in regimes:
        P, N = REGIMES[r]
        ids = prompts(args.batch, P).cuda()
        for mode in modes:
            best = None
            for rep in range(args.repeats):
                print(prog.line(), flush=True)
                res = bench_vanilla(backbone, ids, N) if mode == "vanilla" else bench_photon(model, backbone, ids, N, mode)
                prog.update(prog.done + 1)
                if best is None or res["tok_s"] > best["tok_s"]:
                    best = res
            gib = best["kv_bytes_per_sample"] / 2**30
            row = {k: v for k, v in best.items() if k != "ids"}
            row.update({"kv_gib_per_sample": gib, "tpm_ktok_s_gib": best["tok_s"] / 1000 / gib,
                        "prompt": P, "new": N, "batch": args.batch})
            results[f"{r}/{mode}"] = row
            print(f"{r}/{mode}: " + json.dumps(row), flush=True)
    print(prog.line(), flush=True)
    out = Path(args.run) / "bench.json"
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
