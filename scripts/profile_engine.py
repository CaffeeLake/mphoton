"""Profile the engine's per-step cost outside vLLM (the "hierarchy" share of a decode step).

  .venv/bin/python scripts/profile_engine.py --adapter models/mphoton-kv2 --batch 8 --new 256
Prints engine_ms / hierarchy_ms per step (host time; vLLM's async scheduling keeps the next forward
on the GPU meanwhile, so a sync anywhere in the engine shows up here as its full duration) and the
top functions by own time / by cumulative time within photon/.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import torch

from photon.data import load_corpus
from photon.engine import GenParams, PhotonEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/mphoton-kv2")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--mode", default="rec")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    eng = PhotonEngine.from_adapter(args.adapter, max_num_seqs=max(8, args.batch), max_model_len=args.prompt + 64,
                                    kv_cache_memory_bytes=8 * 2**30, block_size=16)
    src = load_corpus("val_en")
    ids = [src[5000 + b * args.prompt: 5000 + (b + 1) * args.prompt].astype("int64").tolist() for b in range(args.batch)]
    params = GenParams(max_tokens=args.new, ignore_eos=True, mode=args.mode)
    # floor: plain vLLM on the same token pattern (16-token prompts, 16 new tokens, restarted per chunk), no hierarchy
    le = eng.llm_engine
    sp = eng.SamplingParams(max_tokens=16, min_tokens=16, ignore_eos=True, temperature=0.0, detokenize=False)
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time(); steps = 0
        for c in range(args.new // 16):
            for i in range(args.batch):
                le.add_request(f"floor{rep}-{c}-{i}", {"prompt_token_ids": ids[i][(c * 16) % (args.prompt - 16):(c * 16) % (args.prompt - 16) + 16]}, sp,   # distinct prompts: MoE routing differs per sequence as in real decoding
                               lora_request=eng.backbone.lora_request)
            while le.has_unfinished_requests():
                le.step(); steps += 1
        torch.cuda.synchronize(); dt = time.time() - t0
    print(f"floor (plain vLLM, same pattern): {args.batch * args.new / dt:.1f} tok/s, {1000 * dt / steps:.1f} ms/step")

    def run():
        rids = [eng.add_request(p, params) for p in ids]
        pending = set(rids)
        while pending:
            for rid, new, fin in eng.step():
                if fin:
                    pending.discard(rid)
        return [eng.pop(r).generated for r in rids]

    run()                                                   # warm-up (JIT caches, CUDA graphs)
    eng.t_engine = eng.t_hier = 0.0; eng.n_steps = 0
    torch.cuda.synchronize(); t0 = time.time()
    prof = cProfile.Profile()
    prof.enable()
    out = run()
    prof.disable()
    torch.cuda.synchronize(); dt = time.time() - t0
    print(f"batch {args.batch} x {args.new} new: {args.batch * args.new / dt:.1f} tok/s, {dt:.2f} s, {eng.timing()}")
    prof.dump_stats("runs/profile_engine.pstats")
    st = pstats.Stats(prof)
    st.sort_stats("tottime")
    print("\n--- top tottime (all) ---")
    st.print_stats(args.top)
    st.sort_stats("cumulative")
    print("\n--- top cumulative (photon/) ---")
    st.print_stats(r"photon/(engine|model|layers|modules|inkling_vllm|vllm_kvmem)\.py", args.top)
    return out


if __name__ == "__main__":
    main()
