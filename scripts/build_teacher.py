"""Teacher cache for KL distillation: the vanilla model's full-context top-k next-token distribution for
every record of the given chat corpora, via vLLM prompt_logprobs (GPU, ~20 GiB).

  .venv/bin/python scripts/build_teacher.py distill_en distill_ja think_en ... [--k 8]
Writes data/cache/<name>.tids.bin / .tlp.bin aligned with <name>.chat.bin. Resumable per corpus (whole file).
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import numpy as np, torch
from photon.data import CACHE, TEACHER_K, teacher_paths
from photon.progress import Progress

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+"); ap.add_argument("--k", type=int, default=TEACHER_K)
ap.add_argument("--seq-len", type=int, default=2048); ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
from vllm import LLM, SamplingParams
llm = LLM(model="../Inkling-2-Mini-Uncensored-V1", trust_remote_code=True, max_model_len=args.seq_len + 8,
          kv_cache_memory_bytes=40 * 2**30, gpu_memory_utilization=0.55, max_num_seqs=args.batch,
          attention_backend="TRITON_ATTN", limit_mm_per_prompt={"image": 0, "video": 0}, skip_mm_profiling=True)
tok = llm.get_tokenizer(); pad = tok.pad_token_id
sp = SamplingParams(max_tokens=1, prompt_logprobs=args.k, detokenize=False, temperature=0.0)
for name in args.names:
    a, b = teacher_paths(name)
    if a.exists() and b.exists():
        print("exists", name); continue
    ids_all = np.memmap(CACHE / f"{name}.chat.bin", dtype=np.uint32, mode="r").reshape(-1, args.seq_len)
    N = ids_all.shape[0]
    out_ids = np.lib.format.open_memmap(str(a) + ".tmp", mode="w+", dtype=np.uint32, shape=(N, args.seq_len, args.k))
    out_lp = np.lib.format.open_memmap(str(b) + ".tmp", mode="w+", dtype=np.float16, shape=(N, args.seq_len, args.k))
    out_ids[:] = 0; out_lp[:] = -1e4
    prog = Progress(N, label=f"teacher-{name}"); t0 = time.time()
    for s in range(0, N, args.batch):
        rows = ids_all[s:s + args.batch].astype(np.int64)
        prompts = []
        for r in rows:
            n = int((r != pad).sum()) if pad is not None else len(r)
            prompts.append(r[:max(2, n)].tolist())
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        for j, (p, o) in enumerate(zip(prompts, outs)):
            pl = o.prompt_logprobs
            for t in range(1, len(p)):
                d = pl[t]
                if not d: continue
                items = sorted(d.items(), key=lambda kv: -kv[1].logprob)[:args.k]
                out_ids[s + j, t, :len(items)] = [k for k, _ in items]
                out_lp[s + j, t, :len(items)] = [v.logprob for _, v in items]
        prog.update(min(N, s + args.batch)); print(prog.line(), flush=True)
    out_ids.flush(); out_lp.flush(); del out_ids, out_lp
    # strip the .npy header: store raw so TeacherStore's memmap reshape works
    for tmp, dst in ((str(a) + ".tmp", a), (str(b) + ".tmp", b)):
        arr = np.load(tmp, mmap_mode="r"); arr.tofile(dst); os.remove(tmp)
    print(name, "done", f"{time.time()-t0:.0f}s", flush=True)
