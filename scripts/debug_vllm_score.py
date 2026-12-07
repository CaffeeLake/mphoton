"""Why does the vLLM window scorer give loss ~11 where the HF path gives ~3.6?

Loads the adapter through PhotonEngine (vLLM), takes one 512-token text, and compares three ways
of getting per-token log-probs of chunk tokens:
  A. longeval.PhotonScorer._vllm_logprobs  (mixed prompt_embeds request, prompt_logprobs=0)
  B. the same windows but scored by *generating* greedily from the prefix (argmax agreement only)
  C. a token-id-only request (no prompt_embeds) with prompt_logprobs, as a control for the API.
Prints what prompt_logprobs returns per position (keys, ranks) so the indexing can be checked.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import longeval
from photon.data import load_corpus

adapter = sys.argv[1] if len(sys.argv) > 1 else "models/mphoton-ink16x4-s2600"
sc = longeval.PhotonScorer(adapter, backend="vllm", max_len=4096)
tok, model, bb = sc.tok, sc.model, sc.engine.backbone
ids = load_corpus("val_en")[20000:20000 + 512].astype("int64").tolist()
ids = sc._trim(ids)
x = torch.tensor(ids, device="cuda")[None]
C1, R1 = model.C(1), model.R(1)

# ---- C: control on the plain token path
out = bb.llm.generate([{"prompt_token_ids": ids[:40]}], bb.SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)[0]
pl = out.prompt_logprobs
print("C control: len(prompt_logprobs)", len(pl), "pl[0]", pl[0], "pl[1] keys", list(pl[1].keys()) if pl[1] else None)
print("   control mean loss", -np.mean([pl[t][ids[t]].logprob for t in range(1, 40)]))

# ---- A: the scorer
with torch.autocast("cuda", dtype=torch.bfloat16):
    lp = sc._vllm_logprobs(x)
print("A scorer: mean loss", -lp[1:].mean(), "per-position-in-chunk:",
      [round(float(-lp[j::C1].mean()), 2) for j in range(C1)])

# ---- inspect one window's raw prompt_logprobs
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    emb0 = bb.encoder_embed(x); A, X = model.encode(emb0)
    Xhat = {}
    for l in range(model.L, 1, -1):
        cond = model.shifted_cond(l, X[l] if l == model.L else Xhat[l]); Xhat[l - 1] = model.decode_level(l, cond, A[l - 1])
    cond1 = model.shifted_cond(1, Xhat[1] if model.L > 1 else X[1])
    prefix = model.converter(1)(cond1)[0].to(bb.model_dtype).cpu()
g = 3
chunk = ids[g * C1:(g + 1) * C1]
req = {"prompt_embeds": torch.cat([prefix[g], torch.zeros(C1, prefix.shape[-1], dtype=prefix.dtype)]),
       "prompt_token_ids": [0] * R1 + chunk, "prompt_is_token_ids": [False] * R1 + [True] * C1}
o = bb.llm.generate([req], bb.SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False), use_tqdm=False)[0]
pl = o.prompt_logprobs
print("window: len", len(pl), "R1", R1, "C1", C1)
for t in range(len(pl)):
    d = pl[t]
    print(f"  pos {t}: ", None if d is None else {k: (round(v.logprob, 2), v.rank) for k, v in list(d.items())[:2]},
          "target", (chunk[t - R1] if t >= R1 else "prefix"))
print("  generated after window:", o.outputs[0].token_ids)

# ---- B: greedy chunk generation agreement with the true next token (position 0 of each chunk)
with torch.autocast("cuda", dtype=torch.bfloat16):
    gen = bb.generate_chunk(prefix[:8].cuda(), torch.zeros(8, 0, dtype=torch.long, device="cuda"), 1)
print("B first-token greedy vs truth:", gen[:, 0].tolist(), [ids[g * C1] for g in range(8)])

# ---- HF reference for the same text (if asked)
if "--hf" in sys.argv:
    pass
