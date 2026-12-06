"""Load Inkling-2-Mini through transformers, check the inputs_embeds path against
input_ids, check streaming == parallel, and time forward/backward on PHOTON-shaped
windows. Run: .venv/bin/python scripts/smoke_inkling_hf.py"""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer
from photon.inkling_hf import InklingHFBackbone

MODEL = "../Inkling-2-Mini-Uncensored-V1"
t0 = time.time()
bb = InklingHFBackbone(MODEL, experts_implementation=sys.argv[1] if len(sys.argv) > 1 else None)
print(f"loaded in {time.time()-t0:.0f}s; experts impl = {bb.text.config._experts_implementation}; "
      f"cuda alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB")
tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok("The quick brown fox jumps over the lazy dog because", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    ref = bb.lm(input_ids=ids, use_cache=False).logits.float()
    emb = bb.decoder_embed(ids)
    mine = bb.logits(bb.decode(emb))
    print("inputs_embeds vs input_ids max|diff|:", (ref - mine).abs().max().item(), "argmax equal:", (ref.argmax(-1) == mine.argmax(-1)).all().item())
    # streaming
    cache = bb.new_cache()
    h1 = bb.decode_step(emb[:, :4], cache)
    hs = [h1]
    for i in range(4, ids.shape[1]):
        hs.append(bb.decode_step(emb[:, i:i+1], cache))
    stream = bb.logits(torch.cat(hs, 1))
    print("stream vs parallel max|diff|:", (stream - mine).abs().max().item(), "cache bytes", bb.cache_bytes(cache))
    print("next token:", repr(tok.decode(mine[0, -1].argmax())))

# timing: windows of R+C = 4+16 = 20, N windows
for N in (64, 128):
    x = torch.randn(N, 20, bb.dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        h = bb.decode(x)
    torch.cuda.synchronize(); tf = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    h = bb.decode(x)
    loss = bb.logits(h[:, 3:19]).logsumexp(-1).mean()
    loss.backward()
    torch.cuda.synchronize(); tb = time.time() - t0
    print(f"N={N} windows ({N*20} tok): fwd {tf:.2f}s ({N*20/tf:.0f} tok/s)  fwd+bwd {tb:.2f}s ({N*20/tb:.0f} tok/s) "
          f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB  grad ok={x.grad is not None and torch.isfinite(x.grad).all().item()}")
