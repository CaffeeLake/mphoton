"""Profile one forward of the frozen LLM on PHOTON windows to find the hot spots."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.profiler import profile, ProfilerActivity
from photon.inkling_hf import InklingHFBackbone

bb = InklingHFBackbone("../Inkling-2-Mini-Uncensored-V1", experts_implementation=sys.argv[1] if len(sys.argv) > 1 else None, activation_checkpointing=False)
print("experts impl", bb.text.config._experts_implementation, "attn impl", bb.text.config._attn_implementation)
x = torch.randn(128, 20, bb.dim, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    bb.decode(x); torch.cuda.synchronize()
    t0 = time.time(); bb.decode(x); torch.cuda.synchronize(); print(f"fwd {time.time()-t0:.2f}s")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        bb.decode(x); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
# streaming check with input_ids path to see whether 1.0 logit diff is inherent
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
ids = tok("The quick brown fox jumps over the lazy dog because", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    full = bb.lm(input_ids=ids, use_cache=False).logits.float()
    from transformers import DynamicCache
    cache = DynamicCache(config=bb.text.config)
    outs = [bb.lm(input_ids=ids[:, :4], cache=cache, use_cache=True).logits.float()]
    for i in range(4, ids.shape[1]):
        outs.append(bb.lm(input_ids=ids[:, i:i+1], cache=cache, use_cache=True).logits.float())
    st = torch.cat(outs, 1)
    d = (st - full).abs()
    print("input_ids streaming vs full: max", d.max().item(), "mean", d.mean().item(), "argmax agree", (st.argmax(-1) == full.argmax(-1)).float().mean().item())
    full32 = full
    # bf16 noise floor: run full twice with different batch padding
    full2 = bb.lm(input_ids=torch.cat([ids, ids]), use_cache=False).logits.float()[:1]
    print("batch-of-2 vs batch-of-1 max diff:", (full2 - full).abs().max().item())
