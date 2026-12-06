"""Try torch.compile on the frozen text model; measure fwd / fwd+bwd throughput."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from photon.inkling_hf import InklingHFBackbone

impl = sys.argv[1] if len(sys.argv) > 1 else None
bb = InklingHFBackbone("../Inkling-2-Mini-Uncensored-V1", experts_implementation=impl, activation_checkpointing=False)
print("experts impl", bb.text.config._experts_implementation)
N, S = 128, 20

def bench(fn, label):
    x = torch.randn(N, S, bb.dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for i in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        h = fn(x); loss = bb.logits(h[:, 3:19]).logsumexp(-1).mean(); loss.backward()
        torch.cuda.synchronize(); print(f"  {label} fwd+bwd run{i}: {time.time()-t0:.2f}s ({N*S/(time.time()-t0):.0f} tok/s)")
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.time(); fn(x); torch.cuda.synchronize()
        print(f"  {label} fwd: {time.time()-t0:.2f}s ({N*S/(time.time()-t0):.0f} tok/s)")

print("eager:"); bench(lambda x: bb.text(inputs_embeds=x, use_cache=False).last_hidden_state, "eager")
try:
    t0 = time.time()
    ctext = torch.compile(bb.text, dynamic=False)
    fn = lambda x: ctext(inputs_embeds=x, use_cache=False).last_hidden_state
    with torch.no_grad():
        fn(torch.randn(N, S, bb.dim, device="cuda", dtype=torch.bfloat16))
    print(f"compile (no grad) took {time.time()-t0:.0f}s")
    bench(fn, "compiled")
except Exception as e:
    import traceback; traceback.print_exc()
    print("compile failed:", str(e)[:500])
