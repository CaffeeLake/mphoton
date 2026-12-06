"""Load with packed experts, check dequant against transformers' reference op on one
layer, check text generation sanity, time fwd / fwd+bwd on PHOTON windows."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import core_model_loading as cml
ref_convert = cml.Inkling2LoopDequantizeExperts.convert       # before the patch
from photon.inkling_hf import InklingHFBackbone
from photon import inkling_jit

def mem(tag):
    import re
    avail = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 2**20
    print(f"[{tag}] cuda alloc {torch.cuda.memory_allocated()/2**30:.1f} GiB, peak {torch.cuda.max_memory_allocated()/2**30:.1f}, MemAvailable {avail:.1f} GiB")

mem("start")
t0 = time.time()
bb = InklingHFBackbone("../Inkling-2-Mini-Uncensored-V1", activation_checkpointing=True)
print(f"loaded in {time.time()-t0:.0f}s; packed experts {inkling_jit.packed_bytes(bb.text)/2**30:.1f} GiB")
mem("loaded")

# --- dequant check vs reference op (layer 3 NVFP4, layer 21 MXFP8)
from safetensors import safe_open
f = safe_open("../Inkling-2-Mini-Uncensored-V1/model-00001-of-00001.safetensors", "pt")
for L in (3, 21):
    pre = f"model.llm.layers.{L}.mlp.experts."
    for tgt, src, inter in (("gate_up", "w13_weight", True), ("down", "w2_weight", False)):
        pats = [src, src + "_scale", src + "_amax", src + "_outer_scale_denominator"]
        d = {p: f.get_tensor(pre + p) for p in pats if pre + p in f.keys()}
        ref = ref_convert(cml.Inkling2LoopDequantizeExperts(), d, pats, ["x"], model=None)["x"]
        if inter:
            ref = cml.Interleave(dim=1).convert({"x": ref}, ["x"], ["x"])["x"]
        mod = bb.text.layers[L].mlp.experts
        got = inkling_jit.dequant(getattr(mod, f"_packed_{tgt}"), interleaved=inter)
        err = (ref.cuda().float() - got.float()).abs().max().item()
        print(f"layer {L} {tgt}: max|ref-jit| = {err:.3e}  (ref absmax {ref.float().abs().max().item():.3f})")
        del ref, got
mem("after dequant check")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
ids = tok("The quick brown fox jumps over the lazy dog because", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    out = ids
    cache = bb.new_cache()
    h = bb.decode_step(bb.decoder_embed(ids), cache)
    for _ in range(16):
        nxt = bb.logits(h[:, -1]).argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], 1)
        h = bb.decode_step(bb.decoder_embed(nxt), cache)
print("greedy:", repr(tok.decode(out[0])))
mem("after generate")

N, S = 128, 20
x = torch.randn(N, S, bb.dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
with torch.no_grad():
    bb.decode(x); torch.cuda.synchronize(); t0 = time.time(); bb.decode(x); torch.cuda.synchronize(); tf = time.time() - t0
print(f"fwd {tf:.2f}s ({N*S/tf:.0f} tok/s)")
torch.cuda.reset_peak_memory_stats()
for i in range(2):
    torch.cuda.synchronize(); t0 = time.time()
    h = bb.decode(x); loss = bb.logits(h[:, 3:19]).logsumexp(-1).mean(); loss.backward()
    torch.cuda.synchronize(); tb = time.time() - t0
    print(f"fwd+bwd run{i}: {tb:.2f}s ({N*S/tb:.0f} tok/s) grad finite={torch.isfinite(x.grad).all().item()}")
mem("after train step")
