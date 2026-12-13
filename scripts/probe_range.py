"""Quick decision probe for a training checkpoint (HF backbone, exact, ~10 min incl. load).

1. Effective range: loss on the last 64 tokens of 2048-token texts when the hierarchy sees only
   the last K tokens, K = 128 .. 2048. A model that uses far context shows a falling curve.
2. ctxloss-style delta on long_en docs at 4096: loss of the last 512 tokens given the whole doc
   minus given the last 1024 only (positive = far context helps).
3. Memory-loss heads (if present): cosine distance per lag on held-out text.

  .venv/bin/python scripts/probe_range.py runs/<run> [--ckpt last.pt] [--docs 8]
Appends a JSON line to runs/<run>/probe.jsonl so successive checkpoints can be compared.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, torch.nn.functional as F
from photon.config import PhotonConfig
from photon.inkling_hf import InklingHFBackbone
from photon.model import PhotonModel
from photon.data import ChatDataset, load_corpus, load_long_docs
from photon.progress import Progress

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--ckpt", default="last.pt"); ap.add_argument("--docs", type=int, default=8)
args = ap.parse_args()
cfg = PhotonConfig.load(f"{args.run}/config.json")
state = torch.load(f"{args.run}/{args.ckpt}", map_location="cpu", weights_only=False)
bb = InklingHFBackbone("../Inkling-2-Mini-Uncensored-V1", activation_checkpointing=False, encoder_layers=getattr(cfg, "encoder_layers", 0),
                       lora_rank=getattr(cfg, "lora_rank", 0), lora_alpha=getattr(cfg, "lora_alpha", None) or None,
                                 kv_slots=getattr(cfg, "kv_slots", 0), kv_rank=getattr(cfg, "kv_rank", 256), kv_mass=getattr(cfg, "kv_mass", 16.0), kv_latent_dim=cfg.dims[1])
lora = state["model"].pop("__lora__", None); kvm = state["model"].pop("__kvmem__", None)
model = PhotonModel(cfg, bb); model.load_state_dict(state["model"], strict=False)
if lora is not None: print("LoRA adapters loaded:", bb.load_lora(lora))
if kvm is not None: bb.kvmem.load_state_dict(kvm); print("KV-memory projector loaded")
for n, p in model.named_parameters():
    if not n.startswith("backbone."): p.data = p.data.to("cuda")
model.eval()
step = state["step"]; m = cfg.meta_context
print(f"{args.run} step {step} encoder_layers={getattr(cfg,'encoder_layers',0)} mem_lags={cfg.mem_lags}", flush=True)

def per_token_loss(x):
    out = model(x, return_logits=True)
    lg = out.logits
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), x.reshape(-1), reduction="none").view(x.shape), out

res = {"run": args.run, "step": step, "time": time.strftime("%m-%d %H:%M"), "raw_prefix": bool(getattr(cfg, "raw_prefix", False))}
prog = Progress(3, label="probe")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    # 1. effective range on val_en (plain text) and valchat_en (last 64 tokens of each record)
    for corpus in ("val_en", "valchat_en"):
        T = 2048
        if corpus == "val_en":
            src = load_corpus(corpus); ids = torch.stack([torch.from_numpy(src[i*T:(i+1)*T].astype("int64")) for i in range(args.docs)]).cuda()
            mask = torch.ones_like(ids, dtype=torch.bool)
        else:
            ds = ChatDataset([corpus], T, m); rows = [ds[i] for i in range(args.docs)]
            ids = torch.stack([r[0] for r in rows]).cuda(); mask = torch.stack([r[1] for r in rows]).cuda()
            # use records whose assistant mask reaches the tail; fall back to all tokens
            tail_ok = mask[:, -64:].any(1)
            if tail_ok.sum() < 2: mask = torch.ones_like(mask)
        mask = mask.clone(); mask[:, :T - 64] = False
        curve = {}
        for K in (128, 256, 512, 1024, 2048):
            x = ids[:, T - K:]; mm = mask[:, T - K:]
            per, _ = per_token_loss(x)
            curve[K] = round(((per * mm).sum() / mm.sum().clamp_min(1)).item(), 4)
        res[f"range_{corpus}"] = curve
        print(f"  range {corpus}: " + " ".join(f"K={k}:{v:.3f}" for k, v in curve.items()), flush=True)
    prog.update(1); print(prog.line(), flush=True)
    # 2. delta on long_en at 4096
    docs = load_long_docs("long_en")[:args.docs]
    full_t, short_t = [], []
    for d in docs:
        x = torch.from_numpy(d[:4096].astype("int64")).cuda()[None]
        per_full, _ = per_token_loss(x)
        per_short, _ = per_token_loss(x[:, -1024:])
        full_t.append(per_full[0, -512:].mean().item()); short_t.append(per_short[0, -512:].mean().item())
    res["delta_long_en_4096"] = round(float(np.mean(short_t) - np.mean(full_t)), 4)
    res["tail_full_long_en_4096"] = round(float(np.mean(full_t)), 4)
    print(f"  long_en 4096: tail_full {np.mean(full_t):.3f} tail_short {np.mean(short_t):.3f} delta {res['delta_long_en_4096']:+.4f}", flush=True)
    prog.update(2); print(prog.line(), flush=True)
    # 3. memory heads
    if cfg.mem_lags:
        src = load_corpus("val_en"); x = torch.stack([torch.from_numpy(src[i*2048:(i+1)*2048].astype("int64")) for i in range(args.docs)]).cuda()
        _, out = per_token_loss(x)
        res["mem"] = {k: round(v.item(), 4) for k, v in out.mem_per_lag.items()}
        print("  mem per lag (val_en):", res["mem"], flush=True)
    prog.update(3); print(prog.line(), flush=True)
with open(f"{args.run}/probe.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
