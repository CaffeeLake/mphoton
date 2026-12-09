"""What does the level-1 prefix actually carry? Teacher-forced token loss on held-out text with the
converter conditioned on (a) the true latent, (b) the start latent everywhere (no context),
(c) latents shuffled across chunks of the same document (document style, wrong position),
(d) latents from a different document. Also the loss per position inside the chunk.
HF backbone (exact), 8 x 2048 tokens.

  .venv/bin/python scripts/diag_prefix.py models/mphoton-ink16x4-r16-chat [corpus]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from photon.export import load_adapter
from photon.inkling_hf import InklingHFBackbone
from photon.model import PhotonModel
from photon.data import load_corpus, ChatDataset

adapter = sys.argv[1]; corpus = sys.argv[2] if len(sys.argv) > 2 else "valchat_en"
cfg, weights, meta = load_adapter(adapter)
bb = InklingHFBackbone(meta["base_model"], activation_checkpointing=False, encoder_layers=getattr(cfg, "encoder_layers", 0),
                                   lora_rank=getattr(cfg, "lora_rank", 0), lora_alpha=getattr(cfg, "lora_alpha", None) or None)
model = PhotonModel(cfg, bb); model.load_state_dict(weights, strict=False)
if meta.get("lora_tensors"): bb.load_lora(meta["lora_tensors"])
for n, p in model.named_parameters():
    if not n.startswith("backbone."): p.data = p.data.to("cuda")
model.eval()
T = 2048
if corpus.startswith("val") and not corpus.startswith("valchat") and not corpus.startswith("valthink"):
    src = load_corpus(corpus); ids = torch.stack([torch.from_numpy(src[i*T:(i+1)*T].astype("int64")) for i in range(8)]).cuda(); mask = torch.ones_like(ids, dtype=torch.bool)
else:
    ds = ChatDataset([corpus], T, cfg.meta_context); rows = [ds[i] for i in range(8)]
    ids = torch.stack([r[0] for r in rows]).cuda(); mask = torch.stack([r[1] for r in rows]).cuda()
B = ids.shape[0]; C1, R1 = model.C(1), model.R(1); M1 = T // C1

def token_loss(cond1):
    emb_dec = bb.decoder_embed(ids)
    win = model.token_windows(cond1, emb_dec)
    hidden = bb.decode(win)
    logits = bb.logits(hidden[:, R1 - 1:R1 + C1 - 1]).view(B, T, -1)
    per = F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), ids.view(-1), reduction="none").view(B, T)
    m = mask.float()
    return (per * m).sum() / m.sum(), ((per * m).view(B, M1, C1).sum((0, 1)) / m.view(B, M1, C1).sum((0, 1)))

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    emb0 = bb.encoder_embed(ids); A, X = model.encode(emb0)
    Xhat = {}
    for l in range(model.L, 1, -1):
        cond = model.shifted_cond(l, X[l] if l == model.L else Xhat[l]); Xhat[l - 1] = model.decode_level(l, cond, A[l - 1])
    true_c = model.shifted_cond(1, Xhat[1] if model.L > 1 else X[1])          # (B, M1, D1)
    start = model.start_latent(1, B).unsqueeze(1).expand(B, M1, -1).to(true_c.dtype)
    g = torch.Generator(device="cuda").manual_seed(0)
    perm = torch.stack([torch.randperm(M1, generator=g, device="cuda") for _ in range(B)])
    shuffled = torch.gather(true_c, 1, perm[..., None].expand(-1, -1, true_c.shape[-1]))
    other = true_c.roll(1, dims=0)
    res = {}
    for name, c in (("true", true_c), ("start", start), ("shuffled_in_doc", shuffled), ("other_doc", other)):
        loss, per_pos = token_loss(c); res[name] = (loss.item(), per_pos.tolist())
print(f"adapter {adapter}  corpus {corpus}  masked tokens {int(mask.sum())}")
for k, (loss, pp) in res.items():
    print(f"{k:>16}: loss {loss:.3f}   per-position-in-chunk: " + " ".join(f"{v:.2f}" for v in pp))
print("context value = start - true:", round(res["start"][0] - res["true"][0], 3),
      "| position value = shuffled - true:", round(res["shuffled_in_doc"][0] - res["true"][0], 3),
      "| doc value = other - true:", round(res["other_doc"][0] - res["true"][0], 3))
