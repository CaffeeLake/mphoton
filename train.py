"""Train the PHOTON hierarchy (encoders, chunkers, converters, upper decoders).

Scratch backbone (everything trainable, small) or frozen Inkling-2-Mini as the
token decoder. Example:

  .venv/bin/python train.py --backbone inkling --out runs/ink16x4 --chunks 16,4 --prefix 4,4 \
      --dim 1024 --layers 4 --batch 4 --seq-len 2048 --window-fraction 0.25 --steps 2000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from photon.backbone import ScratchBackbone
from photon.config import PhotonConfig, TransformerConfig
from photon.data import ChatDataset, MixedDataset, MixedTeacherDataset, PackedDataset, collate, collate_masked, collate_teacher
from photon.model import PhotonModel
from photon.progress import Progress

MODEL_ID = "../Inkling-2-Mini-Uncensored-V1"


def mem_available_gib() -> float:
    m = re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())
    return int(m.group(1)) / 2**20


def make_config(args, backbone_dim: int, enc_dim: int, vocab: int) -> PhotonConfig:
    chunks = [int(c) for c in args.chunks.split(",")]
    prefix = [int(r) for r in args.prefix.split(",")]
    L = len(chunks)
    tf = lambda: TransformerConfig(dim=args.dim, n_layers=args.layers, n_heads=args.dim // 128)
    dims = [enc_dim] + [args.dim] * L
    lvl = (args.llm_encoder_level or L) if args.llm_encoder else None
    if args.llm_encoder:
        dims[lvl] = backbone_dim                                 # that stream lives in the LLM's space
    encs = [tf() for _ in range(L)]
    decs = [tf() for _ in range(L - 1)]
    if args.llm_encoder:
        encs[lvl - 1] = TransformerConfig(dim=backbone_dim, n_layers=0, n_heads=1)   # placeholder: the LLM is F^(lvl)
        # G^(l) for l >= 2 operates in the level-(l-1) latent space; the one above the LLM level must match its width
        if lvl < L:
            decs[lvl - 1] = TransformerConfig(dim=backbone_dim, n_layers=args.layers, n_heads=backbone_dim // 128)
    cfg = PhotonConfig(chunk_sizes=chunks, prefix_lens=prefix, dims=dims,
                       encoder=encs, decoder=decs,
                       decoder_dim=backbone_dim, alpha=args.alpha, vocab_size=vocab,
                       mem_lags=[int(k) for k in args.mem_lags.split(",") if k], beta=args.beta,
                       token_decoder=TransformerConfig(dim=backbone_dim, n_layers=args.tok_layers,
                                                       n_heads=max(1, backbone_dim // 64)))
    cfg.validate()
    return cfg


def build(args):
    if args.backbone == "scratch":
        enc_dim, dec_dim, vocab = args.scratch_enc_dim, args.scratch_dim, 201024
        cfg = make_config(args, dec_dim, enc_dim, vocab)
        backbone = ScratchBackbone(cfg, cfg.token_decoder)
    else:
        from photon.inkling_hf import InklingHFBackbone
        backbone = InklingHFBackbone(MODEL_ID, activation_checkpointing=True, encoder_layers=args.encoder_layers,
                                     lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                                     kv_slots=args.kv_slots, kv_rank=args.kv_rank, kv_mass=args.kv_mass, kv_latent_dim=args.dim)
        cfg = make_config(args, backbone.dim, backbone.enc_dim, backbone.vocab_size)
        cfg.encoder_layers = args.encoder_layers
        cfg.lora_rank, cfg.lora_alpha = args.lora_rank, (args.lora_alpha or args.lora_rank)
        cfg.raw_prefix = args.raw_prefix
        cfg.pos_weight, cfg.pos_tau = args.pos_weight, args.pos_tau
        cfg.cf_gamma, cfg.cf_margin, cfg.kl_weight = args.cf_gamma, args.cf_margin, args.kl_weight
        cfg.kv_slots, cfg.kv_rank, cfg.kv_mass = args.kv_slots, args.kv_rank, args.kv_mass
        cfg.kv_anchor, cfg.kv_rank_weight = args.kv_anchor, args.kv_rank_weight
        cfg.anneal_prefix = args.anneal_prefix is not None
        cfg.llm_encoder = args.llm_encoder
        cfg.llm_encoder_level, cfg.llm_encoder_layers = args.llm_encoder_level, args.llm_encoder_layers
    model = PhotonModel(cfg, backbone)
    return cfg, model


def trainable_state(model: PhotonModel) -> dict:
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    if getattr(model.backbone, "lora_rank", 0):
        sd["__lora__"] = model.backbone.lora_tensors()          # PEFT-format dict, checkpoint names
    if getattr(model.backbone, "kvmem", None) is not None:
        sd["__kvmem__"] = {k: v.detach().cpu() for k, v in model.backbone.kvmem.state_dict().items()}
    elif model.backbone.trainable:
        sd.update({k: v for k, v in model.state_dict().items() if k.startswith("backbone.")})
    return sd


@torch.no_grad()
def evaluate(model, loaders, device, max_batches):
    model.eval()
    res = {}
    for name, dl in loaders.items():
        tok, rec, mem, n = 0.0, 0.0, 0.0, 0
        for i, item in enumerate(dl):
            batch, mask = item[0], item[1]
            if i >= max_batches:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(batch.to(device), loss_mask=mask.to(device))
            tok += out.token_loss.item(); rec += out.rec_loss.item(); n += 1
            mem += out.mem_loss.item()
        if n:
            res[name] = {"token_loss": tok / n, "ppl": math.exp(tok / n), "rec_loss": rec / n, "mem_loss": mem / n}
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["scratch", "inkling"], default="inkling")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", default="16,4")
    ap.add_argument("--prefix", default="4,4")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tok-layers", type=int, default=4, help="scratch token decoder layers")
    ap.add_argument("--scratch-dim", type=int, default=512)
    ap.add_argument("--scratch-enc-dim", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--mem-lags", default="", help="memory-loss lags in chunks, e.g. 2,4,8,16,32 (mPHOTON addition)")
    ap.add_argument("--beta", type=float, default=0.0, help="weight of the memory loss")
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA on the LLM's attention projections (0 = frozen)")
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--lora-lr", type=float, default=None, help="learning rate for LoRA params (default: --lr)")
    ap.add_argument("--pos-weight", type=float, default=0.0, help="extra loss weight on the first tokens of a chunk (1 + w*exp(-j/tau))")
    ap.add_argument("--pos-tau", type=float, default=2.0)
    ap.add_argument("--cf-gamma", type=float, default=0.0, help="counterfactual-negative loss weight (wrong latent must not do as well)")
    ap.add_argument("--cf-margin", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=0.0, help="KL to the cached full-context teacher (scripts/build_teacher.py)")
    ap.add_argument("--kv-slots", type=int, default=0, help="KV-level memory slots per layer from the level-1 latent (HF only)")
    ap.add_argument("--kv-rank", type=int, default=256)
    ap.add_argument("--kv-mass", type=float, default=16.0)
    ap.add_argument("--kv-anchor", type=float, default=0.0, help="(a) chunk-K/V anchor loss weight on slot 0")
    ap.add_argument("--kv-rank-weight", type=float, default=0.0, help="(b) far-query slot-ranking loss weight")
    ap.add_argument("--raw-prefix", action="store_true", help="curriculum stage 1: prefix = previous chunk embeddings, LoRA only")
    ap.add_argument("--anneal-prefix", default=None,
                    help="curriculum anneal 'START,END': prefix = (1-lam)*raw prev-chunk + lam*converter, lam ramps 0->1 "
                         "linearly between steps START and END (R_1 == C_1); after END pure converter")
    ap.add_argument("--init-from", default=None, help="checkpoint (.pt) whose hierarchy/LoRA weights initialise this run")
    ap.add_argument("--llm-encoder", action="store_true", help="F^(level) = the frozen LLM over chunk latents (dims[level] = LLM width)")
    ap.add_argument("--llm-encoder-level", type=int, default=0, help="which level's encoder is the LLM (0 = top)")
    ap.add_argument("--llm-encoder-layers", type=int, default=0, help="0 = whole LLM (vLLM-servable); N = first N pre-loop layers (HF only)")
    ap.add_argument("--encoder-layers", type=int, default=0, help="X^(0) = LLM hidden after N pre-loop layers (0 = embedding)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--window-fraction", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--decay-frac", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--train", default="train_en,train_ja", help="plain-text corpora (comma list, may be empty)")
    ap.add_argument("--train-chat", default="", help="chat corpora built by build_chat_corpus (comma list)")
    ap.add_argument("--chat-fraction", type=float, default=0.5, help="share of chat items when both kinds are given")
    ap.add_argument("--val", default="val_en,val_ja,wikitext")
    ap.add_argument("--val-chat", default="", help="chat corpora for eval (assistant-token loss)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-floor", type=float, default=6.0, help="GiB of MemAvailable below which we wait")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg, model = build(args)
    model.to(device) if args.backbone == "scratch" else None
    if args.backbone == "inkling":
        for n, p in model.named_parameters():
            if not n.startswith("backbone."):
                p.data = p.data.to(device)
    cfg.save(out / "config.json")
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    if args.init_from:
        st = torch.load(args.init_from, map_location="cpu", weights_only=False)["model"]
        lora = st.pop("__lora__", None)
        print("init from", args.init_from, model.load_state_dict(st, strict=False).unexpected_keys[:3],
              "lora:", model.backbone.load_lora(lora) if lora is not None else 0, flush=True)
    if args.raw_prefix:
        for n, p in model.named_parameters():
            if not n.startswith("backbone."):
                p.requires_grad_(False)          # hierarchy frozen in stage 1
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"trainable params: {n_params/1e6:.1f}M  meta-context {cfg.meta_context}  MemAvailable {mem_available_gib():.1f} GiB", flush=True)

    lora_ids = set()
    if getattr(model.backbone, "lora_rank", 0):
        from photon.lora import lora_parameters
        lora_ids = {id(p) for p in lora_parameters(model.backbone.text)}
    if getattr(model.backbone, "kvmem", None) is not None:
        params += [p for p in model.backbone.kvmem.parameters() if id(p) not in {id(q) for q in params}]
        print(f"KV-memory projector: {model.backbone.kvmem.n_params()/1e6:.1f}M params", flush=True)
    hier = [p for p in params if id(p) not in lora_ids]
    lora_p = [p for p in params if id(p) in lora_ids]
    groups = [{"params": [p for p in hier if p.dim() >= 2], "weight_decay": args.wd, "lr_scale": 1.0},
              {"params": [p for p in hier if p.dim() < 2], "weight_decay": 0.0, "lr_scale": 1.0}]
    if lora_p:
        groups.append({"params": lora_p, "weight_decay": 0.0, "lr_scale": (args.lora_lr or args.lr) / args.lr})
        print(f"LoRA params: {sum(p.numel() for p in lora_p)/1e6:.1f}M in {len(lora_p)//2} adapters", flush=True)
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    step = 0
    ck = out / "last.pt"
    if args.resume and ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)
        lora = state["model"].pop("__lora__", None)
        kvm = state["model"].pop("__kvmem__", None)
        model.load_state_dict(state["model"], strict=False)
        if lora is not None:
            model.backbone.load_lora(lora)
        if kvm is not None:
            model.backbone.kvmem.load_state_dict(kvm)
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(f"resumed at step {step}")

    text_names = [n for n in args.train.split(",") if n]
    chat_names = [n for n in args.train_chat.split(",") if n]
    use_teacher = args.kl_weight > 0
    if use_teacher:
        train_ds = MixedTeacherDataset(text_names, chat_names, args.seq_len, cfg.meta_context, args.chat_fraction, seed=args.seed)
        print(f"teacher caches found for {len(train_ds.teachers)}/{len(chat_names)} chat corpora", flush=True)
    else:
        train_ds = MixedDataset(text_names, chat_names, args.seq_len, cfg.meta_context, args.chat_fraction, seed=args.seed)
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_teacher if use_teacher else collate_masked,
                    drop_last=True, num_workers=1, generator=torch.Generator().manual_seed(args.seed + step))
    val_loaders = {n: DataLoader(MixedDataset([n], [], args.seq_len, cfg.meta_context), batch_size=args.batch,
                                 collate_fn=collate_masked) for n in args.val.split(",") if n}
    val_loaders.update({n: DataLoader(MixedDataset([], [n], args.seq_len, cfg.meta_context), batch_size=args.batch,
                                      collate_fn=collate_masked) for n in args.val_chat.split(",") if n})

    def lr_at(s):
        # warmup -> constant -> cosine decay over the last `decay_frac` of the run (WSD-style, so a
        # resumed run with a larger --steps simply extends the constant phase)
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        start = int(args.steps * (1 - args.decay_frac))
        if s < start:
            return args.lr
        t = (s - start) / max(1, args.steps - start)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, t)))

    log = open(out / "log.jsonl", "a")
    prog = Progress(args.steps, label="train", start_done=step)
    model.train()
    gen = torch.Generator().manual_seed(args.seed + step)
    t_last = time.time()
    it = iter(dl)
    micro = 0
    nan_steps = 0
    best_eval = float("inf")
    while step < args.steps:
        while mem_available_gib() < args.mem_floor:
            print(f"MemAvailable {mem_available_gib():.1f} GiB < floor; waiting", flush=True); time.sleep(30)
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        teacher = (batch[3].to(device), batch[4].to(device)) if len(batch) == 5 else None
        far = batch[2].to(device)
        batch, mask = batch[0].to(device), batch[1].to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g.get("lr_scale", 1.0)
        if args.anneal_prefix:
            a0, a1 = (int(x) for x in args.anneal_prefix.split(","))
            model.prefix_blend = min(1.0, max(0.0, (step - a0) / max(1, a1 - a0)))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            res = model(batch, window_fraction=args.window_fraction, generator=gen, loss_mask=mask, teacher=teacher, needs_far=far)
        if not torch.isfinite(res.loss):
            nan_steps += 1
            print(f"non-finite loss at step {step + 1} (skip {nan_steps})", flush=True)
            opt.zero_grad(set_to_none=True)
            if nan_steps > 20:
                raise SystemExit("too many non-finite losses; aborting")
            continue
        (res.loss / args.grad_accum).backward()
        micro += 1
        if micro < args.grad_accum:
            continue
        micro = 0
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        if not torch.isfinite(gnorm):
            nan_steps += 1
            print(f"non-finite grad at step {step + 1} (skip {nan_steps})", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        prog.update(step)
        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_last; t_last = time.time()
            rec = {f"rec{l}": v.item() for l, v in res.rec_per_level.items()}
            rec.update({f"mem{k}": v.item() for k, v in res.mem_per_lag.items()})
            entry = {"step": step, "loss": res.loss.item(), "token_loss": res.token_loss.item(),
                     "rec_loss": res.rec_loss.item(), "mem_loss": res.mem_loss.item(), "prefix_blend": model.prefix_blend,
                     "cf_loss": res.cf_loss.item(), "kl_loss": res.kl_loss.item(),
                     "anchor_loss": res.anchor_loss.item(), "rank_loss": res.rank_loss.item(), **rec, "lr": lr_at(step - 1), "gnorm": gnorm.item(),
                     "sec_per_step": dt / (args.log_every if step > 1 else 1),
                     "mem_avail_gib": mem_available_gib(),
                     "cuda_peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0,
                     **prog.fields()}
            print(prog.line(), flush=True)
            print(json.dumps(entry), flush=True); log.write(json.dumps(entry) + "\n"); log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, val_loaders, device, args.eval_batches)
            entry = {"step": step, "eval": ev}
            print(json.dumps(entry), flush=True); log.write(json.dumps(entry) + "\n"); log.flush()
            score = sum(v["token_loss"] for v in ev.values()) / max(1, len(ev))
            if score == score and score < best_eval:          # not NaN and improved
                best_eval = score
                torch.save({"model": trainable_state(model), "step": step, "config": cfg.to_dict(), "eval": ev}, out / "best.pt")
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": trainable_state(model), "opt": opt.state_dict(), "step": step,
                        "config": cfg.to_dict()}, ck)
    print("done", flush=True)


if __name__ == "__main__":
    main()
