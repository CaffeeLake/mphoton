"""Quality evaluation of a trained PHOTON run against the vanilla LLM.

  .venv/bin/python eval.py --run runs/ink16x4 [--ppl] [--gen] [--needle]

--ppl    held-out PPL: vanilla Inkling (full 2048 context, teacher forced) vs PHOTON.
--gen    greedy continuations: vanilla vs PHOTON RecGen vs PHOTON HierGen.
--needle codeword at the start of a long filler prompt, question at the end
         (the note.com check), for several prompt lengths and both modes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from photon.config import PhotonConfig
from photon.data import PackedDataset, collate, load_corpus
from photon.inkling_hf import InklingHFBackbone
from photon.model import PhotonModel
from photon.progress import Progress

MODEL_ID = "../Inkling-2-Mini-Uncensored-V1"


def load_run(run: Path):
    cfg = PhotonConfig.load(run / "config.json")
    backbone = InklingHFBackbone(MODEL_ID, activation_checkpointing=False, encoder_layers=getattr(cfg, "encoder_layers", 0),
                                 lora_rank=getattr(cfg, "lora_rank", 0), lora_alpha=getattr(cfg, "lora_alpha", None) or None,
                                 kv_slots=getattr(cfg, "kv_slots", 0), kv_rank=getattr(cfg, "kv_rank", 256), kv_mass=getattr(cfg, "kv_mass", 16.0), kv_latent_dim=cfg.dims[1])
    model = PhotonModel(cfg, backbone)
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    lora = state["model"].pop("__lora__", None); kvm = state["model"].pop("__kvmem__", None)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if lora is not None:
        print("loaded LoRA adapters:", backbone.load_lora(lora))
    if kvm is not None:
        backbone.kvmem.load_state_dict(kvm); print("loaded KV-memory projector")
    assert all(k.startswith("backbone.") for k in missing), missing[:5]
    for n, p in model.named_parameters():
        if not n.startswith("backbone."):
            p.data = p.data.to("cuda")
    model.eval()
    print(f"loaded {run} step {state['step']}")
    return cfg, model, backbone


@torch.no_grad()
def vanilla_loss(backbone, batch):
    """Mean next-token loss of the LLM on (B, T) with full causal context (token 0 excluded)."""
    emb = backbone.decoder_embed(batch)
    hidden = backbone.decode(emb)
    logits = backbone.logits(hidden[:, :-1])
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1)).item()


@torch.no_grad()
def photon_loss(model, batch, include_first: bool = False):
    out = model(batch, return_logits=True)
    logits = out.logits
    if include_first:
        return out.token_loss.item()
    # drop position 0 so the comparison with the vanilla model is on the same targets
    return torch.nn.functional.cross_entropy(logits[:, 1:].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1)).item()


def run_ppl(model, backbone, cfg, names, batches, batch_size, seq_len):
    res = {}
    prog = Progress(len(names) * batches, label="ppl")
    for name in names:
        dl = DataLoader(PackedDataset([name], seq_len, cfg.meta_context), batch_size=batch_size, collate_fn=collate)
        v, p, n = 0.0, 0.0, 0
        for i, b in enumerate(dl):
            if i >= batches:
                break
            prog.update(prog.done + 1); print(prog.line(), flush=True)
            b = b.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v += vanilla_loss(backbone, b)
                p += photon_loss(model, b)
            n += 1
        res[name] = {"vanilla_ppl": math.exp(v / n), "photon_ppl": math.exp(p / n), "tokens": n * batch_size * (seq_len - 1)}
        print(name, json.dumps(res[name]), flush=True)
    return res


@torch.no_grad()
def vanilla_generate(backbone, ids, n_new):
    cache = backbone.new_cache()
    h = backbone.decode_step(backbone.decoder_embed(ids), cache)
    out = []
    for _ in range(n_new):
        nxt = backbone.logits(h[:, -1]).argmax(-1, keepdim=True)
        out.append(nxt)
        h = backbone.decode_step(backbone.decoder_embed(nxt), cache)
    return torch.cat(out, 1)


def chat_ids(tok, user_text: str) -> torch.Tensor:
    """Chat-formatted prompt with an empty thinking block so the answer starts immediately."""
    ids = tok.apply_chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True,
                                  tokenize=True, return_dict=True, reasoning_effort=0.0)["input_ids"]
    prefill = "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
    text = tok.decode(ids) + prefill
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


def run_gen(model, backbone, tok, prompts, n_new):
    prog = Progress(len(prompts), label="gen")
    for p in prompts:
        print(prog.line(), flush=True)
        ids = tok(p, return_tensors="pt").input_ids.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = vanilla_generate(backbone, ids, n_new)
            r = model.generate(ids, n_new, mode="rec", chunked=False)
            h = model.generate(ids, n_new, mode="hier", chunked=False)
        print("=" * 80); print("PROMPT :", p)
        print("VANILLA:", repr(tok.decode(v[0])))
        print("RECGEN :", repr(tok.decode(r[0])))
        print("HIERGEN:", repr(tok.decode(h[0])))
        prog.update(prog.done + 1)


def run_needle(model, backbone, tok, lengths, codeword="MAPLE-SEVEN"):
    filler_src = load_corpus("val_en")
    results = {}
    prog = Progress(len(lengths), label="needle")
    for L in lengths:
        print(prog.line(), flush=True)
        head = f"The archive access label is {codeword}. Remember it.\n\n"
        filler = tok.decode(torch.from_numpy(filler_src[1000:1000 + L].astype("int64")))
        question = "\n\nWhat is the archive access label I told you at the start? Reply with just the label."
        ids = chat_ids(tok, head + filler + question).cuda()
        row = {"prompt_tokens": ids.shape[1]}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, fn in (("vanilla", lambda: vanilla_generate(backbone, ids, 12)),
                             ("rec", lambda: model.generate(ids, 12, mode="rec", chunked=False)),
                             ("hier", lambda: model.generate(ids, 12, mode="hier", chunked=False))):
                t0 = time.time(); out = fn(); torch.cuda.synchronize()
                text = tok.decode(out[0], skip_special_tokens=True)
                row[name] = {"answer": text, "hit": codeword in text, "sec": round(time.time() - t0, 1)}
        results[L] = row
        prog.update(prog.done + 1)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ppl", action="store_true")
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--needle", action="store_true")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--needle-lengths", default="512,2048,8192")
    args = ap.parse_args()
    run = Path(args.run)
    cfg, model, backbone = load_run(run)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    report = {}
    if args.ppl:
        report["ppl"] = run_ppl(model, backbone, cfg, ["val_en", "val_ja", "wikitext"], args.batches, args.batch_size, args.seq_len)
    if args.gen:
        prompts = ["The history of the Roman Empire begins with",
                   "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
                   "東京は日本の首都であり、"]
        run_gen(model, backbone, tok, prompts, args.new_tokens)
    if args.needle:
        report["needle"] = run_needle(model, backbone, tok, [int(x) for x in args.needle_lengths.split(",")])
    (run / "eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
