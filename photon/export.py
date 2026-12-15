"""Export a trained run as a self-contained *adapter directory* and load it back.

The base LLM is **not** touched: it stays in its shipped NVFP4/MXFP8 form and is
referenced (or symlinked) from the adapter directory. Only the hierarchy
(encoders, chunkers, converters, upper decoders, start latents; ~0.4 GB bf16)
is written. No re-quantisation is involved, so none of the precision traps of
re-packing block-scaled weights (see ``../transformers/block_quant.py``) apply.

Layout:
  <out>/photon_config.json   {"photon": PhotonConfig, "base_model": ..., "step": ..., "dtype": "bfloat16"}
  <out>/adapter.safetensors  hierarchy weights
  <out>/base -> symlink to the base model directory (optional, --link-base)

Usage:
  .venv/bin/python -m photon.export --run runs/ink16x4 --out models/photon-ink16x4 --link-base
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import PhotonConfig

DEFAULT_BASE = "../Inkling-2-Mini-Uncensored-V1"


def export_adapter(run: Path, out: Path, base_model: str = DEFAULT_BASE, link_base: bool = False,
                   dtype: torch.dtype = torch.bfloat16, checkpoint: str = "last.pt") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    cfg = PhotonConfig.load(run / "config.json")
    state = torch.load(run / checkpoint, map_location="cpu", weights_only=False)
    lora = state["model"].pop("__lora__", None)
    kvm = state["model"].pop("__kvmem__", None)
    weights = {k: v.to(dtype).contiguous() for k, v in state["model"].items() if not k.startswith("backbone.")}
    if kvm:
        weights.update({f"kvmem.{k}": v.to(dtype).contiguous() for k, v in kvm.items()})
    save_file(weights, str(out / "adapter.safetensors"), metadata={"format": "pt"})
    # Paths are stored relative to the adapter directory (portable; no machine-specific prefixes).
    base_abs = Path(base_model).resolve()
    base_rel = os.path.relpath(base_abs, out.resolve())
    meta = {"implementation": "mPHOTON (PHOTON-modoki); verification-only re-implementation, see LICENSE",
            "photon": cfg.to_dict(), "base_model": base_rel, "step": state.get("step"),
            "dtype": str(dtype).replace("torch.", ""), "source_run": os.path.relpath(run.resolve(), out.resolve()),
            "n_params": sum(v.numel() for v in weights.values())}
    if lora:
        # PEFT-format LoRA for the LLM's attention projections (served by vLLM's Inkling2 LoRA support)
        ldir = out / "lora"; ldir.mkdir(exist_ok=True)
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in lora.items()}, str(ldir / "adapter_model.safetensors"),
                  metadata={"format": "pt"})
        (ldir / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": os.path.relpath(base_abs, (out / "lora").resolve()),
            "r": cfg.lora_rank, "lora_alpha": cfg.lora_alpha, "lora_dropout": 0.0, "bias": "none",
            "fan_in_fan_out": False, "init_lora_weights": True, "use_rslora": False,
            "target_modules": ["wq_du", "wk_dv", "wv_dv", "wo_ud"], "modules_to_save": None,
            "rank_pattern": {}, "alpha_pattern": {}}, indent=2))
        meta["lora"] = {"dir": "lora", "rank": cfg.lora_rank, "alpha": cfg.lora_alpha,
                        "n_params": sum(v.numel() for v in lora.values())}
    (out / "photon_config.json").write_text(json.dumps(meta, indent=2))
    if link_base:
        link = out / "base"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(base_rel, link)                 # relative symlink
        meta["base_model"] = "base"
        (out / "photon_config.json").write_text(json.dumps(meta, indent=2))
    return out


def load_adapter(adapter_dir: str | Path):
    """-> (PhotonConfig, state_dict (cpu), meta dict with absolute 'base_model').

    The base checkpoint is found, in order: ``$MPHOTON_BASE_MODEL`` (a directory), then
    ``photon_config.json["base_model"]`` relative to the adapter directory (usually the ``base``
    symlink that ``--link-base`` creates; a downloaded adapter has no symlink and needs one of the two)."""
    adapter_dir = Path(adapter_dir)
    meta = json.loads((adapter_dir / "photon_config.json").read_text())
    base = os.environ.get("MPHOTON_BASE_MODEL") or meta["base_model"]
    if not os.path.isabs(base):
        base = str((adapter_dir / base).resolve())
    if not Path(base).is_dir():
        raise FileNotFoundError(
            f"base model not found at {base}. Download Uniboshi/Inkling-2-Mini-Uncensored-V1 and either "
            f"symlink it as {adapter_dir / 'base'} or set MPHOTON_BASE_MODEL=/path/to/it (see the adapter README).")
    meta["base_model"] = base
    cfg = PhotonConfig.from_dict(meta["photon"])
    weights = load_file(str(adapter_dir / "adapter.safetensors"))
    if "lora" in meta:
        meta["lora_path"] = str((adapter_dir / meta["lora"]["dir"]).resolve())
        meta["lora_tensors"] = load_file(str(adapter_dir / meta["lora"]["dir"] / "adapter_model.safetensors"))
    return cfg, weights, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--checkpoint", default="last.pt")
    ap.add_argument("--link-base", action="store_true")
    args = ap.parse_args()
    out = export_adapter(Path(args.run), Path(args.out), args.base, args.link_base, checkpoint=args.checkpoint)
    cfg, w, meta = load_adapter(out)
    print(f"wrote {out}: {meta['n_params']/1e6:.1f}M params, step {meta['step']}, base {meta['base_model']}")


if __name__ == "__main__":
    main()
