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
    weights = {k: v.to(dtype).contiguous() for k, v in state["model"].items() if not k.startswith("backbone.")}
    save_file(weights, str(out / "adapter.safetensors"), metadata={"format": "pt"})
    base_abs = str(Path(base_model).resolve())
    meta = {"implementation": "mPHOTON (PHOTON-modoki); verification-only re-implementation, see LICENSE",
            "photon": cfg.to_dict(), "base_model": base_abs, "step": state.get("step"),
            "dtype": str(dtype).replace("torch.", ""), "source_run": str(run.resolve()),
            "n_params": sum(v.numel() for v in weights.values())}
    (out / "photon_config.json").write_text(json.dumps(meta, indent=2))
    if link_base:
        link = out / "base"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(base_abs, link)
        meta["base_model"] = "base"
        (out / "photon_config.json").write_text(json.dumps(meta, indent=2))
    return out


def load_adapter(adapter_dir: str | Path):
    """-> (PhotonConfig, state_dict (cpu), meta dict with absolute 'base_model')."""
    adapter_dir = Path(adapter_dir)
    meta = json.loads((adapter_dir / "photon_config.json").read_text())
    base = meta["base_model"]
    if not os.path.isabs(base):
        base = str((adapter_dir / base).resolve())
    meta["base_model"] = base
    cfg = PhotonConfig.from_dict(meta["photon"])
    weights = load_file(str(adapter_dir / "adapter.safetensors"))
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
