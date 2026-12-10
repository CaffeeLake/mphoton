"""LoRA on the frozen token decoder's attention projections (mPHOTON addition, see HANDOVER 3j).

Trained jointly with the hierarchy through the HF backbone; exported in PEFT format with the
checkpoint's module names (``model.llm.layers.N.attn.wq_du`` ...) so vLLM's Inkling2 LoRA support
(``vllm/models/inkling2/nvidia/lora.py``: attention projections, NVFP4 base stays packed) serves
it. Expert LoRA is not used (vLLM needs BF16 experts for it).

Module map (transformers name -> checkpoint name): self_attn.q_proj.linear -> attn.wq_du,
k_proj.linear -> attn.wk_dv, v_proj.linear -> attn.wv_dv, o_proj.linear -> attn.wo_ud.
Loop layers 6-17 are executed three times per forward; one adapter per module, shared, like the weights.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn

TARGETS = {"self_attn.q_proj.linear": "attn.wq_du", "self_attn.k_proj.linear": "attn.wk_dv",
           "self_attn.v_proj.linear": "attn.wv_dv", "self_attn.o_proj.linear": "attn.wo_ud"}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank, self.alpha = rank, alpha
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        # fp32 adapter path, outside autocast so the low-rank product does not run in bf16 (NaN at lr 3e-4 once)
        with torch.autocast(device_type="cuda", enabled=False):
            xf = self.dropout(x).float()
            delta = (xf @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return out + delta.to(out.dtype)


def attach_lora(text_model: nn.Module, rank: int = 32, alpha: float | None = None, dropout: float = 0.0,
                targets: dict[str, str] = TARGETS) -> int:
    """Wrap the target nn.Linear modules of every decoder layer. Returns the number of adapters."""
    alpha = rank if alpha is None else alpha
    n = 0
    for layer in text_model.layers:
        for name in targets:
            parent_name, attr = name.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            base = getattr(parent, attr)
            if isinstance(base, LoRALinear):
                continue
            assert isinstance(base, nn.Linear), (name, type(base))
            setattr(parent, attr, LoRALinear(base, rank, alpha, dropout))
            n += 1
    return n


def lora_parameters(text_model: nn.Module):
    for m in text_model.modules():
        if isinstance(m, LoRALinear):
            yield m.lora_A
            yield m.lora_B


def lora_state_dict(text_model: nn.Module, prefix: str = "model.llm.") -> dict[str, torch.Tensor]:
    """PEFT-format tensors with checkpoint module names: base_model.model.<prefix>layers.N.attn.wq_du.lora_A.weight."""
    out = {}
    for i, layer in enumerate(text_model.layers):
        for hf_name, ck_name in TARGETS.items():
            parent_name, attr = hf_name.rsplit(".", 1)
            m = getattr(layer.get_submodule(parent_name), attr)
            if isinstance(m, LoRALinear):
                key = f"base_model.model.{prefix}layers.{i}.{ck_name}"
                out[f"{key}.lora_A.weight"] = m.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
                out[f"{key}.lora_B.weight"] = m.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
    return out


def load_lora_state_dict(text_model: nn.Module, sd: dict[str, torch.Tensor], prefix: str = "model.llm.") -> int:
    n = 0
    for i, layer in enumerate(text_model.layers):
        for hf_name, ck_name in TARGETS.items():
            parent_name, attr = hf_name.rsplit(".", 1)
            m = getattr(layer.get_submodule(parent_name), attr)
            key = f"base_model.model.{prefix}layers.{i}.{ck_name}"
            if isinstance(m, LoRALinear) and f"{key}.lora_A.weight" in sd:
                with torch.no_grad():
                    m.lora_A.copy_(sd[f"{key}.lora_A.weight"].to(m.lora_A.dtype))
                    m.lora_B.copy_(sd[f"{key}.lora_B.weight"].to(m.lora_B.dtype))
                n += 1
    return n


def save_peft_adapter(text_model: nn.Module, out_dir: str | Path, base_model_path: str) -> Path:
    from safetensors.torch import save_file
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mods = [m for m in text_model.modules() if isinstance(m, LoRALinear)]
    assert mods, "no LoRA modules attached"
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": str(base_model_path),
           "r": mods[0].rank, "lora_alpha": mods[0].alpha, "lora_dropout": 0.0, "bias": "none",
           "fan_in_fan_out": False, "init_lora_weights": True, "use_rslora": False,
           "target_modules": sorted({v.rsplit(".", 1)[1] for v in TARGETS.values()}),
           "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {}}
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    save_file(lora_state_dict(text_model), str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    return out_dir
