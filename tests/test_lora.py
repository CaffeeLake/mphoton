"""LoRA on the tiny Inkling2Loop text model (CPU)."""
import json
import torch

from photon import lora as L
from tests.test_inkling_prefix import tiny_text_model


def test_attach_roundtrip_and_names(tmp_path):
    text = tiny_text_model()
    ids = torch.randint(0, 97, (2, 12))
    with torch.no_grad():
        ref = text(input_ids=ids, use_cache=False).last_hidden_state.clone()
    n = L.attach_lora(text, rank=4, alpha=8)
    assert n == 12 * 4
    with torch.no_grad():
        out0 = text(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.allclose(out0, ref, atol=1e-5)                       # B = 0 at init: identity
    # gradients reach the adapters (frozen base)
    for p in text.parameters():
        p.requires_grad_(False)
    for p in L.lora_parameters(text):
        p.requires_grad_(True)
    text(input_ids=ids, use_cache=False).last_hidden_state.float().pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in L.lora_parameters(text))
    # perturb B, export, reload into a fresh model, compare outputs
    with torch.no_grad():
        for m in text.modules():
            if isinstance(m, L.LoRALinear):
                m.lora_B.normal_(std=0.05)
        out1 = text(input_ids=ids, use_cache=False).last_hidden_state.clone()
    assert not torch.allclose(out1, ref, atol=1e-3)
    sd = L.lora_state_dict(text)
    keys = sorted(sd)
    assert keys[0] == "base_model.model.model.llm.layers.0.attn.wk_dv.lora_A.weight"
    assert any(k.endswith("layers.11.attn.wo_ud.lora_B.weight") for k in keys)
    assert sd["base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight"].shape == (4, 64)
    assert sd["base_model.model.model.llm.layers.0.attn.wq_du.lora_B.weight"].shape[1] == 4
    d = L.save_peft_adapter(text, tmp_path / "lora", "base")
    cfg = json.loads((d / "adapter_config.json").read_text())
    assert cfg["r"] == 4 and cfg["lora_alpha"] == 8 and set(cfg["target_modules"]) == {"wq_du", "wk_dv", "wv_dv", "wo_ud"}
    fresh = tiny_text_model(); L.attach_lora(fresh, rank=4, alpha=8)
    from safetensors.torch import load_file
    assert L.load_lora_state_dict(fresh, load_file(str(d / "adapter_model.safetensors"))) == 48
    with torch.no_grad():
        out2 = fresh(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.allclose(out2.float(), out1.float(), atol=2e-2)         # bf16 export
