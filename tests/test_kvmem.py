"""KV-memory injection on the tiny Inkling2Loop text model (CPU)."""
import torch

from photon import kvmem
from tests.test_inkling_prefix import tiny_text_model


def test_kvmem_identity_then_effect():
    text = tiny_text_model()
    cfg = text.config
    kvmem.register()
    ids = torch.randint(0, 97, (2, 10))
    with torch.no_grad():
        ref = text(input_ids=ids, use_cache=False).last_hidden_state.clone()
        text.config._attn_implementation = "photon_kvmem"
        # no slots -> identical to eager
        same = text(input_ids=ids, use_cache=False).last_hidden_state
        assert torch.allclose(same, ref, atol=1e-5)
        proj = kvmem.KVMemProjector(d_latent=24, n_layers=cfg.num_hidden_layers, n_kv_heads=cfg.num_key_value_heads,
                                    n_heads=cfg.num_attention_heads, head_dim=cfg.head_dim, slots=3, rank=8)
        latent = torch.randn(2, 24)
        slots = proj(latent)
        # zero-initialised V: attention mass moves to the slots but adds zero -> output changes only via renormalisation
        with kvmem.inject(slots):
            zero_v = text(input_ids=ids, use_cache=False).last_hidden_state
        assert zero_v.shape == ref.shape and torch.isfinite(zero_v).all()
        # non-zero V -> output depends on the latent
        for p in proj.v_up.parameters():
            p.normal_(std=0.05)
        with kvmem.inject(proj(latent)):
            a = text(input_ids=ids, use_cache=False).last_hidden_state
        with kvmem.inject(proj(torch.randn(2, 24))):
            b = text(input_ids=ids, use_cache=False).last_hidden_state
        assert not torch.allclose(a, b, atol=1e-4)
    # gradient reaches the projector through the frozen model
    for p in text.parameters():
        p.requires_grad_(False)
    with kvmem.inject(proj(latent)):
        text(input_ids=ids, use_cache=False).last_hidden_state.float().pow(2).mean().backward()
    assert proj.k_up.weight.grad is not None and proj.head_bias.grad is not None
    text.config._attn_implementation = "eager"
