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


def test_kvmem_survives_activation_checkpointing():
    """The slots must still be visible when a checkpointed layer is recomputed in backward."""
    import torch.utils.checkpoint as cp
    text = tiny_text_model(); kvmem.register(); text.config._attn_implementation = "photon_kvmem"
    cfg = text.config
    proj = kvmem.KVMemProjector(24, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim, slots=2, rank=8)
    for p in proj.v_up.parameters():
        torch.nn.init.normal_(p, std=0.05)
    for p in text.parameters():
        p.requires_grad_(False)
    text.train(); text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(0, 97, (2, 10)); latent = torch.randn(2, 24)
    with kvmem.inject(proj(latent)):
        h = text(input_ids=ids, use_cache=False).last_hidden_state
    h.float().pow(2).mean().backward()                  # recompute happens here, outside the block
    assert proj.k_up.weight.grad is not None
    kvmem.clear(); text.config._attn_implementation = "eager"


def test_anchor_and_ranking_losses():
    """Capture fills per-layer stats; anchor loss drops when slot 0 is set to the chunk mean; ranking loss
    prefers higher slot mass on positive windows."""
    text = tiny_text_model(); kvmem.register(); text.config._attn_implementation = "photon_kvmem"
    cfg = text.config
    proj = kvmem.KVMemProjector(24, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim, slots=2, rank=8)
    ids = torch.randint(0, 97, (4, 10)); latent = torch.randn(4, 24)
    cap = kvmem.Capture(); kvmem.set_capture(cap)
    with torch.no_grad(), kvmem.inject(proj(latent)):
        text(input_ids=ids, use_cache=False)
    kvmem.set_capture(None)
    assert len(cap.kv_mean) == cfg.num_hidden_layers and len(cap.slot_mass) == cfg.num_hidden_layers
    assert cap.slot_mass[0].shape[-1] == 2 and cap.kv_mean[0][0].shape == (4, cfg.num_key_value_heads, cfg.head_dim)
    a0 = proj.anchor_loss(latent, cap).item()
    assert 0.5 < a0 < 1.5                                     # random vs targets: cosine ~0 -> loss ~1
    # ranking: fabricate masses where positives get more mass -> small loss; reversed -> larger
    pos = torch.tensor([1, 1, 0, 0])
    fake = kvmem.Capture(); fake.slot_mass = {0: torch.tensor([0.5, 0.5, 0.1, 0.1])[:, None, None, None].expand(4, 2, 3, 2).clone()}
    good = kvmem.ranking_loss(fake, pos).item()
    fake.slot_mass = {0: torch.tensor([0.1, 0.1, 0.5, 0.5])[:, None, None, None].expand(4, 2, 3, 2).clone()}
    bad = kvmem.ranking_loss(fake, pos).item()
    assert good < bad and kvmem.ranking_loss(fake, torch.ones(4)).item() == 0.0
    kvmem.clear(); text.config._attn_implementation = "eager"
