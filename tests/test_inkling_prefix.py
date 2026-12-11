"""pre_loop_hidden (mid-layer encoder input) == the stock Inkling2Loop forward's input to the loop,
checked on a tiny random config on CPU."""
import torch
import pytest
from transformers import Inkling2LoopTextConfig, Inkling2LoopTextModel

from photon.inkling_hf import InklingHFBackbone


def tiny_text_model():
    cfg = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=12, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
                                 vocab_size=97, n_routed_experts=4, num_experts_per_tok=2, intermediate_size=32,
                                 d_rel=4, rel_extent=16, sliding_window_size=8, n_layers_per_attn_res_block=6,
                                 loop_config={"core_start": 6, "core_end": 12, "num_passes": 2, "gate_rank": 8})
    torch.manual_seed(0)
    m = Inkling2LoopTextModel(cfg).eval()
    return m


def test_pre_loop_hidden_matches_stock_forward():
    text = tiny_text_model()
    bb = InklingHFBackbone.__new__(InklingHFBackbone)
    torch.nn.Module.__init__(bb)
    bb.text, bb.model_dtype, bb.encoder_layers = text, torch.float32, 6
    ids = torch.randint(0, 97, (2, 20))
    captured = {}

    def hook(module, args, kwargs):
        captured["x"] = args[0].clone()
    h = text.layers[6].register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        text(input_ids=ids, use_cache=False)
        got = bb.pre_loop_hidden(text.embed_tokens(ids), 6)
    h.remove()
    assert torch.allclose(got, captured["x"], atol=1e-4), (got - captured["x"]).abs().max()
    # fewer layers also run
    with torch.no_grad():
        got3 = bb.pre_loop_hidden(text.embed_tokens(ids), 3)
    assert got3.shape == got.shape and not torch.allclose(got3, got)


def test_llm_encoder_partial_layers_history_cache():
    """Partial-layer LLMEncoder: cached stepping == one-shot forward (tiny Inkling2Loop text model)."""
    from photon.backbone import LLMEncoder
    from photon.inkling_hf import InklingHFBackbone
    text = tiny_text_model()
    bb = InklingHFBackbone.__new__(InklingHFBackbone)
    torch.nn.Module.__init__(bb)
    bb.text, bb.model_dtype, bb.encoder_layers, bb.dim = text, torch.float32, 0, 64
    bb.decoder_embed_scale = lambda: 1.0
    enc = LLMEncoder(bb, n_layers=3)
    x = torch.randn(2, 7, 64)
    with torch.no_grad():
        one = enc(x)
        c = enc.new_cache()
        a = enc(x[:, :4], c); b = enc(x[:, 4:], c)
    assert torch.allclose(torch.cat([a, b], 1), one, atol=1e-4)
    assert c.seq_len == 7 and c.num_bytes() > 0
