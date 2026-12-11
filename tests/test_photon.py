import math

import pytest
import torch

from photon.backbone import ScratchBackbone, greedy
from photon.config import tiny_config
from photon.model import PhotonModel


def make(L=2, seed=0):
    torch.manual_seed(seed)
    cfg = tiny_config(L=L)
    bb = ScratchBackbone(cfg, cfg.token_decoder)
    return cfg, PhotonModel(cfg, bb).eval()


@pytest.mark.parametrize("L", [1, 2, 3])
def test_forward_shapes_and_loss(L):
    cfg, model = make(L)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    out = model(ids, return_logits=True)
    assert out.logits.shape == (2, T, cfg.vocab_size)
    assert torch.isfinite(out.loss)
    assert set(out.rec_per_level) == set(range(2, L + 1))
    # a random model predicts ~uniform: loss ~ log V
    assert abs(out.token_loss.item() - math.log(cfg.vocab_size)) < 1.0


def test_causality():
    """Logit for token t must not depend on tokens >= t."""
    cfg, model = make(2)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    base = model(ids, return_logits=True).logits[0]
    for t in [1, 5, 6, 7, 11, 12, 13, T - 1]:
        ids2 = ids.clone()
        ids2[0, t] = (ids2[0, t] + 1) % cfg.vocab_size
        lg = model(ids2, return_logits=True).logits[0]
        assert torch.allclose(base[:t], lg[:t], atol=1e-5), f"future token {t} leaked"
        # the prediction *of* token t (made at position t) may legitimately differ
        # from t+1 on; token t itself is predicted from the past so it must match too
        assert torch.allclose(base[t], lg[t], atol=1e-5)
        # and it should actually change afterwards somewhere (sanity: model is not degenerate)
        assert not torch.allclose(base[t + 1:], lg[t + 1:], atol=1e-5) if t + 1 < T else True


@pytest.mark.parametrize("L", [1, 2, 3])
@pytest.mark.parametrize("mode", ["rec", "hier"])
def test_generation_matches_teacher_forcing(L, mode):
    """Greedy step-by-step logits must equal the teacher-forced logits on the
    same sequence (prefix of arbitrary length, remainder streamed)."""
    cfg, model = make(L)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    tf = model(ids, return_logits=True).logits
    for P in [1, cfg.chunk_sizes[0], cfg.chunk_sizes[0] + 1, cfg.meta_context, cfg.meta_context + 2, T - 1]:
        # logits[:, t] is the prediction OF token t; after consuming P tokens we predict token P
        state, logits = model.prefill(ids[:, :P], mode)
        assert torch.allclose(logits, tf[:, P], atol=1e-4), f"P={P} prefill"
        for t in range(P, T - 1):
            logits = model.step(state, ids[:, t])
            assert torch.allclose(logits, tf[:, t + 1], atol=1e-4), f"P={P} t={t} {mode}"


def test_rec_equals_hier_when_consistent():
    """If the decoder reconstructions equal the encoder states, RecGen == HierGen."""
    cfg, model = make(2)
    T = cfg.meta_context * 2
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    # force consistency: monkeypatch G^(2) to emit F^(1)'s outputs -> not expressible in
    # general; instead check the two modes only differ via the top-level input:
    s_rec, l_rec = model.prefill(ids[:, :1], "rec")
    s_hier, l_hier = model.prefill(ids[:, :1], "hier")
    assert torch.allclose(l_rec, l_hier)
    # until the first top-level boundary they must agree exactly
    for t in range(1, cfg.meta_context):
        a = model.step(s_rec, ids[:, t])
        b = model.step(s_hier, ids[:, t])
        assert torch.allclose(a, b, atol=1e-5)
    # at the boundary the top-level input differs (Xhat vs X); the difference reaches the
    # token level once the next token chunk closes and G^(2) emits a new Xhat^(1)
    C1 = cfg.chunk_sizes[0]
    for t in range(cfg.meta_context, cfg.meta_context + C1 - 1):
        a = model.step(s_rec, ids[:, t])
        b = model.step(s_hier, ids[:, t])
        assert torch.allclose(a, b, atol=1e-5)
    a = model.step(s_rec, ids[:, cfg.meta_context + C1 - 1])
    b = model.step(s_hier, ids[:, cfg.meta_context + C1 - 1])
    assert (a - b).abs().max() > 1e-6   # tiny random model: differences are small but present


def test_generate_chunked_equals_stepwise():
    cfg, model = make(2)
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    a = model.generate(prompt, 17, mode="rec", chunked=True)
    b = model.generate(prompt, 17, mode="rec", chunked=False)
    assert a.shape == (2, 17)
    assert torch.equal(a, b)


def test_cache_sizes_bounded():
    cfg, model = make(2)
    prompt = torch.randint(0, cfg.vocab_size, (1, 7))
    state, logits = model.prefill(prompt, "rec")
    C1, C2 = cfg.chunk_sizes
    for t in range(60):
        logits = model.step(state, greedy(logits))
        # token cache never exceeds R1 + C1 positions
        assert state.tok_cache.seq_len <= cfg.prefix_lens[0] + C1
        assert state.dec_caches[2].seq_len <= cfg.prefix_lens[1] + C2
    total = 7 + 60
    assert state.enc_caches[2].seq_len == total // (C1 * C2)
    assert 1 not in state.enc_caches   # rec mode drops the lower encoder cache


def test_hier_keeps_lower_cache():
    cfg, model = make(2)
    prompt = torch.randint(0, cfg.vocab_size, (1, 7))
    state, logits = model.prefill(prompt, "hier")
    for t in range(30):
        logits = model.step(state, greedy(logits))
    assert state.enc_caches[1].seq_len == (7 + 30) // cfg.chunk_sizes[0]


def test_config_roundtrip(tmp_path):
    cfg = tiny_config()
    cfg.save(tmp_path / "c.json")
    from photon.config import PhotonConfig
    cfg2 = PhotonConfig.load(tmp_path / "c.json")
    assert cfg2.to_dict() == cfg.to_dict()


def test_per_sequence_api_matches_generate():
    cfg, model = make(2)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    ref = model.generate(prompt, 20, mode="rec", chunked=True)
    state = model.init_state(prompt, "rec")
    out = []
    while len(out) < 20:
        known = model.open_chunk_tokens(state)
        n_new = min(cfg.chunk_sizes[0] - known.shape[1], 20 - len(out))
        new = model.backbone.generate_chunk(model.token_prefix(state), known, n_new)
        model.push_tokens(state, new)
        out += [new[:, i] for i in range(n_new)]
    assert torch.equal(torch.stack(out, 1), ref)


def test_loss_mask():
    cfg, model = make(2)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    full = model(ids).token_loss
    ones = model(ids, loss_mask=torch.ones(2, T, dtype=torch.bool)).token_loss
    assert torch.allclose(full, ones)
    mask = torch.zeros(2, T, dtype=torch.bool); mask[:, T // 2:] = True
    half = model(ids, loss_mask=mask).token_loss
    out = model(ids, return_logits=True)
    per = torch.nn.functional.cross_entropy(out.logits.reshape(-1, cfg.vocab_size), ids.reshape(-1), reduction="none").view(2, T)
    assert torch.allclose(half, per[:, T // 2:].mean(), atol=1e-5)
    # window subsampling only draws windows that contain masked-in tokens
    C1 = cfg.chunk_sizes[0]
    mask = torch.zeros(2, T, dtype=torch.bool); mask[0, :C1] = True       # exactly one window
    g = torch.Generator().manual_seed(0)
    sub = model(ids, loss_mask=mask, window_fraction=0.1, generator=g).token_loss
    assert torch.allclose(sub, per[0, :C1].mean(), atol=1e-5)


def test_memory_loss():
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    cfg.mem_lags, cfg.beta = [1, 2], 0.5
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    T = cfg.meta_context * 4
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    out = model(ids)
    assert set(out.mem_per_lag) == {1, 2} and torch.isfinite(out.mem_loss)
    assert torch.allclose(out.loss, out.token_loss + cfg.alpha * out.rec_loss + cfg.beta * out.mem_loss)
    # a lag longer than the number of level-1 units is skipped; beta=0 disables the term
    cfg.mem_lags = [1000]
    m2 = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    assert m2(ids).mem_per_lag == {}
    cfg.mem_lags, cfg.beta = [1], 0.0
    m3 = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    o3 = m3(ids); assert o3.mem_per_lag == {} and torch.allclose(o3.loss, o3.token_loss + cfg.alpha * o3.rec_loss)
    # heads do not touch generation
    state, lg = model.prefill(ids[:, :5], "rec"); assert lg.shape == (2, cfg.vocab_size)


def test_raw_prefix_stage1():
    """Stage 1: logits depend on the previous chunk's tokens, not on anything older; hierarchy unused."""
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    cfg.prefix_lens[0] = cfg.chunk_sizes[0]; cfg.raw_prefix = True
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    C1 = cfg.chunk_sizes[0]; T = cfg.meta_context * 2
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    out = model(ids, return_logits=True)
    assert out.rec_per_level == {} and torch.isfinite(out.loss)
    base = out.logits[0]
    ids2 = ids.clone(); ids2[0, 0] = (ids2[0, 0] + 1) % cfg.vocab_size       # chunk 0 token
    lg = model(ids2, return_logits=True).logits[0]
    assert not torch.allclose(base[C1:2 * C1], lg[C1:2 * C1], atol=1e-6)      # chunk 1 sees chunk 0 (prefix)
    assert torch.allclose(base[2 * C1:], lg[2 * C1:], atol=1e-6)              # chunk 2+ do not


def test_llm_encoder_variant():
    """F^(L) = the backbone itself: training forward, teacher-forced == streamed logits, cache accounting."""
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    cfg.dims[2] = cfg.decoder_dim; cfg.llm_encoder = True
    from photon.config import TransformerConfig
    cfg.encoder[1] = TransformerConfig(dim=cfg.decoder_dim, n_layers=0, n_heads=1)
    cfg.validate()
    bb = ScratchBackbone(cfg, cfg.token_decoder)
    model = PhotonModel(cfg, bb).eval()
    from photon.backbone import LLMEncoder
    assert isinstance(model.encoders[1], LLMEncoder)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    tf = model(ids, return_logits=True)
    assert torch.isfinite(tf.loss)
    for mode in ("rec", "hier"):
        P = cfg.meta_context + 2
        state, logits = model.prefill(ids[:, :P], mode)
        assert torch.allclose(logits, tf.logits[:, P], atol=1e-4)
        for t in range(P, T - 1):
            logits = model.step(state, ids[:, t])
            assert torch.allclose(logits, tf.logits[:, t + 1], atol=1e-4), (mode, t)
        assert state.cache_bytes(model)["encoder"] > 0
    # the top-level cache holds one entry per meta-context
    assert state.enc_caches[2].seq_len == (T - 1) // cfg.meta_context


def test_anneal_prefix_blend():
    """lam=0 equals the raw-prefix stage, lam=1 equals the normal path; eval mode always uses the converter."""
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    cfg.prefix_lens[0] = cfg.chunk_sizes[0]
    bb = ScratchBackbone(cfg, cfg.token_decoder)
    T = cfg.meta_context * 2
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    cfg.anneal_prefix = True
    model = PhotonModel(cfg, bb).train()
    model.prefix_blend = 0.0
    lam0 = model(ids, return_logits=True).logits
    cfg_raw = tiny_config(L=2); cfg_raw.prefix_lens[0] = cfg_raw.chunk_sizes[0]; cfg_raw.raw_prefix = True
    raw_model = PhotonModel(cfg_raw, bb).train()
    raw = raw_model(ids, return_logits=True).logits
    assert torch.allclose(lam0, raw, atol=1e-5)
    model.prefix_blend = 1.0
    lam1 = model(ids, return_logits=True).logits
    model.eval(); model.prefix_blend = 0.0                 # eval ignores the blend
    ev = model(ids, return_logits=True).logits
    assert torch.allclose(lam1, ev, atol=1e-5)
    model.train(); model.prefix_blend = 0.5
    mid = model(ids, return_logits=True).logits
    assert not torch.allclose(mid, lam0, atol=1e-4) and not torch.allclose(mid, lam1, atol=1e-4)
    # the hierarchy receives gradient at lam=0.5
    model.zero_grad(); model(ids).loss.backward()
    assert model.converter(1).proj.weight.grad is not None and model.converter(1).proj.weight.grad.abs().sum() > 0


def test_llm_encoder_level1_variant():
    """F^(1) = the backbone (level below the top): streamed == teacher-forced, both modes."""
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    from photon.config import TransformerConfig
    cfg.dims[1] = cfg.decoder_dim; cfg.llm_encoder = True; cfg.llm_encoder_level = 1
    cfg.encoder[0] = TransformerConfig(dim=cfg.decoder_dim, n_layers=0, n_heads=1)
    cfg.decoder[0] = TransformerConfig(dim=cfg.decoder_dim, n_layers=1, n_heads=2, ffn_dim=64)   # G^(2) in level-1 space
    cfg.validate()
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    from photon.backbone import LLMEncoder
    assert isinstance(model.encoders[0], LLMEncoder) and not isinstance(model.encoders[1], LLMEncoder)
    T = cfg.meta_context * 3
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    tf = model(ids, return_logits=True)
    # teacher forcing feeds encoder-side states upward (= HierGen); RecGen deviates after the first
    # top-level boundary by design, and with a wider latent the deviation exceeds the tolerance
    P = cfg.chunk_sizes[0] + 1
    state, logits = model.prefill(ids[:, :P], "hier")
    assert torch.allclose(logits, tf.logits[:, P], atol=1e-4)
    for t in range(P, T - 1):
        logits = model.step(state, ids[:, t])
        assert torch.allclose(logits, tf.logits[:, t + 1], atol=1e-4), t
    state, logits = model.prefill(ids[:, :P], "rec")
    for t in range(P, cfg.meta_context - 1):
        logits = model.step(state, ids[:, t])
        assert torch.allclose(logits, tf.logits[:, t + 1], atol=1e-4), ("rec", t)


def test_signal_reshaping_terms():
    """Position weights, counterfactual negatives and teacher KL: finite, off when zero, affect gradients."""
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).train()
    T = cfg.meta_context * 2
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    base = model(ids)
    assert base.cf_loss.item() == 0.0 and base.kl_loss.item() == 0.0
    cfg.pos_weight = 2.0
    pw = model(ids)
    assert not torch.allclose(pw.token_loss, base.token_loss)           # reweighted
    cfg.pos_weight = 0.0; cfg.cf_gamma = 0.5
    cf = model(ids)
    assert torch.isfinite(cf.cf_loss) and torch.allclose(cf.token_loss, base.token_loss, atol=1e-5)
    assert torch.allclose(cf.loss, cf.token_loss + cfg.alpha * cf.rec_loss + 0.5 * cf.cf_loss)
    model.eval(); assert model(ids).cf_loss.item() == 0.0; model.train()  # eval: no negatives
    # teacher KL: teacher == student top-k distribution -> KL ~ 0 ; teacher peaked elsewhere -> positive
    cfg.cf_gamma = 0.0; cfg.kl_weight = 1.0
    with torch.no_grad():
        lg = model(ids, return_logits=True).logits
        lp = torch.log_softmax(lg, -1); t_lp, t_ids = lp.topk(8, -1)
    same = model(ids, teacher=(t_ids, t_lp))
    assert same.kl_loss.item() < 1e-3
    other = model(ids, teacher=(t_ids, torch.full_like(t_lp, -100.0).index_fill_(-1, torch.tensor([7]), 0.0)))
    assert other.kl_loss.item() > 0.1
    # window subsampling with teacher and cf together runs
    cfg.cf_gamma = 0.3
    sub = model(ids, window_fraction=0.5, generator=torch.Generator().manual_seed(0), teacher=(t_ids, t_lp))
    assert torch.isfinite(sub.loss)


def test_push_tokens_many_matches_individual():
    """Batched hierarchy update over several B=1 sequences == individual updates (both modes)."""
    cfg, model = make(2)
    C1 = cfg.chunk_sizes[0]
    for mode in ("rec", "hier"):
        prompts = [torch.randint(0, cfg.vocab_size, (1, n)) for n in (5, 5, 5, 9)]   # three share a signature
        ref_states = [model.init_state(p, mode) for p in prompts]
        bat_states = [model.init_state(p, mode) for p in prompts]
        for _ in range(3):                                                           # several chunk closes
            new = [torch.randint(0, cfg.vocab_size, (1, C1)) for _ in prompts]
            for s, n in zip(ref_states, new):
                model.push_tokens(s, n)
            model.push_tokens_many(bat_states, new)
            for a, b in zip(ref_states, bat_states):
                assert a.n_units == b.n_units and a.generated == b.generated
                assert torch.allclose(model.token_prefix(a), model.token_prefix(b), atol=1e-5)
                assert torch.allclose(a.latest_x_top, b.latest_x_top, atol=1e-5)
                for l in a.enc_caches:
                    assert a.enc_caches[l].seq_len == b.enc_caches[l].seq_len
        # after the loop, generating from both gives identical tokens
        for a, b in zip(ref_states, bat_states):
            ga = model.backbone.generate_chunk(model.token_prefix(a), model.open_chunk_tokens(a), 4)
            gb = model.backbone.generate_chunk(model.token_prefix(b), model.open_chunk_tokens(b), 4)
            assert torch.equal(ga, gb)
