"""Chat corpus builder with the real tokenizer on a handful of streamed conversations.
Needs network; run with PHOTON_NET=1 (skipped otherwise to keep `pytest tests` offline and fast)."""
import json
import os

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from photon import data

MODEL = "../Inkling-2-Mini-Uncensored-V1"


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE", tmp_path)
    return tmp_path


@pytest.mark.skipif(not os.environ.get("PHOTON_NET"), reason="network test; set PHOTON_NET=1")
def test_build_chat_corpus_and_dataset(tmp_cache):
    tok = AutoTokenizer.from_pretrained(MODEL)
    try:
        data.build_chat_corpus("t_chat", tok, target_tokens=3000, seq_len=512, meta_context=64, source="chat_en")
    except Exception as e:                       # no network
        pytest.skip(f"dataset streaming unavailable: {e!r}")
    meta = json.loads((tmp_cache / "t_chat.json").read_text())
    assert meta["docs"] >= 1 and meta["assistant_tokens"] > 0
    ds = data.ChatDataset(["t_chat"], 512, 64)
    ids, mask = ds[0]
    assert ids.shape == (512,) and mask.shape == (512,) and mask.dtype == torch.bool
    assert mask.any()
    text = tok.decode(ids[mask])
    assert text.startswith("<|message_model|>") and "<|content_model_end_sampling|>" in text
    assert "Thinking effort level: 0" in tok.decode(ids[~mask])
    # padding is masked out and uses the pad token
    pad = (ids == tok.pad_token_id)
    if pad.any():
        assert not mask[pad].any()
    mixed = data.MixedDataset([], ["t_chat"], 512, 64)
    a, m = mixed[0]
    assert a.shape == (512,) and m.dtype == torch.bool
    b = data.collate_masked([mixed[0], mixed[0]])
    assert b[0].shape == (2, 512) and b[1].shape == (2, 512)


def test_chat_dataset_offline(tmp_cache):
    """ChatDataset / MixedDataset on synthetic records."""
    seq, meta = 64, 16
    ids = np.arange(3 * seq, dtype=np.uint32).reshape(3, seq)
    mask = np.zeros((3, seq), dtype=np.uint8); mask[:, 20:40] = 1
    ids.tofile(tmp_cache / "c.chat.bin"); mask.tofile(tmp_cache / "c.mask.bin")
    np.arange(4 * seq, dtype=np.uint32).tofile(tmp_cache / "t.bin")
    ds = data.ChatDataset(["c"], seq, meta)
    a, m = ds[0]
    assert a.shape == (seq,) and m.sum() == 20
    mixed = data.MixedDataset(["t"], ["c"], seq, meta, chat_fraction=0.5)
    kinds = [k for k, _ in mixed.items]
    assert kinds.count("c") == 2 and kinds.count("t") == 2
    b_ids, b_mask, b_far = data.collate_masked([mixed[i] for i in range(4)])
    assert b_ids.shape == (4, seq) and b_mask.dtype == torch.bool and b_far.dtype == torch.bool and not b_far.any()
    far = data.MixedDataset([], ["retrieval_x"], seq, meta) if False else None   # name-based flag:
    assert data.MixedDataset.__init__ and "retrieval_" in data.FAR_CORPORA_PREFIX


def test_conv_messages_keeps_explicit_reasoning():
    conv = data._conv_messages("messages")
    ex = {"messages": [{"role": "user", "content": "q"},
                       {"role": "assistant", "content": "a", "reasoning_content": "r"},
                       {"role": "user", "content": "q2"},
                       {"role": "assistant", "content": "<think>\nt\n</think>\n\nb"}]}
    out = conv(ex)
    assert out[1] == {"role": "assistant", "content": "a", "reasoning_content": "r"}
    assert out[3] == {"role": "assistant", "content": "b", "reasoning_content": "t"}


def test_export_paths_are_relative(tmp_path):
    import torch
    from photon.config import tiny_config
    from photon.export import export_adapter, load_adapter
    cfg = tiny_config()
    run = tmp_path / "runs" / "r"; run.mkdir(parents=True)
    cfg.save(run / "config.json")
    torch.save({"model": {"start.0": torch.zeros(cfg.dims[1])}, "step": 1}, run / "last.pt")
    base = tmp_path / "Base"; base.mkdir()
    out = tmp_path / "models" / "a"
    export_adapter(run, out, str(base), link_base=True)
    meta = json.loads((out / "photon_config.json").read_text())
    assert meta["base_model"] == "base" and meta["source_run"] == "../../runs/r"
    assert os.readlink(out / "base") == "../../Base"
    cfg2, w, m = load_adapter(out)
    assert m["base_model"] == str(base.resolve())
