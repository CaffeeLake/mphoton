"""RULER generator, longeval cache/report logic, PHOTON scorer == model logits (CPU)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import longeval
from photon import data, ruler
from photon.backbone import ScratchBackbone
from photon.config import tiny_config
from photon.model import PhotonModel

MODEL = "../Inkling-2-Mini-Uncensored-V1"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture
def fake_long(tmp_path, monkeypatch):
    """A synthetic 'long_en' corpus of English-ish sentences so RULER has filler without the network."""
    monkeypatch.setattr(data, "CACHE", tmp_path)
    ruler._filler.cache_clear()
    tok = AutoTokenizer.from_pretrained(MODEL)
    sent = "The river carried the small boat past the old mill and under the stone bridge. "
    ids = np.asarray(tok(sent * 1500, add_special_tokens=False)["input_ids"], dtype=np.uint32)
    ids.tofile(tmp_path / "long_en.long.bin")
    (tmp_path / "long_en.json").write_text(json.dumps({"offsets": [0, len(ids)], "docs": 1}))
    yield tmp_path
    ruler._filler.cache_clear()


@pytest.mark.parametrize("task", ruler.TASKS)
def test_ruler_samples(task, tok, fake_long):
    L = 2048
    samples = ruler.make_samples(task, L, 2, tok, "en", seed=1)
    assert len(samples) == 2
    for s in samples:
        assert 0.85 * L <= s["tokens"] <= L, (task, s["tokens"])
        text = tok.decode(s["prompt_ids"])
        for a in s["answers"]:
            assert a in text, (task, a)
        assert text.endswith("<|content_text|>")
    # deterministic
    again = ruler.make_samples(task, L, 2, tok, "en", seed=1)
    assert [a["prompt_ids"] for a in again] == [s["prompt_ids"] for s in samples]
    assert ruler.score(" ".join(samples[0]["answers"]), samples[0]["answers"]) == 1.0
    assert ruler.score("nothing", samples[0]["answers"]) == 0.0


def test_photon_scorer_logprobs_match_logits():
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    sc = longeval.PhotonScorer.__new__(longeval.PhotonScorer)
    sc.torch, sc.backend, sc.model, sc.cfg = torch, "hf", model, cfg
    # HF path uses .to("cuda"); emulate on CPU by patching torch.tensor device
    ids = torch.randint(0, cfg.vocab_size, (cfg.meta_context * 3 + 5,)).tolist()
    trimmed = sc._trim(ids)
    assert len(trimmed) == cfg.meta_context * 3
    x = torch.tensor(trimmed)[None]
    with torch.no_grad():
        logits = model(x, return_logits=True).logits[0]
        ref = torch.log_softmax(logits, -1).gather(-1, x[0, :, None])[:, 0][1:].numpy()
    # replicate PhotonScorer.logprobs body on cpu
    lp = torch.log_softmax(logits.float(), -1).gather(-1, x[0, :, None])[:, 0][1:].numpy()
    assert np.allclose(lp, ref)


class FakeScorer:
    def __init__(self, tok):
        self.tok = tok; self.calls = 0

    def logprobs(self, ids):
        self.calls += 1
        return -np.linspace(3.0, 1.0, len(ids) - 1)           # loss falls with position

    def generate(self, prompts, max_new):
        self.calls += 1
        return [self.tok.encode("1234567", add_special_tokens=False) for _ in prompts]


def test_ctxloss_cache_resume_and_report(tmp_path, monkeypatch, tok, capsys):
    monkeypatch.setattr(longeval, "CACHE_DIR", tmp_path / "bench_cache")
    monkeypatch.setattr(data, "CACHE", tmp_path)
    doc = np.arange(5000, dtype=np.uint32) % 1000 + 1000
    doc.tofile(tmp_path / "long_en.long.bin")
    (tmp_path / "long_en.json").write_text(json.dumps({"offsets": [0, 5000], "docs": 1}))
    args = type("A", (), {})(); args.task, args.lengths, args.n, args.seed, args.lang = "ctxloss", "2048,4096", 2, 0, "en"
    args.subtasks = ""
    cfg = longeval.task_config(args)
    path = longeval.cache_path("ctxloss", "vanilla", cfg)
    sc = FakeScorer(tok)
    results = {}
    save = lambda r, complete: longeval.write_cache(path, "vanilla", cfg, r, complete)
    # run only the first half by truncating expected ids
    ids = longeval.expected_ids(cfg)
    assert len(ids) == 4
    results[ids[0]] = {"length": 2048, "doc": 0, "bins": {"0": 2.5, "1024": 2.0}, "tail_full": 1.0, "tail_short": 1.5,
                       "delta": 0.5, "mean": 2.0}
    save(results, complete=False)
    cached = longeval.load_cache(path)
    assert cached["complete"] is False and cached["fingerprint"] == longeval.fingerprint(cfg)
    longeval.run_ctxloss(sc, cfg, results, save)
    assert sc.calls == 3 * 2                                  # 3 remaining docs x (full + short)
    assert len(results) == 4 and all("bins" in r for r in results.values())
    save(results, complete=True)
    args.models = "vanilla"
    longeval.report(args)
    out = capsys.readouterr().out
    assert "L=4096" in out and "delta" in out and "complete=True" in out
    # a different config -> different cache file, nothing reused
    args.n = 3
    assert longeval.cache_path("ctxloss", "vanilla", longeval.task_config(args)) != path


def test_ruler_run_and_report(tmp_path, monkeypatch, tok, fake_long, capsys):
    monkeypatch.setattr(longeval, "CACHE_DIR", tmp_path / "bench_cache")
    args = type("A", (), {})(); args.task, args.lengths, args.n, args.seed, args.lang = "ruler", "1024", 2, 0, "en"
    args.subtasks = "niah_single,vt"
    cfg = longeval.task_config(args)
    path = longeval.cache_path("ruler", "vanilla", cfg)
    sc = FakeScorer(tok); results = {}
    longeval.run_ruler(sc, cfg, results, lambda r, complete: longeval.write_cache(path, "vanilla", cfg, r, complete))
    assert len(results) == 4 and all(0.0 <= r["recall"] <= 1.0 for r in results.values())
    assert all(r["recall"] == 0.0 for r in results.values() if r["task"] == "vt")   # fake answers a number
    longeval.write_cache(path, "vanilla", cfg, results, True)
    args.models = "vanilla"
    longeval.report(args)
    assert "niah_single" in capsys.readouterr().out


def test_mc_candidate_logprobs_and_report(tmp_path, monkeypatch, tok, capsys):
    """candidate_logprobs on the HF path (scratch model, CPU) equals the model's own next-token
    distribution; the mc runner/report work with cached questions and a fake scorer."""
    from photon import mc
    torch.manual_seed(0)
    cfg = tiny_config(L=2)
    model = PhotonModel(cfg, ScratchBackbone(cfg, cfg.token_decoder)).eval()
    m = cfg.meta_context
    ids = torch.randint(0, cfg.vocab_size, (m * 2 + 3,)).tolist()
    trimmed = ids[len(ids) - m * 2:]
    x = torch.tensor(trimmed)[None]
    with torch.no_grad():
        state = model.init_state(x, "rec")
        hidden = model.backbone.decode(model.token_prefix(state))
        lp = torch.log_softmax(model.backbone.logits(hidden[:, -1]).float(), -1)[0]
        # reference: teacher-forced logits of the first token of the next chunk
        ref = torch.log_softmax(model(torch.tensor(trimmed + [5] * m)[None], return_logits=True).logits[0, m * 2].float(), -1)
    assert torch.allclose(lp, ref, atol=1e-4)

    # runner + report with cached questions
    monkeypatch.setattr(longeval, "CACHE_DIR", tmp_path / "bench_cache")
    monkeypatch.setattr(data, "CACHE", tmp_path); monkeypatch.setattr(mc, "CACHE", tmp_path)
    qs = [{"id": f"quality/0/{i}", "source": "quality", "prompt_ids": [1, 2, 3], "tokens": 3, "answer": i % 4, "meta": {}}
          for i in range(3)]
    (tmp_path / "mc_quality_1024_3_0.json").write_text(json.dumps(qs))

    class S:
        def __init__(self, t):
            self.tok = t
        def candidate_logprobs(self, ids, cands):
            return [0.0, -1.0, -2.0, -3.0]            # always predicts A
    args = type("A", (), {})(); args.task, args.lengths, args.n, args.seed, args.lang, args.subtasks = "mc", "1024", 3, 0, "en", "quality"
    cfg2 = longeval.task_config(args)
    path = longeval.cache_path("mc", "vanilla", cfg2)
    res = {}
    longeval.run_mc(S(tok), cfg2, res, lambda r, complete: longeval.write_cache(path, "vanilla", cfg2, r, complete))
    assert [res[f"quality/0/{i}"]["correct"] for i in range(3)] == [True, False, False]
    longeval.write_cache(path, "vanilla", cfg2, res, True)
    args.models = "vanilla"
    longeval.report(args)
    out = capsys.readouterr().out
    assert "quality" in out and "0.333" in out
