"""Teacher cache store + MixedTeacherDataset on synthetic files (no GPU)."""
import numpy as np
import torch

from photon import data


def test_teacher_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE", tmp_path)
    seq, meta, k = 64, 16, 4
    ids = np.arange(2 * seq, dtype=np.uint32).reshape(2, seq); ids.tofile(tmp_path / "c.chat.bin")
    mask = np.ones((2, seq), dtype=np.uint8); mask.tofile(tmp_path / "c.mask.bin")
    tids = np.random.default_rng(0).integers(0, 100, (2, seq, k)).astype(np.uint32); tids.tofile(tmp_path / "c.tids.bin")
    tlp = np.full((2, seq, k), -1.0, dtype=np.float16); tlp.tofile(tmp_path / "c.tlp.bin")
    np.arange(seq, dtype=np.uint32).reshape(1, seq).tofile(tmp_path / "d.chat.bin"); mask[:1].copy().tofile(tmp_path / "d.mask.bin")
    ds = data.MixedTeacherDataset([], ["c", "d"], seq, meta, k=k)
    assert ds.has_any and set(ds.teachers) == {0}
    got = [ds[i] for i in range(len(ds))]
    b = data.collate_teacher(got)
    assert b[2].shape == (3,) and b[3].shape == (3, seq, k) and b[4].shape == (3, seq, k)
    with_t = [g for g in got if g[4].max() > -1e3]
    without = [g for g in got if g[4].max() <= -1e3]
    assert len(with_t) == 2 and len(without) == 1
    assert (with_t[0][4] == -1.0).all()
