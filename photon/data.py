"""Tokenised, packed text for training / evaluation.

``build_corpus`` streams documents from the Hugging Face hub (English
fineweb-edu + Japanese fineweb-2 by default), tokenises them with the Inkling
tokenizer, joins them with the EOS token and writes a flat ``uint32`` memmap
under ``data/cache``. ``PackedDataset`` cuts it into sequences whose length is a
multiple of the meta-context so every batch satisfies the chunk invariant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"

SOURCES = {
    "en": ("HuggingFaceFW/fineweb-edu", dict(name="sample-10BT", split="train")),
    "ja": ("HuggingFaceFW/fineweb-2", dict(name="jpn_Jpan", split="train")),
    "wikitext": ("Salesforce/wikitext", dict(name="wikitext-103-raw-v1", split="test")),
}


def build_corpus(name: str, tokenizer, target_tokens: int, skip_docs: int = 0, source: str | None = None,
                 batch_docs: int = 256, min_chars: int = 200) -> Path:
    """Stream ``source`` (key of SOURCES), tokenise, pack, write ``<name>.bin`` + ``.json``."""
    from datasets import load_dataset

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{name}.bin"
    if out.exists():
        return out
    repo, kw = SOURCES[source or name]
    ds = load_dataset(repo, streaming=True, **kw)
    eos = tokenizer.eos_token_id
    buf: list[np.ndarray] = []
    total, docs = 0, 0
    batch: list[str] = []
    it = iter(ds)
    for _ in range(skip_docs):
        next(it)

    def flush():
        nonlocal total
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            arr = np.asarray(ids + [eos], dtype=np.uint32)
            buf.append(arr)
            total += len(arr)
        batch.clear()

    for ex in it:
        text = ex["text"]
        if len(text) < min_chars:
            continue
        batch.append(text)
        docs += 1
        if len(batch) >= batch_docs:
            flush()
            if total >= target_tokens:
                break
    if batch:
        flush()
    data = np.concatenate(buf)[:target_tokens]
    data.tofile(out)
    (CACHE / f"{name}.json").write_text(json.dumps({"source": repo, "kw": kw, "docs": docs, "tokens": int(len(data)),
                                                   "skip_docs": skip_docs}))
    return out


def load_corpus(name: str) -> np.ndarray:
    return np.memmap(CACHE / f"{name}.bin", dtype=np.uint32, mode="r")


class PackedDataset(Dataset):
    """Non-overlapping windows of ``seq_len`` tokens from one or more corpora."""

    def __init__(self, names: list[str], seq_len: int, meta_context: int, weights: list[float] | None = None,
                 seed: int = 0):
        assert seq_len % meta_context == 0, (seq_len, meta_context)
        self.seq_len = seq_len
        self.arrays = [load_corpus(n) for n in names]
        self.counts = [len(a) // seq_len for a in self.arrays]
        self.index: list[tuple[int, int]] = []
        for i, c in enumerate(self.counts):
            self.index += [(i, j) for j in range(c)]
        rng = np.random.default_rng(seed)
        rng.shuffle(self.index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        a = self.arrays[i][j * self.seq_len:(j + 1) * self.seq_len]
        return torch.from_numpy(a.astype(np.int64))


def collate(batch):
    return torch.stack(batch, 0)
