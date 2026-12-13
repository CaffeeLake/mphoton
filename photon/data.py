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

import re as _re

_THINK = _re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*", _re.S)


def _split_think(content: str) -> dict:
    """'<think>...</think>answer' -> {"content": answer, "reasoning_content": ...}."""
    m = _THINK.match(content)
    if not m:
        return {"content": content}
    return {"content": content[m.end():], "reasoning_content": m.group(1)}


def _conv_messages(column):
    def conv(ex):
        out = []
        for m in ex[column]:
            role = m.get("role") or {"human": "user", "gpt": "assistant", "system": "system"}.get(m.get("from"))
            content = m.get("content", m.get("value"))
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                continue
            msg = {"role": role, **(_split_think(content) if role == "assistant" else {"content": content})}
            if role == "assistant" and isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                msg["reasoning_content"] = m["reasoning_content"]      # explicit field (distilled JSONL) wins
            out.append(msg)
        return out
    return conv


def _conv_tengentoppa(ex):
    return [{"role": "user", "content": ex["instruction"]},
            {"role": "assistant", "content": ex["final_output"], "reasoning_content": ex["reasoning"]}]


# chat corpora: (repo, load kwargs, converter example -> messages); assistant messages may carry
# reasoning_content, which the chat template renders as a <|content_thinking|> block
CHAT_SOURCES = {
    "chat_en": ("HuggingFaceH4/ultrachat_200k", dict(split="train_sft"), _conv_messages("messages")),
    "chat_ja": ("llm-jp/magpie-sft-v1.0", dict(split="train"), _conv_messages("conversations")),
    # with reasoning traces (Qwen3-32B <think> traces re-labelled as Inkling thinking blocks)
    "think_en": ("HuggingFaceTB/smoltalk2", dict(name="SFT", split="smoltalk_everyday_convs_reasoning_Qwen3_32B_think"),
                 _conv_messages("messages")),
    "think_en_sys": ("HuggingFaceTB/smoltalk2", dict(name="SFT", split="smoltalk_systemchats_Qwen3_32B_think"),
                     _conv_messages("messages")),
    "think_multi": ("HuggingFaceTB/smoltalk2", dict(name="SFT", split="smoltalk_multilingual8_Qwen3_32B_think"),
                    _conv_messages("messages")),
    "think_ot3": ("open-thoughts/OpenThoughts3-1.2M", dict(split="train"), _conv_messages("conversations")),
    "think_ja": ("DeL-TaiseiOzaki/Tengentoppa-sft-reasoning-ja", dict(split="train"), _conv_tengentoppa),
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


# ----------------------------------------------------------------------------- chat corpora
def build_chat_corpus(name: str, tokenizer, target_tokens: int, seq_len: int, meta_context: int,
                      skip_docs: int = 0, source: str | None = None, reasoning_effort=0.0,
                      max_turns: int = 8) -> Path:
    """Render conversations through the chat template, keep the assistant-token mask, and write
    fixed-length records ``<name>.chat.bin`` (uint32 ids) + ``<name>.mask.bin`` (uint8).

    Each conversation becomes one record of ``seq_len`` tokens: truncated (at a whole turn where
    possible, else hard) or right-padded with the pad token; padding has mask 0. The chat
    template emits ``Thinking effort level: <reasoning_effort>`` as a system line; assistant
    turns of these datasets carry no reasoning, so they render as
    ``<|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>``.
    """
    from datasets import load_dataset

    assert seq_len % meta_context == 0
    CACHE.mkdir(parents=True, exist_ok=True)
    out_ids, out_mask = CACHE / f"{name}.chat.bin", CACHE / f"{name}.mask.bin"
    if out_ids.exists():
        return out_ids
    src = source or name
    if src.endswith(".jsonl"):
        # local file: one {"messages": [...]} per line (e.g. written by scripts/distill_chat.py)
        repo, kw, conv = src, {}, _conv_messages("messages")
        ds = iter(json.loads(line) for line in open(src) if line.strip())
    else:
        repo, kw, conv = CHAT_SOURCES[src]
        ds = iter(load_dataset(repo, streaming=True, **kw))
    for _ in range(skip_docs):
        try:
            next(ds)
        except StopIteration:
            raise ValueError(f"{src}: skip_docs={skip_docs} exceeds the dataset size")
    pad = tokenizer.pad_token_id
    ids_buf, mask_buf = [], []
    total_tokens = total_mask = n_docs = n_trunc = n_think = 0
    for ex in ds:
        msgs = conv(ex)
        if not msgs or msgs[0]["role"] == "assistant":
            continue
        msgs = msgs[:max_turns]
        if msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        if len(msgs) < 2:
            continue
        effort = ex.get("reasoning_effort", reasoning_effort)
        r = tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                          reasoning_effort=effort)
        ids, mask = list(r["input_ids"]), list(r["assistant_masks"])
        if len(ids) > seq_len:
            # drop trailing turns until it fits; if even the first exchange does not, hard-truncate
            while len(msgs) > 2 and len(ids) > seq_len:
                msgs = msgs[:-2]
                r = tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                                  return_assistant_tokens_mask=True, reasoning_effort=effort)
                ids, mask = list(r["input_ids"]), list(r["assistant_masks"])
            if len(ids) > seq_len:
                ids, mask = ids[:seq_len], mask[:seq_len]
                n_trunc += 1
        if sum(mask) == 0:
            continue
        n_pad = seq_len - len(ids)
        ids_buf.append(np.asarray(ids + [pad] * n_pad, dtype=np.uint32))
        mask_buf.append(np.asarray(mask + [0] * n_pad, dtype=np.uint8))
        total_tokens += len(ids); total_mask += sum(mask); n_docs += 1
        n_think += any("reasoning_content" in m for m in msgs)
        if total_tokens >= target_tokens:
            break
    np.stack(ids_buf).tofile(out_ids)
    np.stack(mask_buf).tofile(out_mask)
    (CACHE / f"{name}.json").write_text(json.dumps({
        "source": repo, "kw": kw, "docs": n_docs, "seq_len": seq_len, "tokens": int(total_tokens),
        "assistant_tokens": int(total_mask), "hard_truncated": n_trunc, "skip_docs": skip_docs, "with_reasoning": n_think,
        "reasoning_effort": reasoning_effort, "kind": "chat"}))
    return out_ids


class ChatDataset(Dataset):
    """Fixed-length chat records with an assistant loss mask: items are (ids, mask) of shape (seq_len,)."""

    def __init__(self, names: list[str], seq_len: int, meta_context: int, seed: int = 0):
        assert seq_len % meta_context == 0
        self.seq_len = seq_len
        self.ids = [np.memmap(CACHE / f"{n}.chat.bin", dtype=np.uint32, mode="r").reshape(-1, seq_len) for n in names]
        self.masks = [np.memmap(CACHE / f"{n}.mask.bin", dtype=np.uint8, mode="r").reshape(-1, seq_len) for n in names]
        self.index = [(i, j) for i, a in enumerate(self.ids) for j in range(a.shape[0])]
        np.random.default_rng(seed).shuffle(self.index)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        return (torch.from_numpy(self.ids[i][j].astype(np.int64)),
                torch.from_numpy(self.masks[i][j].astype(np.bool_)))


FAR_CORPORA_PREFIX = ("retrieval_",)      # records whose answers depend on far context


class MixedDataset(Dataset):
    """Plain text (mask = all ones) and chat records side by side; items are (ids, mask).
    ``needs_far(idx)`` tells whether the record comes from a far-context corpus."""

    def __init__(self, text_names: list[str], chat_names: list[str], seq_len: int, meta_context: int,
                 chat_fraction: float = 0.5, seed: int = 0):
        self.text = PackedDataset(text_names, seq_len, meta_context, seed=seed) if text_names else None
        self.chat = ChatDataset(chat_names, seq_len, meta_context, seed=seed) if chat_names else None
        self.chat_far = [n.startswith(FAR_CORPORA_PREFIX) for n in chat_names]
        n_text = len(self.text) if self.text else 0
        n_chat = len(self.chat) if self.chat else 0
        if self.text and self.chat:
            # interleave so that a fraction `chat_fraction` of items are chat (cycling the shorter one)
            n = max(n_text, n_chat)
            n_c = int(round(n * chat_fraction)); n_t = n - n_c
            self.items = [("t", i % n_text) for i in range(n_t)] + [("c", i % n_chat) for i in range(n_c)]
        else:
            self.items = [("t", i) for i in range(n_text)] + [("c", i) for i in range(n_chat)]
        np.random.default_rng(seed).shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def needs_far(self, k) -> bool:
        kind, i = self.items[k]
        return kind == "c" and self.chat_far[self.chat.index[i][0]]

    def __getitem__(self, k):
        kind, i = self.items[k]
        if kind == "t":
            ids = self.text[i]
            return ids, torch.ones_like(ids, dtype=torch.bool), torch.tensor(False)
        ids, mask = self.chat[i]
        return ids, mask, torch.tensor(self.needs_far(k))


def collate_masked(batch):
    ids, masks, far = zip(*batch)
    return torch.stack(ids, 0), torch.stack(masks, 0), torch.stack(far, 0)


# ----------------------------------------------------------------------------- long documents
LONG_SOURCES = {
    "long_en": ("emozilla/pg19-test", dict(split="test"), "text"),            # Project Gutenberg books
    "long_ja": ("wikimedia/wikipedia", dict(name="20231101.ja", split="train"), "text"),
}


def build_long_docs(name: str, tokenizer, n_docs: int, min_tokens: int, source: str | None = None,
                    skip_docs: int = 0, max_tokens: int = 65536) -> Path:
    """Whole documents of at least ``min_tokens`` tokens, kept separate (for long-context scoring and
    as RULER haystack filler). Writes ``<name>.long.bin`` (uint32, concatenated) + ``<name>.json``
    with offsets."""
    from datasets import load_dataset

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{name}.long.bin"
    if out.exists():
        return out
    repo, kw, column = LONG_SOURCES[source or name]
    ds = iter(load_dataset(repo, streaming=True, **kw))
    for _ in range(skip_docs):
        next(ds)
    docs, offsets, total, scanned = [], [0], 0, 0
    for ex in ds:
        scanned += 1
        text = ex[column]
        if len(text) < min_tokens:                       # cheap pre-filter: >= 1 char per token
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_tokens]
        if len(ids) < min_tokens:
            continue
        arr = np.asarray(ids, dtype=np.uint32)
        docs.append(arr); total += len(arr); offsets.append(total)
        if len(docs) >= n_docs:
            break
    np.concatenate(docs).tofile(out)
    (CACHE / f"{name}.json").write_text(json.dumps({"source": repo, "kw": kw, "docs": len(docs), "offsets": offsets,
                                                   "min_tokens": min_tokens, "scanned": scanned, "kind": "long"}))
    return out


def load_long_docs(name: str) -> list[np.ndarray]:
    meta = json.loads((CACHE / f"{name}.json").read_text())
    flat = np.memmap(CACHE / f"{name}.long.bin", dtype=np.uint32, mode="r")
    off = meta["offsets"]
    return [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]


# ----------------------------------------------------------------------------- teacher cache (KL)
TEACHER_K = 8


def teacher_paths(name: str) -> tuple[Path, Path]:
    return CACHE / f"{name}.tids.bin", CACHE / f"{name}.tlp.bin"


def has_teacher(name: str) -> bool:
    a, b = teacher_paths(name)
    return a.exists() and b.exists()


class TeacherStore:
    """Top-k next-token distribution of the full-context vanilla model for every record of a chat corpus:
    ids (N, seq_len, k) uint32 and log-probs (N, seq_len, k) float16, row-aligned with ``<name>.chat.bin``.
    Position t holds the distribution *for* token t (given tokens < t); position 0 is uniform-ish filler."""

    def __init__(self, name: str, seq_len: int, k: int = TEACHER_K):
        a, b = teacher_paths(name)
        self.ids = np.memmap(a, dtype=np.uint32, mode="r").reshape(-1, seq_len, k)
        self.lp = np.memmap(b, dtype=np.float16, mode="r").reshape(-1, seq_len, k)

    def __getitem__(self, j):
        return torch.from_numpy(self.ids[j].astype(np.int64)), torch.from_numpy(self.lp[j].astype(np.float32))


class MixedTeacherDataset(Dataset):
    """MixedDataset items plus the teacher's (ids, logprobs) for chat records that have a cache
    (zeros / -inf for records without one, so the KL term contributes nothing there)."""

    def __init__(self, text_names, chat_names, seq_len, meta_context, chat_fraction=0.5, seed=0, k=TEACHER_K):
        self.base = MixedDataset(text_names, chat_names, seq_len, meta_context, chat_fraction, seed)
        self.k, self.seq_len = k, seq_len
        self.teachers = {}
        if self.base.chat is not None:
            for i, n in enumerate(chat_names):
                if has_teacher(n):
                    self.teachers[i] = TeacherStore(n, seq_len, k)
        self.has_any = bool(self.teachers)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        ids, mask, far = self.base[idx]
        kind, i = self.base.items[idx]
        t_ids = torch.zeros(self.seq_len, self.k, dtype=torch.long)
        t_lp = torch.full((self.seq_len, self.k), -1e4)                     # exp -> 0: no contribution
        if kind == "c":
            src, j = self.base.chat.index[i]
            if src in self.teachers:
                t_ids, t_lp = self.teachers[src][j]
        return ids, mask, far, t_ids, t_lp


def collate_teacher(batch):
    ids, masks, far, tids, tlps = zip(*batch)
    return torch.stack(ids), torch.stack(masks), torch.stack(far), torch.stack(tids), torch.stack(tlps)
