"""Long-context multiple choice (QuALITY, LongBench-v2) scored by the log-prob of the answer letter.

No decoding: the prompt (passage + question + lettered options, chat-formatted, answer-ready) is
scored once per candidate letter. Questions are selected deterministically and cached under
``data/cache/mc_<source>_<max_tokens>_<n>_<seed>.json`` so every model sees the same set.
"""

from __future__ import annotations

import ast
import json

from .data import CACHE
from .ruler import chat_prompt

LETTERS = "ABCD"
SOURCES = {
    "quality": ("emozilla/quality", dict(split="validation")),
    "longbench2": ("THUDM/LongBench-v2", dict(split="train")),
}
PROMPT = {
    "en": ("Read the passage and answer the question.\n\n{ctx}\n\nQuestion: {q}\n{opts}\n\n"
           "Answer with the letter of the correct option only."),
}


def _rows(source):
    from datasets import load_dataset
    repo, kw = SOURCES[source]
    for ex in load_dataset(repo, streaming=True, **kw):
        if source == "quality":
            opts = ast.literal_eval(ex["options"]) if isinstance(ex["options"], str) else ex["options"]
            yield {"ctx": ex["article"], "q": ex["question"], "opts": list(opts), "answer": int(ex["answer"]),
                   "hard": str(ex.get("hard")) == "True"}
        else:
            yield {"ctx": ex["context"], "q": ex["question"], "opts": [ex[f"choice_{c}"] for c in LETTERS],
                   "answer": LETTERS.index(ex["answer"]), "domain": ex.get("domain"), "difficulty": ex.get("difficulty")}


def select_questions(source: str, tok, max_tokens: int, n: int, seed: int = 0, lang: str = "en") -> list[dict]:
    path = CACHE / f"mc_{source}_{max_tokens}_{n}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    out, scanned = [], 0
    for row in _rows(source):
        scanned += 1
        if scanned < seed * 50:            # a different seed = a different stretch of the stream
            continue
        if len(row["ctx"]) > max_tokens * 6:  # cheap pre-filter
            continue
        if len(row["opts"]) != 4:
            continue
        opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, row["opts"]))
        text = PROMPT[lang].format(ctx=row["ctx"], q=row["q"], opts=opts)
        ids = chat_prompt(tok, text)
        if len(ids) > max_tokens:
            continue
        out.append({"id": f"{source}/{seed}/{len(out)}", "source": source, "prompt_ids": ids, "tokens": len(ids),
                    "answer": row["answer"], "meta": {k: v for k, v in row.items() if k not in ("ctx", "q", "opts")}})
        if len(out) >= n:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def letter_tokens(tok) -> list[int]:
    ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids
