"""RULER-style synthetic long-context tasks (Hsieh et al. 2024), regenerated deterministically.

Tasks (``TASKS``): niah_single (7-digit number), niah_single_uuid, niah_multikey (4 needles, one
asked), niah_multivalue (one key, 4 values), niah_multiquery (4 needles, all asked), vt (variable
tracking, chain of 5), cwe (common words extraction, top-10), fwe (frequent words extraction,
top-3). Every sample has a target token length; haystack filler comes from the long-document
corpora (``long_en`` / ``long_ja``) so the distractor text is natural. Scoring is recall: the
fraction of expected strings found in the answer.

``make_samples(task, length, n, tok, lang, seed)`` -> list of dicts
  {"id", "task", "length", "prompt_ids" (chat-formatted, answer-ready), "answers": [...], "tokens"}.
"""

from __future__ import annotations

import random
import uuid
from functools import lru_cache

import numpy as np

from .data import load_long_docs

TASKS = ["niah_single", "niah_single_uuid", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe"]
MAX_NEW = {"niah_single": 24, "niah_single_uuid": 40, "niah_multikey": 24, "niah_multivalue": 48,
           "niah_multiquery": 48, "vt": 48, "cwe": 64, "fwe": 32}

KEY_WORDS = ["ocean", "lantern", "meadow", "compass", "violin", "harbor", "glacier", "orchard", "canyon", "ember",
             "quartz", "saddle", "thistle", "willow", "beacon", "falcon", "marble", "nectar", "pebble", "raven"]
COMMON = ["apple", "river", "window", "garden", "pencil", "mountain", "bottle", "candle", "forest", "mirror",
          "pillow", "basket", "ladder", "island", "jacket", "wallet", "tunnel", "feather", "blanket", "anchor",
          "button", "carpet", "helmet", "kettle", "magnet", "needle", "ribbon", "rocket", "shovel", "ticket",
          "turtle", "velvet", "whistle", "zipper", "bridge", "castle", "desert", "engine", "guitar", "hammer",
          "jungle", "kitten", "lemon", "monkey", "napkin", "oyster", "parrot", "quiver", "rabbit", "spider"]

TEXT = {
    "en": {
        "needle": "One of the special magic numbers for {key} is: {val}.",
        "needle_uuid": "The special magic uuid for {key} is: {val}.",
        "q_single": "What is the special magic number for {key} mentioned in the provided text?",
        "q_single_uuid": "What is the special magic uuid for {key} mentioned in the provided text?",
        "q_multi": "What are all the special magic numbers for {key} mentioned in the provided text?",
        "q_multiquery": "What are the special magic numbers for {keys} mentioned in the provided text?",
        "intro": "Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about the numbers afterwards.\n\n",
        "answer_hint": " Answer with just the value(s).",
        "vt_intro": "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n",
        "vt_q": "Question: Find all variables that are assigned the value {val} in the text above. Answer with the variable names only.",
        "cwe_intro": "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n",
        "cwe_q": "Question: What are the 10 most common words in the above list? Answer with the words only.",
        "fwe_intro": "Read the following coded text and track the frequency of each coded word. Find the three most frequently appeared coded words.\n",
        "fwe_q": "Question: Do not provide any explanation. Please ignore the dots '....'. What are the three most frequently appeared words in the above coded text? Answer with the words only.",
    },
    "ja": {
        "needle": "{key}の特別な魔法の番号の一つは {val} です。",
        "needle_uuid": "{key}の特別な魔法のUUIDは {val} です。",
        "q_single": "上の文章で述べられている{key}の特別な魔法の番号は何ですか？",
        "q_single_uuid": "上の文章で述べられている{key}の特別な魔法のUUIDは何ですか？",
        "q_multi": "上の文章で述べられている{key}の特別な魔法の番号をすべて答えてください。",
        "q_multiquery": "上の文章で述べられている{keys}の特別な魔法の番号をそれぞれ答えてください。",
        "intro": "以下の文章の中に特別な魔法の番号が隠されています。後で質問するので覚えておいてください。\n\n",
        "answer_hint": " 値のみを答えてください。",
        "vt_intro": "以下の文章に隠された変数代入の連鎖を追跡してください。\n\n",
        "vt_q": "質問：上の文章で値 {val} が代入されている変数をすべて挙げてください。変数名のみを答えてください。",
        "cwe_intro": "以下は番号付きの単語リストです。頻繁に現れる単語を覚えてください。\n",
        "cwe_q": "質問：上のリストで最も多く現れる単語10個は何ですか？単語のみを答えてください。",
        "fwe_intro": "以下の符号化された文章を読み、各単語の出現頻度を追跡してください。\n",
        "fwe_q": "質問：説明は不要です。点 '....' は無視してください。上の文章で最も頻繫に現れる単語3つは何ですか？単語のみを答えてください。",
    },
}
KEY_WORDS_JA = ["海", "灯台", "草原", "羅針盤", "ヴァイオリン", "港", "氷河", "果樹園", "峡谷", "残り火",
                "石英", "鞍", "アザミ", "柳", "標識", "鷹", "大理石", "蜜", "小石", "鴉"]


FILLER_OVERRIDE: dict[str, list] = {}       # lang -> list of arrays; set for training-data generation


@lru_cache(maxsize=4)
def _filler(lang: str) -> list[np.ndarray]:
    if lang in FILLER_OVERRIDE:
        return FILLER_OVERRIDE[lang]
    return load_long_docs("long_en" if lang == "en" else "long_ja")


def chat_prompt(tok, user_text: str, reasoning_effort=0.0) -> list[int]:
    """Chat-formatted ids ending in an empty thinking block so the answer starts immediately."""
    ids = list(tok.apply_chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True,
                                       tokenize=True, return_dict=True, reasoning_effort=reasoning_effort)["input_ids"])
    tail = "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
    return ids + tok.encode(tail, add_special_tokens=False)


def _haystack(tok, rng: random.Random, lang: str, n_tokens: int, inserts: list[str]) -> str:
    """Natural filler of ~n_tokens tokens with ``inserts`` placed at random depths (sentence-ish boundaries)."""
    docs = _filler(lang)
    doc = docs[rng.randrange(len(docs))]
    start = rng.randrange(0, max(1, len(doc) - n_tokens))
    text = tok.decode(doc[start:start + n_tokens].astype("int64"))
    sep = ". " if lang == "en" else "。"
    parts = text.split(sep)
    if len(parts) < len(inserts) + 2:
        parts = [text[i:i + 200] for i in range(0, len(text), 200)]
    while len(parts) < len(inserts) + 2:            # very short filler (small budgets): split finer
        parts = [p[i:i + 50] for p in parts for i in range(0, max(1, len(p)), 50)]
        if len(parts) >= len(inserts) + 2 or all(len(p) <= 50 for p in parts):
            break
    parts += [""] * max(0, len(inserts) + 2 - len(parts))
    positions = sorted(rng.sample(range(1, len(parts)), len(inserts)))
    for pos, ins in zip(reversed(positions), reversed(inserts)):
        parts.insert(pos, ins)
    return sep.join(parts)


def _words(rng, lang, k):
    pool = KEY_WORDS if lang == "en" else KEY_WORDS_JA
    return rng.sample(pool, k)


def _num(rng):
    return str(rng.randrange(1_000_000, 10_000_000))


def _fit(tok, rng, lang, length, build):
    """Call build(filler_tokens) until the prompt is within [0.9, 1.0] * length tokens."""
    T = TEXT[lang]
    budget = length - 200
    for _ in range(6):
        text, answers = build(max(256, budget))
        ids = chat_prompt(tok, text)
        if len(ids) <= length and len(ids) >= 0.9 * length:
            return ids, answers, text
        budget += int((length - 48 - len(ids)) * 0.9)
    return ids[:length], answers, text


def make_samples(task: str, length: int, n: int, tok, lang: str = "en", seed: int = 0) -> list[dict]:
    T = TEXT[lang]
    out = []
    for i in range(n):
        rng = random.Random(f"{task}|{length}|{lang}|{seed}|{i}")
        if task.startswith("niah"):
            uuid_mode = task == "niah_single_uuid"
            n_needles = 1 if task in ("niah_single", "niah_single_uuid") else 4
            keys = _words(rng, lang, n_needles if task != "niah_multivalue" else 1)
            if task == "niah_multivalue":
                keys = keys * 4
            vals = [str(uuid.UUID(int=rng.getrandbits(128))) if uuid_mode else _num(rng) for _ in keys]
            tmpl = T["needle_uuid"] if uuid_mode else T["needle"]
            needles = [tmpl.format(key=k, val=v) for k, v in zip(keys, vals)]
            if task == "niah_multivalue":
                q, answers = T["q_multi"].format(key=keys[0]), vals
            elif task == "niah_multiquery":
                q, answers = T["q_multiquery"].format(keys=", ".join(keys)), vals
            else:
                j = rng.randrange(n_needles)
                q = (T["q_single_uuid"] if uuid_mode else T["q_single"]).format(key=keys[j])
                answers = [vals[j]]

            def build(budget):
                hay = _haystack(tok, rng, lang, budget, needles)
                return T["intro"] + hay + "\n\n" + q + T["answer_hint"], answers
        elif task == "vt":
            n_chain, hops = 1, 5
            val = _num(rng)
            names = [f"X{rng.randrange(10000, 99999)}" for _ in range(hops)]
            stmts = [f"VAR {names[0]} = {val}"] + [f"VAR {names[k]} = VAR {names[k-1]}" for k in range(1, hops)]
            answers = names

            def build(budget):
                hay = _haystack(tok, rng, lang, budget, [s + " " for s in stmts])
                return T["vt_intro"] + hay + "\n\n" + T["vt_q"].format(val=val), answers
        elif task == "cwe":
            common = rng.sample(COMMON, 10)
            rest = [w for w in COMMON if w not in common]

            def build(budget):
                # each numbered item is ~4 tokens; 10 common words x f_c, 40 uncommon x f_u (ratio 10:1)
                items = max(40, budget // 4)
                f_u = max(1, items // (10 * 10 + 40))
                f_c = f_u * 10
                words = common * f_c + rng.sample(rest, 40) * f_u
                rng.shuffle(words)
                body = "\n".join(f"{k+1}. {w}" for k, w in enumerate(words))
                return T["cwe_intro"] + body + "\n\n" + T["cwe_q"], common

        elif task == "fwe":
            alphabet = "abcdefghijklmnopqrstuvwxyz"
            vocab = list({"".join(rng.choice(alphabet) for _ in range(rng.randrange(3, 6))) for _ in range(300)})
            rng.shuffle(vocab)
            vocab = vocab[:120]

            def build(budget):
                n_words = max(60, budget // 3)
                ranks = np.random.default_rng(rng.getrandbits(32)).zipf(1.5, size=n_words * 3)
                ranks = ranks[(ranks >= 1) & (ranks <= len(vocab))][:n_words]
                seq = [vocab[r - 1] for r in ranks]
                counts = {}
                for w in seq:
                    counts[w] = counts.get(w, 0) + 1
                top = sorted(counts, key=lambda w: -counts[w])[:3]
                return T["fwe_intro"] + " ....".join(seq) + "\n\n" + T["fwe_q"], top
        else:
            raise ValueError(task)
        ids, answers, text = _fit(tok, rng, lang, length, build)
        out.append({"id": f"{task}/{lang}/{length}/{seed}/{i}", "task": task, "lang": lang, "length": length,
                    "prompt_ids": ids, "answers": answers, "tokens": len(ids), "user_text": text})
    return out


def score(answer_text: str, answers: list[str]) -> float:
    """Recall: fraction of expected strings present (case-insensitive)."""
    low = answer_text.lower()
    return sum(a.lower() in low for a in answers) / len(answers)
