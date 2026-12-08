"""Synthetic context-requiring chat data for training (CPU): RULER-style tasks whose answer is only
available far back in the prompt, as user->assistant turns. Filler comes from the *training* text
corpora (not the PG-19 / ja-Wikipedia eval docs), seeds disjoint from the eval seed (0).
Lengths 512..1900 so a record fits 2048 with the answer. Written as a local JSONL and then
packed by build_chat_corpus (assistant mask on the answer)."""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from transformers import AutoTokenizer
from photon import ruler
from photon.data import CACHE, build_chat_corpus, load_corpus
from photon.progress import Progress

tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
for lang, corp in (("en", "train_en"), ("ja", "train_ja")):
    arr = load_corpus(corp)
    n = len(arr) // 32768
    ruler.FILLER_OVERRIDE[lang] = [arr[i * 32768:(i + 1) * 32768] for i in range(min(n, 400))]
ruler._filler.cache_clear()

TASKS = ["niah_single", "niah_single_uuid", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe"]
JA_TASKS = ["niah_single", "niah_single_uuid", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"]
SEP = {"en": ", ", "ja": "、"}
jobs = [("en", 6000), ("ja", 3000)]
for lang, total in jobs:
    out = CACHE / f"retrieval_{lang}.jsonl"
    if out.exists():
        print("exists", out); continue
    tasks = TASKS if lang == "en" else JA_TASKS
    prog = Progress(total, label=f"retrieval-{lang}")
    rng = random.Random(f"retr-{lang}")
    with open(out, "w") as f:
        done = 0
        while done < total:
            task = tasks[done % len(tasks)]
            length = rng.choice([512, 768, 1024, 1536, 1900])
            seed = 100000 + done
            s = ruler.make_samples(task, length, 1, tok, lang, seed=seed)[0]
            answer = SEP[lang].join(s["answers"])
            f.write(json.dumps({"messages": [{"role": "user", "content": s["user_text"]},
                                             {"role": "assistant", "content": answer}],
                                "reasoning_effort": 0.0}, ensure_ascii=False) + "\n")
            done += 1
            if done % 500 == 0:
                prog.update(done); print(prog.line(), flush=True)
    print("wrote", out)
for lang in ("en", "ja"):
    name = f"retrieval_{lang}"
    build_chat_corpus(name, tok, 10**9, seq_len=2048, meta_context=64, source=str(CACHE / f"{name}.jsonl"))
    print(name, json.loads((CACHE / f"{name}.json").read_text()))
# the self-distilled conversations collected so far
build_chat_corpus("distill_en", tok, 10**9, seq_len=2048, meta_context=64, source=str(CACHE / "distill_en.jsonl"))
print("distill_en", json.loads((CACHE / "distill_en.json").read_text()))
