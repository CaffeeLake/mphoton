"""Reasoning-SFT chat corpora (CPU, network): public <think> traces re-labelled as Inkling thinking
blocks. 2048-token records with assistant masks; conversations longer than that drop trailing turns,
single turns longer than that are hard-truncated (counted in the .json)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from photon.data import CACHE, build_chat_corpus
from photon.progress import Progress
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
# the two reasoning sources are small (~2.1k / ~1.9k conversations): train takes the first ~1.9k / ~1.75k
# docs by token budget, the held-out sets start after that
jobs = [("think_en", "think_en", 2_500_000, 0), ("think_en_sys", "think_en_sys", 4_000_000, 0),
        ("think_multi", "think_multi", 3_000_000, 0), ("think_ja", "think_ja", 2_750_000, 0),
        ("valthink_en", "think_en", 120_000, 1950), ("valthink_ja", "think_ja", 120_000, 1760)]
prog = Progress(len(jobs), label="think-data")
for name, src, n, skip in jobs:
    print(prog.line(), flush=True); t0 = time.time()
    try:
        build_chat_corpus(name, tok, n, seq_len=2048, meta_context=64, skip_docs=skip, source=src)
        print(name, json.loads((CACHE / f"{name}.json").read_text()), f"({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        print(name, "FAILED", repr(e)[:300], flush=True)
    prog.update(prog.done + 1)
print(prog.line())
