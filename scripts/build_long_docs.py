"""Long documents for long-context scoring / RULER filler (CPU, network)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from photon.data import CACHE, build_long_docs
from photon.progress import Progress
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
jobs = [("long_en", 48, 20000), ("long_ja", 48, 20000)]
prog = Progress(len(jobs), label="long-docs")
for name, n, mn in jobs:
    print(prog.line(), flush=True); t0 = time.time()
    build_long_docs(name, tok, n_docs=n, min_tokens=mn)
    m = json.loads((CACHE / f"{name}.json").read_text())
    print(name, m["docs"], "docs, scanned", m["scanned"], f"({time.time()-t0:.0f}s)", flush=True)
    prog.update(prog.done + 1)
print(prog.line())
