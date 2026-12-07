"""Build the chat corpora (CPU): ultrachat (en) + magpie-sft (ja), fixed 2048-token records with
assistant masks, meta-context 64 (divides both 16x4 and 8x4 configs)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from photon.data import build_chat_corpus
from photon.progress import Progress
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
jobs = [("chat_en", "chat_en", 12_000_000, 0), ("chat_ja", "chat_ja", 8_000_000, 0),
        ("valchat_en", "chat_en", 200_000, 150_000), ("valchat_ja", "chat_ja", 150_000, 60_000)]
prog = Progress(len(jobs), label="chat-data")
for name, src, n, skip in jobs:
    print(prog.line(), flush=True); t0 = time.time()
    build_chat_corpus(name, tok, n, seq_len=2048, meta_context=64, skip_docs=skip, source=src)
    import json; from photon.data import CACHE
    print(name, json.loads((CACHE / f"{name}.json").read_text()), f"({time.time()-t0:.0f}s)", flush=True)
    prog.update(prog.done + 1)
print(prog.line())
