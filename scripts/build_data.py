"""Build the tokenised corpora (CPU only). ~40M train tokens (en 60% / ja 40%), held-out eval sets."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from photon.data import build_corpus, load_corpus
tok = AutoTokenizer.from_pretrained("../Inkling-2-Mini-Uncensored-V1")
jobs = [("train_en", "en", 24_000_000, 0), ("train_ja", "ja", 16_000_000, 0),
        ("val_en", "en", 400_000, 300_000), ("val_ja", "ja", 300_000, 200_000),
        ("wikitext", "wikitext", 400_000, 0)]
for name, src, n, skip in jobs:
    t0 = time.time()
    p = build_corpus(name, tok, n, skip_docs=skip, source=src)
    print(f"{name}: {len(load_corpus(name)):,} tokens  ({time.time()-t0:.0f}s)", flush=True)
