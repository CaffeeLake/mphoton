"""Exercise PhotonEngine: concurrent prompts of different lengths, EOS handling, agreement with
the lockstep PhotonModel.generate path, throughput of the continuous scheduler.

  .venv/bin/python scripts/smoke_engine.py models/photon-ink16x4-s1700
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from photon.engine import GenParams, PhotonEngine
from photon.data import load_corpus
from photon.progress import Progress

eng = PhotonEngine.from_adapter(sys.argv[1], max_num_seqs=64, block_size=int(sys.argv[2]) if len(sys.argv) > 2 else None)
tok = eng.tokenizer
print("KV groups:", eng.backbone.kv_groups()[:2], "...; max_model_len", eng.llm_engine.model_config.max_model_len)

# 1. agreement with the lockstep path (greedy)
p = tok.encode("The history of the Roman Empire begins with")
ids = torch.tensor(p, device="cuda")[None]
with torch.autocast("cuda", dtype=torch.bfloat16):
    ref = eng.model.generate(ids, 48, mode="rec", chunked=True)[0].tolist()
seq = eng.generate([p], GenParams(max_tokens=48, ignore_eos=True))[0]
print("lockstep :", repr(tok.decode(ref)))
print("engine   :", repr(tok.decode(seq.generated)))
print("identical:", ref == seq.generated, "| first divergence:", next((i for i, (a, b) in enumerate(zip(ref, seq.generated)) if a != b), None))
eng.pop(seq.req_id)

# 2. chat prompt with EOS (should stop early)
chat = tok.apply_chat_template([{"role": "user", "content": "Say hello in one short sentence."}],
                               add_generation_prompt=True, tokenize=True, return_dict=True, reasoning_effort=0.0)["input_ids"]
seq = eng.generate([list(chat)], GenParams(max_tokens=200))[0]
print(f"chat: {len(seq.generated)} tokens, finish={seq.finish_reason}: {tok.decode(seq.generated)!r}")
eng.pop(seq.req_id)

# 3. concurrency: 32 prompts, lengths 100..3000, 256 new tokens each, continuous scheduling
src = load_corpus("val_en")
prompts = [src[10000 + i * 3000: 10000 + i * 3000 + (100 + i * 90)].astype("int64").tolist() for i in range(32)]
prog = Progress(32 * 256, label="engine")
t0 = time.time(); n = 0; first = {}
for req_id, new, fin in eng.run(prompts, GenParams(max_tokens=256, ignore_eos=True)):
    n += len(new); prog.update(n)
    if req_id not in first and new:
        first[req_id] = time.time() - t0
    if n % 2048 == 0:
        print(prog.line(), flush=True)
dt = time.time() - t0
print(prog.line())
print(f"32 seqs x 256 tokens: {n} tokens in {dt:.1f}s = {n/dt:.0f} tok/s; mean TTFT {sum(first.values())/len(first):.2f}s; "
      f"hierarchy KV/seq {eng.hierarchy_kv_bytes(list(eng.seqs)[-1])/2**20:.2f} MiB")
print("timing:", eng.timing(), "| vLLM KV per token window:", eng.backbone.kv_bytes_for_sequence(eng.window) / 2**20, "MiB")
