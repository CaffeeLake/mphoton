# Handover: results, numbers, traps (mPHOTON)

Rule: a later measurement voids an earlier one; keep only live numbers here.
Narrative of *why* goes to `README.md`, plan/status to `PLANS.md`.

## 0. State (2026-12-15) and how to read this file

**Verdict in one paragraph.** The paper's mechanics are reproduced and deployable on the frozen
NVFP4 Inkling-2-Mini through vLLM (hierarchical prefill, chunk-parallel decoding, HierGen ==
RecGen, context-independent KV, 2.4x throughput / 7x less KV at 2k prompts; adapters incl. LoRA
and KV-memory slots served with the base packed). Converting the *frozen* decoder did not yield
a model that uses context beyond the previous chunk: across 18 training runs (section 0.1) the
context-ablation delta is 0.00-0.03 nats (vanilla +0.12; best +0.026 +- 0.004 with 2 K/V memory
slots per layer, `mphoton-kv2`) and RULER recall is 0 (vanilla 0.87-0.89).
The hierarchy demonstrably carries the content (memory heads reconstruct chunks 512 tokens back at
cosine 0.84-0.94); the decoder reads an uncompressed previous chunk through a prefix (loss 2.41
vs 3.55) but no learned compressed representation, at the embedding level or at the K/V level,
with or without an attention LoRA, under 7 different training signals and 2x data.

Read in this order: 0.1 (all runs, one table), 0.2 (decision tree of what was tried and why it
was dropped), 3y (closing assessment), 3e (a bug that voided early numbers), 2 (incident), 5 (traps).
Sections 3a-3x are the chronological record; a later one supersedes an earlier one where they
overlap. Adapters in `models/` (see 0.3), eval caches in `bench_cache/`, run logs in `runs/`.

### 0.1 All training runs (Inkling-2-Mini frozen decoder, C=(16,4) unless stated)

Columns: chat-val token loss (lower better; stage1 is the uncompressed-prefix ceiling), effective
range = loss on the last 64 val_en tokens with K tokens of context (flat = no far context), delta =
loss saved on the last 512 tokens of a 4k document by the first 3k tokens (vanilla +0.124),
mem = cosine distance of the memory heads reconstructing chunks 2 / 32 back (lower = more far
content in the latent). RULER recall is 0.00 for every run (vanilla 0.87-0.89) and is omitted.

| run | what | step | valchat_en | valthink_en | range K=128 / 2048 | delta 4k | mem cos 2 / 32 | § |
|---|---|---|---|---|---|---|---|---|
| ink16x4 | plain text, R=4 (PPL 35.5 en) | 2600 | - | - | 3.550 / 3.538 (r16_chat) | -0.003 | - | 3f/3h |
| ink8x4 | plain text, C=(8,4), R=8 (PPL 42.8) | 2600 | - | - | - | -0.002 | - | 3f |
| ink16x4_r16_chat | chat data, R=16 | 3000 | 2.736 | 2.278 | 3.550 / 3.538 | -0.003 | - | 3i |
| ink16x4_r16_mem | + memory loss (B) | 3000 | 2.765 | 2.344 | 3.568 / 3.564 | -0.002 | 0.31 / 0.42 | 3j |
| ink16x4_r16_lora | + LoRA r=32 on attention (D) | 3000 | 2.727 | 2.257 | 3.573 / 3.575 | -0.002 | 0.27 / 0.40 | 3k |
| ink16x4_r16_llmenc | F^(2) = the frozen LLM | 3000 | **2.697** | **2.244** | 3.607 / 3.585 | +0.002 | 0.37 / 0.44 | 3n |
| stage1_lora | raw prev-chunk prefix, LoRA only (ceiling) | 1000 | 1.705 | 1.448 | 2.409 / 2.407 | 0.000 | - | 3m |
| stage2_lora | hierarchy, LoRA init from stage 1 | 3000 | 2.753 | 2.304 | 3.575 / 3.565 | 0.000 | 0.31 / 0.42 | 3o |
| anneal_lora | prefix anneal raw -> converter | 3000 | 3.005 | 2.561 | 3.766 / 3.737 | -0.001 | **0.15 / 0.16** | 3o |
| i_l1_pre6 | F^(1) = LLM layers 0-5 | 800 | 3.031 | 2.734 | 3.717 / 3.682 | -0.001 | 0.18 / 0.19 | 3p |
| i_l1_full | F^(1) = whole LLM | 800 | 3.091 | 2.767 | 3.602 / 3.535 | 0.000 | **0.05 / 0.06** | 3p |
| signal_lora | pos-weight + counterfactual + KL | 3000 | 3.387 | 2.825 | 3.50 / 3.50 | +0.006 | 0.40 / 0.45 | 3r |
| long_lora_mem | D config, 2x data | 5000 | 2.707 | 2.226 | 3.511 / 3.469 | -0.015 | 0.26 / 0.41 | 3t |
| kvmem_kv1 | KV slots S=1 | 800 | 2.898 | 2.530 | 3.671 / 3.627 | 0.000 | 0.45 / 0.49 | 3u |
| kvmem_kv4 | KV slots S=4 | 3000 | 2.719 | 2.247 | 3.592 / 3.543 | **+0.023** | 0.23 / 0.36 | 3v |
| kvmem_abc | S=4 + anchor + ranking | 3000 | 2.751 | 2.308 | 3.650 / 3.613 | +0.019 | 0.19 / 0.29 | 3w |
| kvmem_kv8 | S=8 + anchor | 3000 | 2.715 | 2.251 | 3.584 / 3.566 | 0.000 | 0.23 / 0.34 | 3x |
| kvmem_kv2 | S=2 + anchor | 3000 | 2.729 | 2.255 | 3.553 / 3.522 | **+0.026** | 0.21 / 0.35 | 3z |

### 0.2 Decision tree

```
far context not used (3h: delta 0, RULER 0, needle 0/3)
├─ chunk too coarse?            C=(8,4)            -> worse PPL, delta 0            (3f)   x
├─ prefix too narrow / data?    R=16, chat+retrieval -> delta 0                    (3i)   x
├─ latent lacks content?        memory loss        -> content present (cos 0.3-0.4), delta 0 (3j) -> decoder side
│   └─ latent in wrong space?   F2 = LLM           -> best chat loss, delta 0           (3n)   x
│       └─ F1 = LLM layers      -> cos 0.94, delta 0                                     (3p)   x
├─ decoder cannot read prefix?  attention LoRA     -> reads raw prefix (2.41), not compressed (3k/3m)
│   ├─ transfer by curriculum   stage 2 / anneal   -> LoRA readout does not transfer       (3o)   x
│   └─ training signal          pos/cf/KL          -> latent-*dependent*, not *reading*    (3r)   x
├─ not enough data?             2x steps           -> local gain, delta -0.015            (3t)   x
└─ wrong injection point?       KV-level slots     -> delta +0.02 (first non-zero), RULER 0 (3u-3w)
    ├─ more slots               S=8                -> delta 0                              (3x)   x
    └─ fewer slots              S=2                -> delta +0.026 (best; 15-16/16 docs), RULER 0 (3z)
```

### 0.3 Adapters (`models/`; each has `photon_config.json`, `adapter.safetensors`, `base` symlink, optional `lora/`)

Servable through `photon.server` / `PhotonEngine` (vLLM, NVFP4 base): `mphoton-ink16x4-s2600`,
`mphoton-ink8x4-s2600`, `mphoton-ink16x4-r16-chat`, `mphoton-ink16x4-r16-lora` (LoRA),
`mphoton-ink16x4-r16-llmenc` (hidden-state hook), `mphoton-stage2-lora`, `mphoton-anneal-lora`,
`mphoton-signal-lora`, `mphoton-long-lora-mem-s5000`, `mphoton-kv1/kv4/kv8/kvabc` (KV memory,
`photon/vllm_kvmem.py`). HF-only: none exported (enc6 was stopped at 200 steps).
`mphoton-kv2` (KV memory, S=2). Best for chat quality: `mphoton-ink16x4-r16-llmenc`; best
far-context delta: `mphoton-kv2` (+0.026 / +0.030, 31/32 documents).

## 1. Environment facts (measured)

- `torch.cuda.mem_get_info` reported 10.3 GiB free while 70 x 1 GiB tensors
  could be allocated and filled. Page cache counts as "used" on this unified
  memory GB10; `/proc/meminfo MemAvailable` is the honest number
  (`../transformers/model_loading.py:2217-2233` does the same correction).
- Neighbour: `dynamo.sglang` serving Gemma-4-26B NVFP4 with `--sleep-on-idle`,
  resident 32.4 GiB (`nvidia-smi` compute-apps). Do not kill it.
- `vllm 0.35.0rc1.dev351` is installed in `.venv` and registers
  `Inkling2LoopForConditionalGeneration` (`vllm/models/inkling2/nvidia/{model,loop}.py`),
  runs NVFP4 packed (~20 GiB weights instead of ~52 GiB bf16 in transformers).
- vLLM's Inkling2 refuses `enable_prompt_embeds=True` at
  `vllm/models/inkling2/nvidia/model.py:555-558` ("cannot be told apart from
  already-normalized ones"). The forward (`:739-750`) uses `inputs_embeds`
  verbatim when given, and the runner's prompt-embeds overlay
  (`v1/worker/gpu/model_states/default.py:151-191`, `prompt_embeds.py`)
  embeds token ids through `embed_input_ids` (= embedding + `embed_norm`) and
  then overwrites the embed positions. So: feed **post-`embed_norm`** vectors
  as `prompt_embeds`, and patch out the `raise` in-process
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, as `../transformers/capture_with_vllm.py:39`).
- vLLM on GB10 (sm_121): use `attention_backend="TRITON_ATTN"`, build no
  vision tower (`limit_mm_per_prompt={"image":0,"video":0}, skip_mm_profiling=True`);
  reasons in `../transformers/model_loading.py:1475-1516`.

## 2. Incident 2026-12-06 20:03-20:09: OOM killer

Loading Inkling-2-Mini through `transformers` (bf16, dequantised experts) peaks
at **67 GiB** (`caching_allocator_warmup` pre-allocates the 49 GiB bf16 model
size, then the tensors are loaded on top). Three such runs in a row got the
kernel OOM killer to kill, besides my processes, the user's `sglang::scheduler`
(auto-restarted), a `VLLM::EngineCore` + `python3 capability.py` of the user's
(**not** restarted) and the desktop session (pipewire/dbus). `journalctl -k`
has the list. Rule now: **never let the resident footprint of this project
exceed ~40 GiB**, check `MemAvailable` before loading, and prefer the packed
loader below.

Fix: `photon/inkling_jit.py` keeps the experts packed (NVFP4 codes + fp8 block
scales, MXFP8 for layers 20-23; 14.6 GiB total), dequantises per layer per
forward with a Triton kernel (20 ms for a 1.36 GB gate_up, ~1.3 s per model
forward incl. the 3 loop passes) and disables the allocator warm-up. Numbers:
load 36 s, resident 17.6 GiB, load peak 18.3 GiB, training peak with 128
windows x 20 tokens 30.5 GiB. Dequantised weights match transformers' own
`Inkling2LoopDequantizeExperts` bit-exactly (NVFP4) / to 4.7e-5 (MXFP8).

Throughput of the frozen LLM on PHOTON windows (128 windows x 20 tokens, HF
eager + grouped_mm): forward 360 tok/s, forward+backward (w.r.t. the input
embeddings, activation checkpointing) **114 tok/s**. The HF implementation is
memory-bandwidth-bound on fp32 elementwise ops (GB10: ~273 GB/s); batch size
does not help. Streaming (KV cache) vs parallel logits differ by up to 1.06
(bf16 MoE routing noise; batch-of-2 vs batch-of-1 differs by 1.24 as well);
argmax agrees.

## 3. Training run `runs/ink16x4` (2026-12-06 23:00 - 12-07 04:05)

Frozen Inkling-2-Mini as G^(1); L=2, C=(16,4), R=(4,4), D_1=D_2=1024,
F^(1),F^(2),G^(2) 4 layers each (209.8M trainable), alpha=0.3, seq 2048,
batch 4, window_fraction 0.25 (the LLM sees 1/4 of the token windows per
step), AdamW 3e-4, 1200 steps = 9.8M tokens through the hierarchy. 14.3 s/step,
CUDA peak 39.1 GiB.

Held-out PPL (2 batches x 4 x 2048 tokens each):

| step | val_en | val_ja | wikitext | rec loss (cos dist, level 2) |
|---|---|---|---|---|
| 100 | 56.6 | 32.0 | 115.7 | 0.031 |
| 600 | 46.1 | 27.4 | 93.3 | 0.023 |
| 1200 | **40.0** | **24.2** | **80.4** | 0.0061 |

Still falling at the end; no plateau. Token loss at step 1 was 4.57 (the frozen
LLM alone with random prefixes already "works" inside a 16-token window), so
the numbers above measure how much of the long-range context the hierarchy
hands back to the LLM.

Quality vs vanilla (`eval.py`, same 4 batches x 2 x 2048 tokens, token 0 excluded):

| set | vanilla PPL (full 2048 ctx) | mPHOTON PPL (step 1200) |
|---|---|---|
| val_en | 9.18 | 39.9 |
| val_ja | 8.05 | 24.1 |
| wikitext | 8.07 | 80.3 |

Greedy samples (`runs/ink16x4/eval.log`): fluent, locally coherent, topic
drifts within ~30 tokens ("Roman Empire" -> "Ottoman Empire"; the fibonacci
docstring -> `def __init__`). RecGen and HierGen produce identical 64-token
continuations (rec loss 0.006). Needle (codeword at prompt start, question at
end, chat format): vanilla 3/3 (564 / 2100 / 8244 tokens), mPHOTON 0/3 in both
modes - the answer ignores the prompt entirely. At 9.8M training tokens the
hierarchy carries a topic prior, not content. Not a RecGen-vs-HierGen effect.

Continuation `train2.log` (`--resume --steps 4000`, constant lr 3e-4 from step
1200): train token loss flat at 3.16-3.37 per 100-step mean (per-step sd
0.12-0.23, so single values of 3.6 are noise, not a trend), eval PPL flat at
40.0 / 41.0 / 40.3 (steps 1200 / 1400 / 1600); gnorm creeping 0.42 -> 0.57
(max 0.96). The drop from PPL 47 -> 40 at steps 500-1200 coincided with the
cosine decay to 3e-5; at 3e-4 the run sits in the noise floor of its tiny
2048-token LLM batch. Decision 07:35: killed at step 1740, resumed from the
step-1700 checkpoint (kept as `step1700.pt`) with `--steps 2600` so the 30%
cosine decay starts at step 1820 instead of 2800 (`train3.log`, ~3.5 h instead
of ~9 h); the GPU time goes to the compression-ratio comparison instead.

### 3a. Batch / optimizer assessment (asked 2026-12-07)

Measured on `log.jsonl`: token-loss step-to-step sd 0.13-0.20 at lr 3e-4,
gnorm 0.35-0.50 (clip 1.0 never engages after warm-up), no spikes; loss keeps
falling after the LR went back from 3e-5 to 3e-4 on resume. So the step is
stable; the limiter is **tokens through the frozen LLM**: 128 windows x 20 tok
per step at ~180 tok/s = ~14 s of the 14.3 s step, the hierarchy itself is
negligible.

- Batch 4 x 2048 (8192 tokens through the hierarchy, 2048 through the LLM via
  `window_fraction 0.25`) is far below the critical batch size of a 210M model,
  i.e. in the regime where loss per *token* is independent of batch size, so a
  larger batch would not buy sample efficiency, only fewer updates. Gradient
  accumulation (`--grad-accum`, added, default 1) therefore does not help here;
  it is for memory-bound setups only.
- A free improvement: `--batch 8 --window-fraction 0.125` doubles the data the
  encoder/chunker/G^(2) and the rec loss see per step at the same LLM cost and
  memory (the LLM window count is what sets the 39 GiB peak). The token loss -
  the only gradient that reaches U^(1) - stays at 2048 tokens/step either way.
  Not applied to the running job (would mix configs mid-run); use for the next run.
- AdamW (0.9, 0.95), wd 0.1, lr 3e-4, warm-up 50, WSD (constant + cosine over
  the last 30%): standard for a from-scratch 200M transformer at this token
  count (the paper: Adam 3e-4, warm-up 3000, batch 256 x 2048 - a 130x larger
  batch, which is why our warm-up is short). WSD was chosen so `--resume
  --steps N` extends the run without re-warming. At ~30M tokens total every
  token is seen once, so wd and schedule shape are second-order; Muon-style
  optimizers could give ~1.3x per-token efficiency on the matrices but are not
  worth the risk until the architecture question (compression ratio) is settled.

### 3b. Final state of `runs/ink16x4` (step 2600, 2026-12-07 11:27)

Shortened continuation (`train3.log`, cosine 3e-4 -> 3e-5 over steps 1820-2600):

| step | val_en | val_ja | wikitext | rec |
|---|---|---|---|---|
| 1600 (constant lr) | 40.3 | 24.6 | 82.6 | 0.012 |
| 2000 | 38.9 | 23.6 | 77.3 | 0.013 |
| 2600 (end of decay) | **35.5** | **22.2** | **72.0** | 0.0076 |

`eval.py` on the same 4 batches: vanilla 9.18 / 8.05 / 8.07, mPHOTON 35.4 / 22.1 / 71.8.
Needle still 0/3 in both modes (answers ignore the prompt). The LR decay is worth
~12% PPL; the plateau at constant LR was real. Exported as
`models/mphoton-ink16x4-s2600` (adapter, 210M params, base symlinked).

### 3c. Engine / server on the s2600 adapter (vLLM NVFP4, `--max-total-tokens 32768`)

- `scripts/smoke_engine.py`: engine output == lockstep `PhotonModel.generate` output token
  for token (after fixing `ignore_eos`: vLLM must *suppress* EOS inside a chunk via
  `min_tokens`, not sample-and-ignore it, otherwise EOS tokens enter the hierarchy).
  32 seqs x 256 new tokens, prompts 100-2900: 269 tok/s, TTFT 0.55 s, hierarchy KV
  0.83 MiB/seq.
- `photon.server` over HTTP (`/tmp/opencode/load2.py`, streaming completions):

  | load | tok/s aggregate | TTFT mean |
  |---|---|---|
  | PF: 8 seqs, prompt 2048, new 128 | 171 | 0.51 s |
  | DE: 8 seqs, prompt 128, new 2048 | 130 | 0.17 s |
  | 64 seqs, prompt 128, new 256 | **813** | 0.68 s |
  | 32 seqs, prompt ~20-640, new 256 | 288 | 0.62 s |

  DE at 8 seqs equals vanilla vLLM (132 tok/s): one vLLM step for this model (48 layer
  executions, launch-bound) is ~60 ms regardless of batch, so throughput scales with the
  number of live sequences, not with prompt length. The gain of mPHOTON is that the
  per-sequence cost does not grow with context (KV: 36 MiB window + ~1 KiB per 64 tokens
  of context), so many long-context sequences fit; vLLM KV pool for 289 windows = 5.8k
  tokens = 11 GiB page-padded (2 MiB pages x 12 groups; 16-token pages would cut it 4x).
- Chat/Responses endpoints verified live (reasoning split, Responses SSE event set,
  tools path). The s2600 model never emits `<|message_model|>`/`<|content_thinking|>`
  headers on its own (it was trained on raw web text through the frozen LLM, and the
  hierarchy prefix replaces the chat context), so reasoning_content is empty and tool
  calls do not happen; that is a model-quality limit, not a protocol one.
- Trap hit twice: `pkill -f <pattern>` where the pattern is in the calling shell's own
  command line kills the shell. Kill by pid (`ps aux | grep "[p]hoton.server"`).

### 3d. `runs/ink8x4` (C=(8,4), R=(8,4), batch 8, wf 1/16) - interim, constant-LR phase

| step | ink8x4 val_en / val_ja / wikitext | ink16x4 same step (constant lr) |
|---|---|---|
| 1200 | 51.5 / 34.0 / 132.6 | 40.0 / 24.2 / 80.4 (end of its 1st decay) |
| 1400 | 49.8 / 35.5 / 122.6 | 41.0 / 24.9 / 80.8 |

Halving the compression made PPL **worse**, not better. Likely reason: with a frozen LLM the
quality inside a window comes from the literal tokens; the first token of every chunk is
predicted from the converter prefix alone, and C_1=8 makes that 1/8 of all tokens instead of
1/16. The hierarchy also has to produce twice as many latents from the same training budget.
Final numbers after the decay (~00:35) decide; if it stays behind, the next lever is the
*quality of the prefix* (mid-layer X^(0), chat/distilled data), not the chunk size.

### 3e. Bug found 12-08 07:40: vLLM mixed prompts never carried the chunk tokens

Every mixed request (converter rows as `prompt_embeds` + known chunk tokens as ids) used the key
`is_token_ids`; vLLM's schema is **`prompt_is_token_ids`**. The wrong key was silently dropped,
so the zero rows I padded `prompt_embeds` with overwrote the token embeddings: the LLM saw the
prefix followed by zero vectors. Consequences, now voided:
- `bench.py` PF rows (prompt 2048 -> the last open chunk's known tokens were blanked; the DE rows
  and the vanilla rows are unaffected, as are RecGen/HierGen throughput comparisons);
- the first longeval run of the adapters (ctxloss loss ~11 = uniform, RULER 0.00 everywhere),
  caches moved to `bench_cache/_invalid/`;
- `PhotonEngine` on prompts whose length is not a multiple of C_1 (the first chunk after the
  prompt): the smoke test "engine == lockstep" compared two paths with the same bug.
Not affected: anything through the HF backbone (training, `eval.py` PPL/needle), and generation
of chunks that start empty. Fixed in commit "Fix vLLM mixed-prompt mask key"; regression test
checks the schema key and greps the call sites. After the fix the vLLM scorer gives loss 3.62
on a val_en slice where the HF path gives PPL 35.4 (loss 3.57) - consistent.

### 3f. ink8x4 final (step 2600)

PPL 42.8 / 26.5 / 101.1 (val_en / val_ja / wikitext) vs ink16x4 35.5 / 22.2 / 72.0 on the same
batches; needle 0/3. Halving the chunk (and doubling the prefix) is worse at equal LLM budget;
see 3d for the reading. ink16x4 stays the base config.

### 3g. Self-distillation run 12-08 00:53-06:17 (killed)

6.4 s per kept conversation instead of the estimated ~1.5: the engine's KV pool was 2.8 GiB
(my `gpu_memory_utilization` cap of 26 GiB total minus 20 GiB weights), so 64 x 2k-token
sequences could not be in flight. 2,985 en conversations (2,984 with a thinking block, median
2.0k chars) are in `data/cache/distill_en.jsonl` and usable. `distill_chat.py` now sizes the KV
pool explicitly (`--kv-gib`, default batch x (prompt+answer) MiB, capped 24 GiB).

## 3h. Long-context evaluation (`longeval.py`, 12-08 08:27, after the 3e fix)

ctxloss, 16 docs each, mean token loss (lower better) and **delta** = loss of the last 512
tokens given only the previous 512 minus given the whole document:

| | vanilla | ink16x4@2600 | ink8x4@2600 |
|---|---|---|---|
| en L=4096: tail_full / delta | 2.16 / **+0.124** | 3.89 / -0.003 | 4.14 / -0.002 |
| en L=8192: tail_full / delta | 2.16 / **+0.109** | 3.87 / -0.000 | 4.10 / +0.001 |
| ja L=4096: tail_full / delta | 1.66 / +0.043 | 2.98 / +0.003 | 3.20 / -0.002 |
| ja L=8192: tail_full / delta | 1.54 / **+0.104** | 2.97 / +0.001 | 3.22 / -0.006 |

RULER recall, n=20 per cell, 4k / 8k: vanilla en ALL 0.89 / 0.87 (NIAH 1.00, vt 0.42/0.33,
cwe 0.96/1.00, fwe 0.97/0.88), ja ALL 0.83 / 0.83; **both adapters 0.00 on every task** at
both lengths and languages (outputs are fluent off-topic text: "The Gospel of John ...").

Reading: the delta is the decisive number. The adapters' loss on the last 512 tokens is
*identical* whether they see 512 or 8192 tokens of context - the hierarchy currently transmits
nothing from beyond the local window to the token decoder; the PPL gap to vanilla (3.9 vs 2.2)
is the price of losing even the previous 1k tokens. Position bins are flat for all three
models (PG-19 prose has no within-book position effect at this scale). This is the needle 0/3
result made quantitative, and it holds at 4k and 8k equally, so 16k runs would add nothing
until the delta moves; the user's 4k/8k-first decision stands.

Implication for the next run: the problem is not chunk size (8x4 is worse) but what reaches
U^(1). Candidates in order: (1) recursive/consistency pressure is present (rec loss 0.008) yet
the token loss gradient through the frozen LLM into a 4-vector prefix is weak - try a larger
R_1 (16 prefix rows = one full extra chunk of "soft tokens"), (2) mid-layer X^(0)
(`--encoder-layers 6`), (3) chat/distilled data so the targets *require* the context (NIAH-like
retrieval appears in SFT data; web text rarely needs >1k tokens back).

## 3i. Run `ink16x4_r16_chat` (R_1=16, chat-only data; 12-08 13:05-21:10, 3000 steps)

Chat-val token loss fell steadily (valchat_en 3.14 -> 2.74, valthink_en 2.78 -> 2.28,
valthink_ja 2.71 -> 2.08 from step 200 to 3000), text PPL 65 / 44 (not comparable: no text
in training). **Long-context result unchanged**: ctxloss delta -0.003 / -0.001 (en 4k/8k),
0.000 / -0.007 (ja); RULER 0.00 on every task; needle 0/3. Neither 4x prefix bandwidth nor
data that *requires* retrieval (6k en + 3k ja synthetic NIAH/vt/cwe/fwe records, 75% of the
mix was chat) made the hierarchy hand anything from beyond the local window to the LLM.

Diagnosis (`scripts/diag_prefix.py`, HF backbone, exact, 8 x 2048 tokens): token loss with the
level-1 prefix conditioned on (a) the true latent, (b) the start latent, (c) latents shuffled
within the same document, (d) latents of another document:

| corpus | true | start (no ctx) | shuffled in doc | other doc | ctx value | position value |
|---|---|---|---|---|---|---|
| valchat_en | 2.73 | 3.70 | 3.28 | 3.57 | 0.97 | 0.54 |
| retrieval_en (answers only) | 3.31 | 5.82 | 4.54 | 4.15 | 2.51 | 1.24 |
| val_en | 3.92 | 4.59 | 4.29 | 4.35 | 0.67 | 0.38 |

So the prefix *is* used (0.7-2.5 nats), and roughly half of its value is position-specific
(shuffled > other-doc on chat: the right chunk's latent matters, not just the document). Per
position inside the chunk the gain is concentrated on the first 2-3 tokens (12.1 -> 5.3 at
position 0 on chat). But the **effective range** test (loss on the last 48 tokens of 2048-token
texts when the hierarchy sees only the last K tokens) is flat: K=128..2048 gives 3.50 / 3.51 /
3.51 / 3.51 / 3.50 (r16-chat, val_en) and 3.00 / 3.00 / 2.99 / 2.99 / 2.99 (ink16x4). The
latent conditioning chunk s carries information from chunk s-1 (the previous 16-64 tokens) and
nothing older. F^(1)/F^(2) are causal transformers over 128 / 32 positions with full attention,
so the capacity exists; the gradient that would teach them to look back arrives only through
the 16-row prefix of a frozen 2304-d LLM and apparently prefers the local shortcut.

Where this leaves the plan: chunk size (3f) and prefix width / data (3i) are ruled out as the
lever. Next candidates: (A) mid-layer X^(0) so the encoder sees contextualised states instead
of embeddings (`--encoder-layers 6`, HF only); (B) an auxiliary loss that forces the top-level
stream to predict far content (e.g. next-chunk-latent prediction, or the recursive loss at
level 1 against LLM hidden states); (C) initialising F^(1) from the LLM's own lower layers.
(A) is implemented and is the next run.

Self-distillation finished 12-09 10:51: 10,000 en + 5,000 ja conversations (thinking block in
99.98%), after the engine loop was rewritten to continuous submission (`eng.add_request` /
`eng.step`, 128 live, KV 64 GiB): 470-565 gen tok/s vs 320-370 with batched `llm.generate`
(waits for the longest answer of each batch). vLLM alone reaches 1443 tok/s at 96 short
sequences; the gap is KV capacity (avg ~1.3k tokens/seq x 128 > 69k-token pool).
Bug found while packing: `_conv_messages` dropped an explicit `reasoning_content` field, so the
`distill_en` records used by the r16 run had **no thinking blocks** (fixed, test added,
corpora rebuilt: distill_en 7.4M tokens / 5.3M assistant, distill_ja 4.2M / 3.8M).

## 3j. Short A/B 12-09 (user: compare on few steps before committing GPU time)

A = `ink16x4_r16_enc6` (mid-layer X^(0)) stopped at step 200 (checkpoint kept, resumable);
B = `ink16x4_r16_mem` (memory loss, lags 2..32, beta 0.3) probed at step 1800; reference
`ink16x4_r16_chat` @3000. `scripts/probe_range.py` (HF, exact, 8 docs):

| run | step | effective range val_en, loss of last 64 tok with K=128 / 512 / 2048 ctx | long_en 4096 delta | mem cos-dist lag 2 / 8 / 32 |
|---|---|---|---|---|
| r16_chat | 3000 | 3.550 / 3.533 / 3.538 | +0.001 | - |
| A enc6 | 200 | 3.668 / 3.665 / 3.659 | +0.009 | - |
| B mem | 1800 | 3.568 / 3.554 / 3.564 | -0.002 | 0.31 / 0.40 / 0.42 |

B's heads *do* reconstruct chunks up to 512 tokens back from the level-1 latent (held-out
cosine distance 0.3-0.4 vs 1.0 at init), i.e. **the far content is now present in the vector the
converter sees** - and the token decoder still ignores it: range flat, delta zero. A at 200 steps
is indistinguishable from noise (+0.009; the run is at 7% of its schedule). Conclusion: the
bottleneck has moved from "the hierarchy does not carry far context" (3i) to "**a frozen LLM does
not read it from 16 soft-prefix rows**". Prefix/soft-prompt tuning is known to steer style and
task, not to inject arbitrary content into a frozen model; the paper trains the token decoder.

Next lever (proposed): let the token decoder learn the readout with **LoRA on its attention
projections**, trained jointly with the hierarchy. vLLM's Inkling2 supports LoRA on exactly
those modules (`wq_du/wk_dv/wv_dv/wo_ud/...`, `vllm/models/inkling2/nvidia/lora.py`) with the
NVFP4 base kept packed (expert LoRA would need BF16 experts, so attention only), so the result
stays servable. B resumed to 3000 for the record (ETA ~21:00).

## 3k. Run D `ink16x4_r16_lora` (LoRA r=32 on wq/wk/wv/wo + memory loss; 12-09 22:30 -> ~06:00)

Plumbing verified before the run: HF LoRA vs vLLM LoRA (PEFT dir, `LoRARequest`) agree on
next-token log-probs to 0.39 nats max with a deliberately large random adapter whose effect is
2.6-2.8 nats (base path agrees to 0.13), so the export format and module names are right and
the NVFP4 base stays packed. Training cost: 7.7 -> 9.0 s/step (LoRA backward through 48 layer
executions), peak 25.7 GiB.

Probe at step 600 (training paused 8 min, resumed): range val_en 3.667 / 3.651 / 3.651
(K=128/512/2048), delta +0.001, mem cos-dist 0.48-0.54. LoRA weights are moving (B norms 1.2-2.1
per module from 0) and chat-val loss tracks the mem-only run within 0.01, i.e. **so far the LoRA
has not changed what the LLM does with the prefix**. Final probe/eval at step 3000 decides.

Sobering number from `diag_prefix.py` on the r16_chat model: teacher-forced loss on the
*training* retrieval answers (7-digit numbers etc.) is 3.31 nats/token - the model does not
solve its own NIAH training records (random digits would be 2.3). The bottleneck for exact
content is the lossy path chunker(16 tok -> 1024) -> F1 -> chunker2 -> F2 -> G2 -> converter;
the memory heads reach cosine 0.5-0.7 to the chunk summary, far from the ~23 bits a number
needs. The paper trains everything from scratch on 134B tokens and reports PPL, not retrieval;
mPHOTON has seen ~25M tokens per run on a frozen decoder.

### 3k (final). D at step 3000

| | r16_chat | mem (B) | **lora+mem (D)** |
|---|---|---|---|
| valchat_en / valthink_en loss | 2.736 / 2.278 | 2.765 / 2.344 | **2.727 / 2.257** |
| val_en PPL (eval.py) | 65.2 | - | 65.1 |
| range val_en K=128 / 2048 | 3.550 / 3.538 | 3.568 / 3.564 | 3.573 / 3.575 |
| long_en delta 4k / 8k | -0.003 / -0.001 | -0.002 / - | -0.002 / +0.006 |
| RULER en ALL 4k / 8k | 0.00 / 0.00 | - | 0.00 / 0.00 |
| needle | 0/3 | - | 0/3 |
| mem cos-dist lag 2 / 32 | - | 0.31 / 0.42 | 0.27 / 0.40 |

LoRA on the attention projections improved the chat-val loss by 0.01-0.09 over the mem-only run
(the readout got slightly better at *using the previous chunk*) and changed nothing about far
context: range flat, delta ~0, RULER 0, needle 0. Four levers are now ruled out at this budget:
chunk size (3f), prefix width + retrieval data (3i), memory loss (3j), decoder LoRA (3k);
mid-layer input (A) is untested beyond 200 steps.

## 3l. Where this leaves the verification

What is confirmed: the mechanics of the paper (hierarchical prefill, chunk-parallel local
decoding, HierGen == RecGen under consistency, KV footprint independent of context, the
throughput/TPM gains at long prompts) and a servable deployment of it on a quantised LLM.
What is not reproduced: a converted frozen LLM that *uses* context beyond the previous chunk.
The paper never claims that for conversion - it trains all parts from scratch on 134B tokens
and measures PPL, where PHOTON is 20-50% worse than vanilla even then. The note.com author's
"works for single-key retrieval" result is at odds with everything measured here and was later
attributed by them to an engine bug on the failing tasks; the passing ones were not re-verified.
Remaining ideas, each a day or more: (i) train F^(1) initialised from the LLM's own lower
layers so the stream speaks the LLM's language; (ii) a two-stage curriculum that first trains
the token decoder (LoRA) to read *un-compressed* previous-chunk embeddings as prefix, then
tightens the bottleneck; (iii) much longer training.

## 3m. Curriculum stage 1 (12-10) and what the kiyo2010 re-implementation tells us

**Stage 1** (`--raw-prefix`: prefix = previous chunk's 16 raw embeddings, hierarchy bypassed,
LoRA r=32 only): eval at step 100 valchat_en **1.73** / valthink_en 1.53 / val_en 2.99 vs 2.73 /
2.26 / 4.04 for the best hierarchy run (D). So the frozen LLM + attention LoRA *can* read a
previous chunk through the prefix position when it is uncompressed - the 1-nat gap between D and
stage 1 is what the compression path (chunker -> F1 -> F2 -> G2 -> converter) loses. The first
run diverged to NaN at step ~130 (lr 3e-4, LoRA matmul under bf16 autocast); rerun with the
LoRA path in fp32 outside autocast, lr 1e-4, NaN guard and `best.pt` (`runs/stage1_lora`).

**kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver** (read for design, no code reused; details from
an explore pass over the repo at alpha 1.2.2):
- Not a multi-level hierarchy: one level, ~0.9M parameters (softmax-pooled embedding means +
  rank-16 corrections), and the **frozen LLM itself is both the coarse encoder** (run over chunk
  latents as inputs_embeds) **and the local decoder**. Prefix = gate x coarse-hidden + low-rank
  expansion, 16 rows for Inkling. Trained 8-112 steps on ~10 synthetic needle examples with
  next-token CE + KL to the full-context teacher. README: "No long-context accuracy improvement
  has been demonstrated"; their own ablation checks whether zero latents do as well.
- **The needle results in the note.com articles come from a lexical retriever**, not from the
  hierarchy: at every chunk rollover an IDF-weighted term-overlap search over the original
  prompt tokens copies up to ~3 matching lines (<= 4 x 32 tokens) plus the question verbatim
  into the local decoder's KV. That explains "single-key retrieval 100%, similar-key / summary /
  aggregation 0%" exactly (lexical match works, anything needing the latent does not).
- Their later research track (PHOTON-Adapter) moves to ICAE/gisting-style compression with LoRA
  on the encoder pass and a staged curriculum (hidden-state MSE -> autoencoding -> QA) - the
  same direction as our stage 1/2, independently arrived at; it is Qwen-0.5B only and unwired.

Ideas adopted from it (re-implemented, not copied): (a) zero-prefix / zero-summary ablation as
a standard diagnostic (our `diag_prefix.py` "start" condition already is that); (b) the frozen
LLM as the coarse encoder is worth a try for mPHOTON's F^(2) replacement - it makes the latent
stream speak the LLM's language for free (idea (i) of 3l, without new weights); (c) a retrieval
side channel is a legitimate *engineering* addition for exact-match needs, but it is not PHOTON
and would have to be labelled as such; not planned.

### 3m (cont.) Stage 1 final (12-10 17:10, `runs/stage1_lora`, lr 1e-4, 1000 steps)

valchat_en 1.705 / valthink_en 1.448 / val_en 2.975 (step 1000, monotone from 1.758 / 1.566 /
3.006 at step 100). Probe: val_en last-64 loss 2.41 at every K (the raw prefix is exactly one
chunk, so the range is 32 tokens by construction; the number itself - 2.41 vs 3.55 for the
hierarchy runs - is the ceiling stage 2 is chasing). 26 of 1000 steps hit a non-finite grad and
were skipped by the new guard; no divergence. `best.pt` = step 1000 is the stage-2 init.

Reading: an attention LoRA of 13M params lets the frozen Inkling use 16 uncompressed prefix
embeddings almost as well as real context (vanilla loss on the same tail is ~2.2). Whether that
readout survives when the prefix is the *converter's* output is what stage 2 tests; the
llm-encoder run (F^(2) = the LLM, running now, 11.2 s/step, ETA 02:45) tests the orthogonal idea
that the latent stream itself should live in the LLM's representation space.

## 3n. `ink16x4_r16_llmenc` (F^(2) = the frozen LLM; 12-10 17:18 -> 12-11 03:24, 11.2 s/step)

| | D lora+mem | **llmenc** (no LoRA) |
|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | **2.697 / 2.244** |
| range val_en K=128 / 2048 | 3.573 / 3.575 | 3.607 / 3.585 |
| long_en delta 4k | -0.002 | +0.002 |
| mem cos-dist lag 2 / 32 | 0.27 / 0.40 | 0.37 / 0.44 |

Best chat-val loss of any hierarchy run so far, without decoder LoRA, and the stream in the LLM's
own space did not change the far-context picture (flat range, delta 0). The idea helps the
*previous-chunk* readout a little (the latent is "LLM-shaped"), not the carrying of far content.
vLLM evaluation of this adapter failed twice (latent prompts exceed the chunk-sized
`max_model_len`; the hidden-state hook captured nothing) - fixed below, re-run pending; the HF
probe above is exact.

Stage 2 (`runs/stage2_lora`, init from stage-1 LoRA at lr 3e-5, hierarchy lr 3e-4) at step
1200: valchat_en 2.94 / valthink_en 2.54 - *worse* than D at the same step (2.77 / 2.42 at 1200
in the mem run). The stage-1 LoRA, trained to read raw embeddings at the prefix, is being
unlearned/overwritten as the converter output replaces them; the curriculum transfer is not
free. Final numbers ~11:00 decide.

## 3o. Stage 2 final and the anneal run (12-11)

**Stage 2** (`runs/stage2_lora`: hierarchy from scratch + LoRA initialised from stage 1 at lr 3e-5):
valchat_en 2.753 / valthink_en 2.304, range val_en 3.575 / 3.565 (K=128 / 2048), delta 0.000,
RULER 0.00, mem cos-dist 0.31 / 0.42. Identical to D (2.727 / 2.257) within noise - the stage-1
LoRA brought nothing once the prefix became the converter output. Chat-val was *worse* than D
during the first half (3.10 at step 200 vs 2.77) and only caught up by the end, i.e. the LoRA
first had to unlearn the raw-embedding readout.

**Anneal** (`runs/anneal_lora`, λ 0->1 over steps 0-1500, running; ETA 18:45): the eval loss
is a mixture during the ramp and not comparable with other runs until step 1500. Training
token loss at λ=0.67 (step 1000) is 1.35 - the blend is still carrying the raw embeddings - and
the eval (λ=1 always) sits at 3.65. After the ramp: step 1600 valchat 3.11 -> step 2000 3.04,
still above D's 2.73 at the same step with 1000 steps of pure-converter training left. The
early signal is that once the raw component is gone the model is where the other runs are;
final probe at ~19:30.

### 3o (final). Anneal run at step 3000

| | D | stage 2 | **anneal** |
|---|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | 2.753 / 2.304 | 3.005 / 2.561 |
| range val_en K=128 / 2048 | 3.573 / 3.575 | 3.575 / 3.565 | 3.766 / 3.737 |
| long_en tail / delta 4k | 4.18 / -0.002 | 4.18 / -0.002 | 4.41 / +0.005 |
| RULER en ALL | 0.00 | 0.00 | 0.00 |
| mem cos-dist lag 2 / 32 | 0.27 / 0.40 | 0.31 / 0.42 | **0.15 / 0.16** |

The anneal is the *worst* of the three on every token metric (it spent half its budget with a
prefix that was mostly raw embeddings, so the converter got 1500 effective steps) and has by far
the best memory heads: the latent conditioning each chunk reconstructs chunks 32 back with
cosine 0.84. This is the clearest form of the finding so far: **the hierarchy can be made to
carry 500+ tokens of context in its latent, and the frozen decoder's loss does not move by a
single hundredth of a nat when it does.** Gradually tightening the bottleneck did not make the
LoRA readout follow the compression; at λ=1 the model is where every other run is.

Verdict on (ii): both forms (stage 1 -> 2 replacement, and anneal) fail to transfer the
uncompressed-prefix readout to compressed prefixes. Together with 3f/3i/3j/3k/3n: with ~25M
training tokens per run and the decoder frozen up to an attention LoRA, no tested lever makes
the token level use context beyond the previous chunk. The paper's recipe (train the decoder
from scratch, 134B tokens) and the conversion goal (keep the pretrained decoder) appear to be
in tension at this scale; see 3l for what remains (decoder-side initialisation of F^(1), much
longer training).

## 3p. Idea (i), small scale (12-11/12): F^(1) = the LLM's own layers over chunk latents

800 steps each, memory loss, no LoRA; reference = mem run (B) at the same step.

| step 800 | B (ref) | **i_l1_pre6** (F^(1) = layers 0-5) | **i_l1_full** (F^(1) = whole LLM) |
|---|---|---|---|
| valchat_en / valthink_en | **2.955 / 2.609** | 3.031 / 2.734 | 3.091 / 2.767 |
| range val_en K=128 / 2048 | - | 3.717 / 3.682 | 3.602 / 3.535 (4 docs) |
| long_en delta 4k | - | -0.001 | +0.000 |
| mem cos-dist lag 2 / 32 | 0.48 / 0.54 (@600) | 0.18 / 0.19 | **0.05 / 0.06** |

Chat loss is *worse* than the 1024-d trained encoder at equal steps (a 2304-d chunker/converter
pair with 2.5x the parameters learns more slowly), and the far-context measures are unchanged.
The memory heads are the striking part: with the whole frozen LLM as F^(1), the latent
conditioning a chunk reconstructs chunks 32 back with cosine 0.94 after 800 steps - the LLM is
an excellent context encoder for its own embeddings - and the token decoder still does not use
it (range flat, delta 0). Note the per-step cost: 8.5 s (pre6) and 15 s (full) vs 7.5 s.

Verdict on (i) at this scale: the quality of the latent stream is not the limiting factor either.
Every diagnostic now points at the same interface: the frozen decoder (with or without an
attention LoRA) reads an uncompressed previous chunk through the prefix (stage 1, 2.41) but does
not read *any* learned compressed representation of it, however informative (cos 0.94 to the
chunk summary). Training the decoder itself (beyond attention LoRA) is what the paper does and
what conversion forbids; the remaining knob inside the conversion constraint is a much larger
decoder adapter (full-rank, or MoE-expert LoRA, which vLLM cannot serve in NVFP4) or far more
training, neither of which this verification can afford to test well.

## 3q. Long run `runs/long_lora_mem`, snapshot at 2500 (12-12 13:14; paused for the signal run)

Same config as D. valchat_en 2.753 / valthink_en 2.413 at 2500 (D reached 2.727 / 2.257 at 3000
with its LR already decayed; this run is still at constant LR, so on track or slightly better).
Probe: range val_en 3.579 / 3.555 (K=128 / 2048), delta -0.005, mem cos-dist 0.31 / 0.41 -
identical to every previous run. Checkpoint `step2500.pt`; resumes after the signal run.

Teacher caches for the KL term are being built (vLLM prompt_logprobs top-8 over whole 2048-token
records, 0.3 s/record => ~5 h for all 60k; chat_en/chat_ja (27k records) are dropped from the
build for this first signal run - the KL term is then zero on those records - to keep the
schedule; the signal run starts ~16:00).

## 3r. Signal run `runs/signal_lora` (pos-weight 3 + counterfactual gamma 0.5 + KL 0.5; 12-12 16:50 -> 12-13 03:55)

| | D | **signal** |
|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | 3.387 / 2.825 |
| diag true / start / shuffled / other-doc (valchat_en) | 2.72 / 3.43 / 3.35 / 3.67 | 2.84 / 5.70 / **12.21 / 12.00** |
| range val_en K=128 / 2048 (4 docs) | 3.57 / 3.58 | 3.50 / 3.50 (noisy) |
| long_en tail / delta 4k | 4.18 / -0.002 | 4.93 / +0.006 |
| RULER en ALL | 0.00 | 0.00 |
| train cf_loss 50 -> 3000 | - | 0.95 -> 0.12 |

The counterfactual term did exactly what it was asked: the decoder now depends on the latent's
*identity* - a wrong latent costs 9 nats per token (vs 0.9 for D), the "start" latent 2.9. It did
**not** make the decoder read far *content*: the true-latent loss is worse than D's (2.84 vs 2.72,
the CE paid for the discriminative pressure), the effective range is still flat, delta ~0,
RULER 0. The model learned a cheap way to satisfy the margin - make the output distribution
collapse (loss ~12) whenever the prefix is not the one it was trained with on that window - which
is a key-matching behaviour on the latent, not a reading of what the latent encodes. KL to the
full-context teacher stayed at 1.4-1.7 nats (the teacher sees the context; the student cannot
match it with what it has). Position weighting alone is not separable here (not ablated).

Taken together with 3a-3q this closes the loop on the training signal as well: the hierarchy
carries the content (3o/3p), the decoder can be forced to *condition on* the latent (3r), and
still nothing in the latent is used to predict tokens better than the previous chunk already
allows. The remaining explanation is capacity on the decoder side of the interface: 16 soft
rows into a frozen 24-layer MoE decoder (plus a rank-32 attention LoRA) are read as a key, not
as a message, within the training budgets tested here.

## 3s. Other public implementations, second pass (12-13)

- **kiyo2010 alpha 1.4** ("improved long context"): one opt-in flag that re-inserts the two Inkling
  role tokens `<|message_user|><|content_text|>` *before* the 16-row soft prefix in the local window
  (they were absent after compression). No parameter, loss, data or chunking change since 1.2.2.
  Evidence: 15 -> 19 / 60 on already-seen LongBench-v2 dev items, 95% CI [-1.7, +16.7] pp; the
  author disclaims a general gain. Their frozen "research" patch contains the same diagnostics we
  run (donor prefix from another document, prefix-norm probes) with no published outcomes.
  Cheap to test in mPHOTON (emit the role tokens before the prefix) - low expected value.
- **kmizu/photon-plugin** (HF, Qwen/Gemma, frozen weights) and **Altena-Works/Lux** (HF, Qwen3.5
  and Inkling-2-Mini, frozen weights, large codebase): both compress *K/V per layer* (pooled keys in
  the real key space, values with a zero-init residual; Lux adds `+log(mass)` and a learned per-head
  tier bias) rather than feeding a soft prefix; training is KL to the full-context teacher for
  30-200 steps. Both publish the control that matters: **compressed-only retrieval = 0** (Lux 16K
  four-arm ablation 0/0/0/0; photon-plugin's Qwen JSON `photon_hit: False` at every length), and
  every headline number comes from re-injecting raw tokens/KV chosen by a router. Independent
  confirmation of our 3o/3p/3r finding across three model families and two injection points.
- Adopted (re-implemented): KV-level injection as a *diagnostic* (`photon/kvmem.py`), because it is
  the one axis not yet tested here - the slot lives in the space frozen attention already reads,
  with an explicit mass prior; our attention LoRA is strictly more read-side capacity than either
  repo had. Lux's "far-query block-ranking" objective is noted as the next candidate loss.
- Not adopted: retrieval / raw re-injection side channels (user: out of scope).

## 3t. Long run at 5000 (12-13 13:37; 2x the data of any previous run, LR still constant)

| | D @3000 (decayed) | long @2500 | **long @5000** |
|---|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | 2.753 / 2.413 | **2.707 / 2.226** |
| range val_en K=128 / 512 / 2048 (8 docs) | 3.573 / 3.572 / 3.575 | 3.579 / 3.555 / 3.555 | 3.511 / 3.463 / 3.469 |
| long_en 4k: tail / delta | 4.18 / -0.002 | 4.43 / -0.005 | 4.27 / **-0.022** |
| long_en 8k delta | +0.006 | - | -0.017 |
| RULER en ALL 4k / 8k | 0.00 | - | 0.00 / 0.00 |
| mem cos-dist lag 2 / 32 | 0.27 / 0.40 | 0.31 / 0.41 | 0.25 / 0.39 |

(The queue's probe5000 used 4 docs; the 8-doc re-probe above is the comparable one.)

More data keeps improving the *local* numbers slowly (chat loss -0.02 to -0.19 vs D, range curve
0.1 lower everywhere) and does nothing for far context: the range is flat between K=256 and
2048 (the K=128 -> 256 step is the previous-chunk effect, present in every run), the ablation
delta is slightly *negative* (long context hurts by 0.02 nats: with 4096 tokens of history the
top-level stream has drifted further from what the decoder was trained to read), RULER 0.
Steps 2500 -> 5000 cost 6 h for -0.046 valchat loss; a 100M-token run would not change the
far-context picture on this trend. Checkpoint `step5000.pt` kept; the run can be resumed to
10000 (LR decay from 7000) if a final chat-loss number is wanted, but the long-context question
is answered: no.

## 3u. KV-level memory, S=1 (`runs/kvmem_kv1`, 800 steps; 12-13 17:38-19:40)

| step 800 | D | mem run | **kv1** (D + 1 K/V slot per layer) |
|---|---|---|---|
| valchat_en / valthink_en | 2.947 / 2.650 | 2.955 / 2.609 | **2.898 / 2.530** |
| range val_en K=128 / 256 / 2048 | - | - | 3.671 / 3.619 / 3.627 |
| long_en 4k delta | - | - | -0.000 |
| mem cos-dist lag 2 / 32 | - | 0.48 / 0.54 (@600) | 0.45 / 0.49 |

The KV slot is the **best 800-step chat loss of any run** (-0.05 / -0.08 vs D at the same step), at
no extra step time (7.8 s), and the projector is clearly used (V weights grew from 0 to norm 17;
K norm 52). It is read as the previous chunk is read - the far-context picture is the same flat
range and zero delta. The learned per-head bias stayed at ~0 (±0.02): the frozen heads neither
seek nor shun the slot beyond the log(16) prior. S=4 (3000 steps) running, ETA 02:30.

## 3v. KV-level memory, S=4 (`runs/kvmem_kv4`, 3000 steps; 12-13 19:47 -> 12-14 03:30)

| | D | kv1 @800 | **kv4 @3000** |
|---|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | 2.898 / 2.530 | **2.719 / 2.247** |
| diag true / start / shuffled / other (valchat) | 2.72 / 3.43 / 3.35 / 3.67 | - | 2.73 / 3.77 / 3.43 / 3.67 |
| range val_en K=128 / 256 / 2048 | 3.573 / 3.577 / 3.575 | 3.671 / 3.619 / 3.627 | 3.592 / 3.548 / 3.543 |
| long_en delta 4k / 8k | -0.002 / +0.006 | -0.000 / - | **+0.024 / +0.018** |
| RULER (niah_single, multikey, vt @4k) | 0 / 0 / 0 | - | 0 / 0 / 0 |
| mem cos-dist lag 2 / 32 | 0.27 / 0.40 | 0.45 / 0.49 | 0.23 / 0.36 |

The S=4 run ends where D ends on chat loss (the early kv1 advantage did not compound), and the
context-ablation delta is **+0.024 / +0.018** - the first positive, consistent (4k and 8k, 16
docs each) delta of any adapter, i.e. the last 512 tokens are predicted 0.02 nats better with the
full document than with the last 1024 tokens only. For scale: vanilla's delta is +0.12, and D's
-0.002; the range probe (8 docs, last 64 tokens) does not resolve it (3.548 -> 3.543). The KV
slots therefore carry a *measurable but tiny* amount of far content to the decoder; nothing a
retrieval task can use (RULER 0). The frozen heads still do not seek the slots (head bias ±0.05).

Taken with 3u: the KV injection point is better than the soft prefix at the same budget
(faster early learning, the only non-zero far-context signal) and is the direction to push if
the project continues - e.g. slots in the *keys' own* space via a per-layer projector initialised
from the real K/V statistics of chunk tokens (so the slot starts as "the mean key/value of the
chunk", which Lux showed frozen attention reads with no training), plus the far-query ranking
loss. Serving would need a vLLM kernel change (extra K/V rows per layer per sequence).

## 3w. KV memory with (a) anchor + (b) ranking, served through (c) vLLM (12-14)

**Implementation.** (a) `--kv-anchor`: slot 0 of every layer pulled (cosine) towards the mean real
K/V of the window's own tokens, captured inside the attention call. (b) `--kv-rank-weight`: the
decoder's own queries' attention mass on the slots must be higher on windows of far-context
(retrieval) records than elsewhere (logistic on the mass gap; `needs_far` flag through the data
path). (c) `photon/vllm_kvmem.py`: the memory slots are a second softmax partition merged into
vLLM's Inkling2 attention between the FA4 kernel (which exposes `out`/`lse`) and `gate_sink`:
`lse' = logaddexp(lse, lse_mem)`, outputs re-weighted; per-step slot batch assembled from the
scheduled request ids (vLLM suffixes caller ids with a hash - matched by prefix); rows registered
per sub-request by the engine. Verified against the HF path: greedy 24/24 identical tokens, first
token log-probs within 0.09-0.16 (base-path noise 0.13). Two traps cost most of the day:
`enforce_eager=True` makes vLLM's eager mixed-prompt_embeds path hit a device-side index assert
(independent of this module; use piecewise graphs, where `_attention` is already an eager break),
and the first "verification" only exercised an ad-hoc path, not the engine.

**Result** (`runs/kvmem_abc`, kv4 + anchor 0.5 + rank 0.5, 3000 steps; eval through vLLM):

| | kv4 | **kvabc** |
|---|---|---|
| valchat_en / valthink_en | 2.719 / 2.247 | 2.751 / 2.308 |
| range val_en K=128 / 2048 | 3.592 / 3.543 | 3.650 / 3.613 |
| long_en delta 4k / 8k | +0.023 / +0.023 | +0.019 / +0.018 |
| RULER en ALL 4k / 8k | 0.00 / 0.00 | 0.01 / 0.00 (cwe 0.03 / 0.02) |
| train anchor / rank loss @3000 | - | 0.047 / 0.000 |
| mem cos-dist lag 2 / 32 | 0.23 / 0.36 | 0.19 / 0.29 |

Both auxiliary losses were driven to ~0 (slot 0 matches the chunk's mean K/V; the retrieval
windows' queries do put more mass on the slots), and the picture is the same as kv4: delta
+0.02, RULER 0, chat loss marginally worse. The decoder attends to the slots where asked and
still does not extract what it needs from them. The far-context delta is now reproduced
through two independent attention implementations (HF eager, vLLM Triton/FA4), so it is real
and it is 0.02 nats - one sixth of vanilla's, with no retrieval ability.

Status of the servable path: a KV-memory adapter now runs end-to-end in vLLM with the NVFP4
base packed (adapter dir with `kvmem.*` tensors), at the usual engine throughput; this is the
first mPHOTON variant with any measurable far-context effect that is also deployable.

## 3x. KV memory S=8 (`runs/kvmem_kv8`, + anchor, 3000 steps; 12-14 15:40 -> 23:53)

| | kv4 | kvabc (S=4) | **kv8** |
|---|---|---|---|
| valchat_en / valthink_en | 2.719 / 2.247 | 2.751 / 2.308 | **2.715 / 2.251** |
| range val_en K=128 / 2048 | 3.592 / 3.543 | 3.650 / 3.613 | 3.584 / 3.566 |
| long_en delta 4k / 8k | +0.023 / +0.023 | +0.019 / +0.018 | **-0.000 / +0.006** |
| RULER multikey / vt @4k | 0 / 0 | 0 / 0 | 0 / 0 |
| RULER ALL 4k / 8k | 0.00 | 0.01 | 0.00 |

Doubling the slots (projector 101M params) matched kv4 on chat loss and *lost* the +0.02 delta
(0.000 / +0.006); multikey and vt - the tasks where S >= number of candidates for the first time -
stay at 0. Slot count is not the limiting factor; per the agreed criterion, S=16/32 are not run.
The far-context signal of the KV line sits at 0-0.02 nats across S=1/4/8 and with/without the
auxiliary losses: real, reproducible, and too small to matter.

## 3y. Closing assessment of the KV line

Across kv1/kv4/kvabc/kv8 (4 runs, ~30 h): KV-level injection reads the previous chunk slightly
better than the soft prefix at equal steps and is the only variant with a non-zero far-context
delta; the frozen decoder attends to the slots when a loss asks it to (rank loss -> 0) and takes
the chunk's mean K/V when asked (anchor -> 0.05), yet neither moves retrieval off zero nor the
delta above 0.02. The remaining candidates (late-layer-only slots, per-head attended-key anchors,
longer training) each add a day and attack the same interface from angles whose precursors
(bias stayed ~0 per layer; attention mass already steerable; long run flat) argue against them.
Recommendation: close the verification here and write up.

## 3z. KV memory S=2 (`runs/kvmem_kv2`, + anchor, 3000 steps; 12-15 00:48 -> 08:38)

| | D (soft prefix) | kv2 | kv4 | kv8 |
|---|---|---|---|---|
| valchat_en / valthink_en | 2.727 / 2.257 | 2.729 / 2.255 | 2.719 / 2.247 | 2.715 / 2.251 |
| delta 4k: mean +- se (docs > 0) | -0.003 +- 0.003 (5/16) | **+0.026 +- 0.004 (15/16)** | +0.023 +- 0.006 (13/16) | -0.001 +- 0.003 (7/16) |
| delta 8k: mean +- se (docs > 0) | +0.006 +- 0.005 (9/16) | **+0.030 +- 0.004 (16/16)** | +0.023 +- 0.004 (14/16) | +0.006 +- 0.004 (11/16) |
| range val_en K=128 / 2048 | 3.573 / 3.575 | 3.553 / 3.522 | 3.592 / 3.543 | 3.584 / 3.566 |
| RULER ALL / multikey / vt | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| vanilla delta 4k / 8k | +0.124 +- 0.018 / +0.109 +- 0.013 | | | |

S=2 gives the largest and most consistent far-context delta of the whole project (+0.026 / +0.030,
positive on 31 of 32 documents, t ~ 7), a fifth to a quarter of vanilla's, with chat loss equal to
D. The S sweep is therefore non-monotone with the optimum at the low end: 2 > 4 >> 8 ~ 0, i.e.
*few, strong* slots that the frozen heads cannot dilute are better than many. RULER stays at 0:
the slots improve next-token prediction a little everywhere in a long document but do not give
the model an addressable memory. This closes the KV line as planned (HANDOVER 3y) with its best
point identified and servable (`models/mphoton-kv2`).

## 4. Inference benchmark `bench.py` (re-measured 12-15 afternoon on `mphoton-kv2`; supersedes everything earlier)

`bench.py` drives an *adapter directory* through `PhotonEngine` (the server's path: LoRA, KV memory,
continuous scheduling) and times the vanilla baseline through the same engine with a KV pool sized
for full sequences. 16-token KV pages. All rows in `models/mphoton-kv2/bench.json`.

| regime (prompt/new) | batch | vanilla tok/s / TTFT / KV | mPHOTON RecGen tok/s / TTFT / KV | speed-up |
|---|---|---|---|---|
| PF 2048/128 | 8 | 72 / 4.2 s / 236 MiB | 117 / 0.20 s / 12.8 MiB (HierGen 120) | 1.6x |
| PF 2048/128 | 32 | 107 / 12.4 s / 236 MiB | **290** / 0.53 s / 12.8 MiB | **2.7x** |
| DE 128/2048 | 8 | 129 / 0.37 s / 236 MiB | 140 / 0.20 s / 12.8 MiB (HierGen 136) | 1.1x |
| DE 128/2048 | 32 | 243 / 1.4 s / 236 MiB | **336** / 0.75 s / 12.8 MiB | 1.4x |
| PF 4k/128 | 4 | 44 / 4.3 s / 300 MiB | 77 / 0.41 s / 13.3 MiB | 1.7x |
| PF 8k/128 | 4 | 30 / 8.1 s / 428 MiB | 79 / 0.20 s / 14.3 MiB | 2.6x |
| PF 8k/128 | 16 | 37 / 24.8 s / 428 MiB | **174** / 0.65 s / 14.3 MiB | **4.7x** |
| PF 16k/128 | 4 | 18 / 15.0 s / 684 MiB | 77 / 0.24 s / 16.3 MiB | 4.3x |

TPM (Ktok/s per GiB of KV): vanilla 0.03-1.05, mPHOTON 4.9-26.9 (x20-170).

Reading. KV per sample is flat in prompt length (hierarchy ~0.25 MiB per 1k tokens on a constant
12 MiB LLM window; 16-token pages cut the window from 36 to 12 MiB) and TTFT stays 0.2-0.7 s
where vanilla's prefill grows to 25 s. The throughput ratio grows with batch and prompt length:
at batch 8 the LLM decode itself is the bottleneck for both (below), at batch 32 / 8k-16k prompts
mPHOTON is 2.7-4.7x. The 12-07 PF numbers (mixed-prompt bug, 3e) and the 12-15 morning table
(hidden-sync accounting, below) are retired.

### 4a. Where a decode step goes (12-15, `scripts/profile_engine.py`)

The morning table reported "vLLM step 9-17 ms, hierarchy 40-55 ms" and concluded the Python
hierarchy update was the bottleneck. That was a measurement artefact: vLLM schedules
asynchronously (`async_scheduling=True` by default), so when `llm_engine.step()` returns the
tokens of step N the forward of step N+1 is already on the GPU; the engine then created the new
token ids as a *device* tensor, and that pageable H2D copy is a stream synchronisation - it waited
for the whole forward and booked it as hierarchy time. With explicit `cuda.synchronize` after
`step()`: vLLM host 9.5 ms, GPU wait 52 ms, hierarchy 1.5 ms per step.

Fix (engine, same outputs - see trap): generated ids stay on the host until a chunk closes
(`GenState.tokens_in_chunk` may hold CPU tensors, `PhotonModel._chunk_ids` moves them in one copy),
`push_tokens_many` only merges/unmerges states when a chunk actually closes (before: every step
concatenated every cache for nothing), and all sequences that closed a chunk in the same step
start their next chunk together (`_start_chunks`: one converter pass, one `kvmem_rows_many`,
one `.cpu()`). Host-side hierarchy time is now **0.4-0.8 ms/step** at batch 8-32.

Throughput effect: small. Plain vLLM on the same token pattern (16-token prompts + 16 new tokens
per request, distinct prompts, LoRA, batch 8) runs at 58 ms/step = 130 tok/s - the LLM's MoE decode
is bandwidth-bound at this batch (identical prompts across the batch run at 34 ms/step because fewer
distinct experts are read; do not benchmark with repeated prompts). The engine with the soft-prefix
adapter reaches that floor (131 tok/s); with `mphoton-kv2` it is 118-127 tok/s (run-to-run noise
+-4), i.e. the KV-memory merge (`vllm_kvmem.merge_memory`, fp32 einsums on every token, decode
planner bypassed) costs 3-7 %. Caching the per-step token->request map to cut its 24 stream syncs
per step changed nothing (reverted). On this unified-memory machine overlapping host work with the
GPU does not buy what it would on a discrete GPU: the CPU competes for the same memory bandwidth.
What does buy throughput is batch: mPHOTON's 13 MiB per sequence lets the LLM decode at batch 32
or 64 where vanilla's 236-684 MiB per sequence (and its prefill) does not; 813 tok/s was measured
through the HTTP server at 64 concurrent chats (3t).

## 5. Traps

- vLLM async scheduling: after `llm_engine.step()` returns, the next forward is already running.
  Any stream synchronisation between steps (creating a device tensor from a Python list,
  `.cpu()`, `.item()`) waits for it and gets booked to whatever host timer is running. Keep the
  engine's per-step work host-only; sync once per chunk at most (`_start_chunks`).
- Do not validate engine changes by comparing generated tokens across runs: vLLM's batched MoE
  decode is not run-to-run deterministic here (two identical runs of the same code diverge inside
  the first chunk under greedy decoding). Compare hierarchy *state* (bit-identical for the
  CPU-token path) and batched-vs-individual projector outputs (within 1 bf16 ulp) instead.
- MoE decode speed depends on how many distinct experts the batch touches: a benchmark whose
  sequences share a prompt runs ~1.7x faster than real traffic. Use distinct prompts.
- (from the sibling repo) `apply_chat_template(..., return_tensors="pt")` needs
  `return_dict=True`; `reasoning_effort=0.0` shortens but does not remove the
  thinking trace; the answer starts at `<|content_text|>`.
- Inkling2Loop has no residual stream: the inter-layer state is
  `(hidden_states, block_states)`; the KV cache has 48 entries after the first
  forward (24 + 2 x 12 loop copies). Treat the whole LLM as an opaque
  `inputs_embeds -> logits` function, never slice it.
- `pkill -f <pattern>` with a pattern that appears in the calling shell's own command line kills
  the shell (and everything queued after it). Kill by pid. Happened three times.
- vLLM mixed prompts: the mask key is `prompt_is_token_ids`; a wrong key is silently ignored and the
  zero padding rows overwrite the chunk tokens (3e). Regression test in `tests/test_server.py`.
- vLLM suffixes request ids with `-<hash>`; anything keyed by the caller's id must match by prefix.
- `enforce_eager=True` + mixed `prompt_embeds` batches -> device-side index assert in vLLM's eager
  Inkling2 path (3w). Leave piecewise CUDA graphs on; `Inkling2Attention._attention` is already an
  eager break, so Python-side merges inside it work under graphs.
- Activation checkpointing recomputes layer forwards on the autograd engine's thread: thread-local
  state read by a custom attention function is empty there (CheckpointError "different number of
  tensors"). Use process-global state; also compute per-layer derived tensors *inside* the
  checkpointed region so forward and recompute save the same tensors (`photon/kvmem.py`).
- `caching_allocator_warmup` in transformers pre-allocates the full bf16 model size before loading;
  with the dequantised experts that is 49 GiB on top of the load (2). `inkling_jit.install_packed_loading`
  disables it.
- The HF `ALL_MASK_ATTENTION_FUNCTIONS` early-exit checks `_global_mapping`, not the instance mapping
  that `__setitem__` writes to: a custom attention implementation name must be registered in
  `_global_mapping` as well or the model silently runs without masks.
- Self-distillation / teacher-cache throughput through vLLM is KV-pool bound: ~1 MiB per token for
  this model (12 cache groups, 2 MiB pages); `llm.generate` on a batch waits for the longest answer
  (25% engine occupancy) - submit continuously through `engine.add_request` / `engine.step`.
- `datasets` streaming of large parquet datasets intermittently logs `Bad file descriptor` retries
  on this machine; harmless, but skipping many documents (`skip_docs`) is slow - prefer small corpora.
