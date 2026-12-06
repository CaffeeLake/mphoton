# Handover: results, numbers, traps

Rule: a later measurement voids an earlier one; keep only live numbers here.
Narrative of *why* goes to `README.md`, plan/status to `PLANS.md`.

## 0. State (2026-12-06, start)

Nothing trained or measured yet. Design decided, see README "Interpretation".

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

Still falling at the end; no plateau. The vanilla-model baseline on the same
batches is in section 4 (fill in). Token loss at step 1 was 4.57 (the frozen
LLM alone with random prefixes already "works" inside a 16-token window), so
the numbers above measure how much of the long-range context the hierarchy
hands back to the LLM.

## 4. Traps

- (from the sibling repo) `apply_chat_template(..., return_tensors="pt")` needs
  `return_dict=True`; `reasoning_effort=0.0` shortens but does not remove the
  thinking trace; the answer starts at `<|content_text|>`.
- Inkling2Loop has no residual stream: the inter-layer state is
  `(hidden_states, block_states)`; the KV cache has 48 entries after the first
  forward (24 + 2 x 12 loop copies). Treat the whole LLM as an opaque
  `inputs_embeds -> logits` function, never slice it.
