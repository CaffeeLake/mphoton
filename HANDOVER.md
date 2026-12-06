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

## 2. Traps

- (from the sibling repo) `apply_chat_template(..., return_tensors="pt")` needs
  `return_dict=True`; `reasoning_effort=0.0` shortens but does not remove the
  thinking trace; the answer starts at `<|content_text|>`.
- Inkling2Loop has no residual stream: the inter-layer state is
  `(hidden_states, block_states)`; the KV cache has 48 entries after the first
  forward (24 + 2 x 12 loop copies). Treat the whole LLM as an opaque
  `inputs_embeds -> logits` function, never slice it.
