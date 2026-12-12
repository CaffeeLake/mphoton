# Plan and status (mPHOTON)

Legend: `[ ]` todo, `[~]` in progress, `[x]` done, `[-]` dropped (reason given).

## 1. Core implementation (scratch backbone)

- [x] `photon/config.py`, `photon/layers.py` (RMSNorm, RoPE, GQA SDPA attention,
  SwiGLU, `CausalTransformer` with an explicit per-layer KV cache).
- [x] `photon/modules.py`: `Chunker` (concat + linear), `ContextEncoder`,
  `Converter` (1 vector -> `R_l` vectors), `LocalDecoder` (prefix + units,
  bounded causal attention, chunk-parallel).
- [x] `photon/model.py` training forward: `L_token + alpha * L_rec`.
- [x] `photon/model.py` generation: hierarchical prefill, `HierGen`, `RecGen`.
- [x] `tests/` (15 tests): shapes; causality (perturbing token `t` does not change logits
  `< t`); teacher-forced logits == HierGen step logits on the same prefix;
  RecGen == HierGen when `X̂ == X` is forced; cache length accounting.

## 2. Inkling-2-Mini backbone

- [x] `photon/inkling_hf.py` (+ `inkling_jit.py` packed experts): wrap the frozen HF text model. Embedding =
  `embed_tokens` (normed), token decoder = all 24 layers (+loop) driven with
  `inputs_embeds` on the local window `[U; tokens of chunk]`, head =
  `final_input`/`norm`/`lm_head`/softcap. The converter output must be a
  valid *input embedding* for the LLM (it is prepended to the chunk as
  `R_1` soft-prompt vectors), so `D_0 = 2304`.
- [x] (embedding chosen) Decide what `X^(0)` is for the encoder: the embedding (paper) vs a
  mid-layer hidden state of the LLM. Start with the embedding (cheap; the
  encoder is trained from scratch anyway).
- [x] Memory plan (see HANDOVER 2): bf16 model ~52 GiB; the local decoder runs on
  `(B * M_1)` windows of length `R_1 + C_1`, so activations are tiny; training
  with the frozen LLM requires backprop *through* it to reach the converter
  (activations for 24 layers x 3 passes over short windows — fine with
  gradient checkpointing or small batch).

## 3. Data / training

- [x] `data.py` (fineweb-edu 24M + fineweb-2 ja 16M tokens, val sets, wikitext test): a few hundred MB of English+Japanese text (wikitext-103 +
  a slice of `HuggingFaceFW/fineweb` / `fineweb-2` if network allows; else
  local text), tokenised with the Inkling tokenizer, packed to `T = 2048`.
- [x] `train.py` (first run done: HANDOVER 3): AdamW, cosine schedule, bf16 autocast, grad-ckpt option,
  logs `L_token`, `L_rec` per level, PPL. Scratch model first (sanity), then
  Inkling backbone (train only encoder/converter/upper decoder, LLM frozen).

## 4. Evaluation

- [x] `bench.py` (HANDOVER 4): per-sample KV memory and tokens/s for vanilla Inkling vs
  PHOTON HierGen vs RecGen, PF (2048 in / 128 out) and DE (128 in / 2048 out),
  mirroring Table 1 / Table 2.
- [x] `eval.py` (HANDOVER 3): held-out PPL of the converted model vs vanilla; a few greedy
  samples; the "codeword at the start of a long prompt" retrieval check from
  the note.com article.

## 4a. Deployment (user priority 2026-12-07)

- [x] `photon/export.py`: adapter directory (hierarchy weights bf16 + config + base symlink). No re-quantisation.
- [x] `photon/engine.py`: continuous scheduler over vLLM `LLMEngine`; EOS/stop; sampling params; RecGen/HierGen per request.
- [x] `photon/server.py`: OpenAI-compatible server with streaming; `/v1/responses` with reasoning items and `previous_response_id` (user request); protocol tests `tests/test_server.py`. Inkling reasoning/tool-call block parser `photon/inkling_format.py` (chat `tool_calls`, Responses `function_call` items, tool rounds through the chat template).
- [x] Smoke test engine + server (HANDOVER 3c): engine == lockstep output; HTTP load numbers.
- [-] Native vLLM model plugin (`vllm serve <dir>`): not feasible, see README "Why not a native vLLM model plugin".
- [-] (not pursued; vLLM path is the deliverable) GGUF export of the adapter for a llama.cpp-side driver.

## 4b. Next experiments

- [x] `runs/ink16x4` to 2600 steps: PPL 35.5 / 22.2 / 72.0 (HANDOVER 3b); adapter `models/mphoton-ink16x4-s2600`.
- [x] (worse, HANDOVER 3f) Lower compression: `runs/ink8x4` C=(8,4), R=(8,4), batch 8, window_fraction 1/16
  (same LLM tokens/step as ink16x4, 2x hierarchy tokens), 2600 steps, same WSD; started
  12-07 15:13, 12.2 s/step, ETA ~23:50 JST. Compare PPL / needle against ink16x4 at 2600.
- [x] Chat-format training data: `data.py` chat corpora with assistant masks (ultrachat en 12M
  tokens / magpie-sft ja 8M, val sets), `loss_mask` in the model, `--train-chat/--chat-fraction`
  in train.py, local-JSONL source for self-distilled turns (`scripts/distill_chat.py`, GPU, to run).
- [x] Public reasoning-SFT data (user question 12-07): smoltalk2 `*_think` splits (Qwen3-32B
  `<think>` traces -> `reasoning_content` -> Inkling `<|content_thinking|>` block) en 2.5M +
  systemchats 4.0M + multilingual 3.0M tokens, Tengentoppa-sft-reasoning-ja 2.75M (ja), val sets.
  OpenThoughts3 traces (~10k tokens each) do not fit 2048 and were left out. Plan for the chat run:
  self-distilled 10k en + 5k ja (queued) + these ~12M reasoning tokens + ultrachat/magpie 20M +
  plain text, `--train-chat` mix.
- [x] `tool_choice` enforced by prefilling the model turn (named function / required / none).
- [x] `--kv-block-size` plumbing for vLLM (untested until the GPU is free).
- [x] (code) Feed the encoder a mid-layer LLM hidden state: `InklingHFBackbone(encoder_layers=N)`
  runs pre-loop layers 0..N-1 (N <= 6, cache-free, verified == stock forward on a tiny config);
  `train.py --encoder-layers`, recorded in the adapter config. HF-backbone only (vLLM has no
  partial forward; `PhotonEngine` refuses such adapters). [ ] train a run with it.
- [x] (code) efficiency, from the review: `--kv-block-size 16` default in the server (verify on GPU:
  `scripts/smoke_engine.py <adapter> 16`; estimate: 20-token window -> 2 pages = 33 MiB vs 66 MiB
  with 64-token pages, so ~2x not 4x; R=16 adapters (32-token window) fill 2 pages exactly); batched hierarchy updates across sequences finishing in
  the same step (`PhotonModel.push_tokens_many`, grouped by state signature; test == individual);
  per-step timing split engine / hierarchy in `/stats`. "One request per sequence" is not possible
  in vLLM (a chunk's KV starts from a fresh prefix, and the engine has no append-to-finished API);
  the per-chunk overhead is one prefill step per 16 tokens (~6%) plus the Python hierarchy time,
  which the batching addresses.
- [-] (superseded by the memory loss and the llm_encoder variant) Train the recursive loss at level 1 in the LLM's own space (requires the
  LLM final hidden state as target; skipped so far).

## 4b-2. Run `ink16x4_r16_chat` (user decision 12-08: (1)+(3))

- [x] (HANDOVER 3i: no far context) C=(16,4), **R=(16,4)**, **chat data only** (user: the base is a chat model; plain web text
  is off-distribution for the token decoder): synthetic retrieval tasks (RULER-style, training
  filler, seeds disjoint from eval; en 6k + ja 3k records), self-distilled 3k, reasoning SFT
  (smoltalk2 think en/sys/multi, Tengentoppa ja), ultrachat/magpie. batch 8, window_fraction 1/32
  (64 windows x 32 tokens), 3000 steps. Restarted 12-08 13:05 with 0% text, 7.7 s/step, ETA
  ~19:25; `scripts/after_train.sh` then exports and runs longeval + eval automatically.
  Judge by longeval delta / RULER and chat-val loss, not text PPL.
  **Result (HANDOVER 3i): no change in delta / RULER; prefix carries the previous chunk only.**
- [x] Self-distillation complete: 10k en + 5k ja with thinking blocks (continuous-submission engine loop).
- [x] stopped at 200 for the A/B (HANDOVER 3j); `runs/ink16x4_r16_enc6`: `--encoder-layers 6`, R=(16,4), chat-only incl. full distilled sets;
  started 12-09 12:13, 10.5 s/step, ETA ~21:00; `scripts/after_train_hf.sh` evaluates (HF backend).
- [x] (code, GPU-free) memory loss `--mem-lags/--beta` (README "mPHOTON additions"); tests.
- [x] B `ink16x4_r16_mem` (memory loss) to 3000: heads reconstruct far chunks (cos-dist 0.3-0.4),
  token decoder ignores them (HANDOVER 3j).
- [x] D `ink16x4_r16_lora` (LoRA r=32 on attention + memory loss): chat loss slightly better,
  far context unchanged (HANDOVER 3k). Export `models/mphoton-ink16x4-r16-lora` (with PEFT LoRA,
  vLLM-servable).
- [x] (ii) curriculum (HANDOVER 3m/3o): stage 1 (raw previous-chunk prefix + LoRA) shows the LLM reads an
  uncompressed prefix (valchat 1.73 vs 2.73) - HANDOVER 3m. Rerun after NaN; then stage 2:
  init from stage-1 LoRA, switch to converter output, train hierarchy (+LoRA at low lr).
- [x] stage 2 and anneal both run (HANDOVER 3o): no transfer of the readout to compressed prefixes.
- [x] (code) prefix anneal `--anneal-prefix START,END` (HANDOVER 3o when run): blend raw prev-chunk
  and converter prefix, λ 0→1; test. Planned run after stage 2: init from stage-1 LoRA, anneal
  over steps 0..1500 of 3000, lora_lr 1e-4, mem loss.
- [x] Reviewed kiyo2010's re-implementation (HANDOVER 3m): their needle results are a lexical
  retrieval side channel; adopt the "frozen LLM as coarse encoder" idea as a later variant.

## 4c. Long-context evaluation (user request 12-07)

- [x] `longeval.py` + `photon/ruler.py`: ctxloss (position bins + ablation delta), RULER subset,
  cache per (task, model, fingerprint), resume, `report` offline, child process per model.
  Data: `long_en` (PG-19, 48 books, all >= 16k tokens, 41 >= 32k), `long_ja` (ja Wikipedia, 48,
  13 >= 32k). Tests: generator, cache/resume/report, scorer == logits.
- [x] Run on GPU: vanilla, ink16x4@2600, ink8x4@2600 at 4k/8k (en, ja): HANDOVER 3h. Adapters
  carry no far context (delta 0.00, RULER 0.00); 16k deferred (would add nothing yet).
- [x] Found + fixed the vLLM mixed-prompt key bug on the way (HANDOVER 3e).
- [x] `mc` task: QuALITY (60 q, ~7.4k tok) and LongBench-v2 (23 q fit in 16k) by answer-letter
  logprob; question sets pre-selected and cached. Not scheduled for now (user).

## 5. Docs

- [x] Skeletons of README / AGENTS / PLANS / HANDOVER.
- [x] Progress/ETA convention (AGENTS.md, `photon/progress.py`).
- [ ] Keep updated at every milestone.
