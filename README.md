# mPHOTON (PHOTON-modoki) — a hierarchical autoregressive LM, re-implemented from the paper

**mPHOTON** is an independent, verification-only re-implementation of
**PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and
Memory-Efficient Language Generation** (Ichikawa et al., Fujitsu, arXiv:2512.20687,
ACL 2026). It is *not* the authors' implementation; "PHOTON" below refers to
the method in the paper, "mPHOTON" to the code in this repository. See
`LICENSE`: personal, non-commercial verification use only; anything else
requires the original authors' permission.

Two backbones:

- a **from-scratch** LLaMA-style backbone (paper-faithful, used for unit tests and
  small training runs), and
- a **converted LLM** backbone: `../Inkling-2-Mini-Uncensored-V1` is used frozen as
  the level-1 token decoder, the token embedding and the LM head; the hierarchical
  encoder / converter / level-2 decoder are new, trained modules.

Where the paper is ambiguous the choice made here is written down in
"Interpretation" below.

## What PHOTON is (one paragraph)

Tokens are embedded (`X^(0)`), grouped into chunks of `C_1`, each chunk is
concatenated and projected (**chunker** `C^(1)`) and the chunk sequence is run
through a causal transformer (**context encoder** `F^(1)`) giving `X^(1)`; repeat
for `L` levels. Top-down, a **converter** `U^(l)` expands one level-`l` latent
into `R_l` prefix vectors, and a **local decoder** `G^(l)` — a causal transformer
that sees only `[prefix; the units of the current chunk]` — predicts the
level-`(l-1)` units of the chunk. At level 1 the units are tokens, so `G^(1)` is an
ordinary LM over a window of `R_1 + C_1` positions. Global context lives only in
the encoder streams, whose KV caches hold `T / prod(C)` entries instead of `T`.
Two decoding modes: **HierGen** re-encodes every generated chunk bottom-up
(all encoder caches live); **RecGen** keeps only the top-level encoder cache and
feeds the decoder-side reconstructions `X̂^(L-1)` back into the top-level chunker.
Training loss: next-token CE + `α` · cosine distance between `X̂^(l-1)` and `X^(l-1)`.

## Layout

```
photon/
  config.py        PhotonConfig / TransformerConfig
  layers.py        RMSNorm, RoPE, GQA attention (SDPA), SwiGLU, CausalTransformer + KVCache
  modules.py       Chunker C^(l), Converter U^(l)
  backbone.py      Backbone protocol + ScratchBackbone (paper-style embed / token decoder / head)
  inkling_hf.py    frozen Inkling-2-Mini via transformers (training; gradients flow through it)
  inkling_jit.py   keeps the NVFP4/MXFP8 experts packed in transformers, Triton dequant per forward
  inkling_vllm.py  frozen Inkling-2-Mini via vLLM (inference; NVFP4 packed, prompt_embeds)
  model.py         PhotonModel: training forward, prefill, HierGen / RecGen generation,
                   per-sequence API (init_state / token_prefix / push_tokens)
  export.py        adapter directory: hierarchy weights + config, base model referenced, never re-quantised
  engine.py        PhotonEngine: continuous scheduler, one vLLM request per token chunk, hierarchy per sequence
  inkling_format.py Inkling block parser (reasoning / text / tool-call blocks) = vLLM's inkling reasoning+tool parsers
  server.py        OpenAI-compatible HTTP server (/v1/completions, /v1/chat/completions, /v1/responses, streaming)
  data.py          tokenised packed text (fineweb-edu en + fineweb-2 ja, wikitext)
  progress.py      progress bar + ETA lines for every long-running script
train.py           training loop (WSD schedule, resume)
eval.py            PPL vs vanilla, greedy samples, needle-in-haystack
bench.py           KV memory + throughput (PF / DE) vanilla vs HierGen vs RecGen
longeval.py        long-context quality: position-binned loss + context-ablation delta, RULER-style
                   tasks (photon/ruler.py); cached per (task, model, config) in bench_cache/, resumable,
                   `report` compares cached runs without a GPU
scripts/           smoke / profiling scripts
tests/             pytest unit tests on a tiny scratch model (CPU)
```

## Quick start

```
uv sync --extra serve --torch-backend=cu130               # pyproject.toml + uv.lock
.venv/bin/vllm download-kernels                           # flashinfer kernels (not uv-managed)
.venv/bin/python -m pytest tests -q                       # 26 tests, CPU
.venv/bin/python scripts/build_data.py                    # ~40M train tokens -> data/cache
.venv/bin/python train.py --backbone inkling --out runs/ink16x4 --chunks 16,4 --prefix 4,4 \
    --dim 1024 --layers 4 --batch 4 --seq-len 2048 --window-fraction 0.25 --steps 1200
.venv/bin/python eval.py  --run runs/ink16x4 --ppl --gen --needle
.venv/bin/python bench.py --run runs/ink16x4 --batch 8 --regimes pf,de
```

All of these print `[... 12/400 3.0% | 14.2 s/it | eta 1h32m | done ~04:05]` lines.

## Long-context evaluation

```
.venv/bin/python scripts/build_long_docs.py        # 48 PG-19 books (en) + 48 long ja Wikipedia articles
.venv/bin/python longeval.py --task ctxloss --models vanilla,models/mphoton-ink16x4-s2600 --lengths 4096,8192,16384 --n 16
.venv/bin/python longeval.py --task ruler   --models vanilla,models/mphoton-ink16x4-s2600 --lengths 4096,8192,16384 --n 20
.venv/bin/python longeval.py report --task ruler --models ...          # tables from cache, no GPU
```

`ctxloss` needs no decoding: teacher-forced loss per 1024-token position bin, and the
**context-ablation delta** = loss of the last 512 tokens given only the previous 512 minus
given the whole document — the information a model actually extracts from the far context.
`ruler` decodes <= 64 tokens per sample (NIAH single / multi-key / multi-value / multi-query,
variable tracking, common- and frequent-words extraction; `--lang ja` uses Japanese filler and
wording). Both are chosen because mPHOTON's cost is in decoding, not prefill, and because the
question is whether compressed context is retained; MMLU-style short prompts do not test that.
`mc` scores QuALITY / LongBench-v2 four-way questions by the log-prob of the answer letter
(one hierarchy pass per question, no decoding). Each model runs in a child process (one engine resident at a time); vanilla is scored through
vLLM `prompt_logprobs`, mPHOTON through chunk-parallel vLLM windows (`--photon-backend hf` for
the transformers path). (base model stays NVFP4)

```
.venv/bin/python -m photon.export --run runs/ink16x4 --out models/photon-ink16x4 --link-base
.venv/bin/python -m photon.server --adapter models/photon-ink16x4 --port 8001
curl localhost:8001/v1/chat/completions -d '{"model":"mphoton","messages":[{"role":"user","content":"Hi"}],
      "max_tokens":64,"mode":"rec","chat_template_kwargs":{"reasoning_effort":0.0}}'
curl localhost:8001/v1/responses -d '{"model":"mphoton","input":"Hi","max_output_tokens":64,
      "reasoning":{"effort":"low"},"stream":true}'
```

Memory cap: `--max-total-tokens N` (SGLang's flag of the same name) bounds the
sum of `prompt + max_tokens` over live sequences; requests beyond it queue
(`/stats` shows `waiting` and `reserved_tokens`), a single request that can
never fit gets 400. It also sizes vLLM's KV pool to one token window per
admissible sequence (the LLM never holds more than `R_1 + C_1` tokens per
sequence, so the pool is small: 36 MiB per live sequence). `--kv-cache-memory-gib`
sets the pool explicitly instead. `--kv-block-size 16` (default) shrinks vLLM's pages: a window of
R_1 + C_1 tokens occupies ceil((R_1+C_1)/16) pages instead of one 64-token page (20 tokens: 2 pages =
32 token-slots, i.e. ~2x less than the 64-slot page; the R=16 adapters' 32-token windows fill 2 pages
exactly); `/stats` reports
`engine_ms_per_step` vs `hierarchy_ms_per_step` so the Python-side hierarchy cost is visible,
and the engine batches the hierarchy updates of all sequences that produced tokens in a step. The hierarchy's own caches are plain torch
tensors (F^(2): ~1 KiB per 64 context tokens per sequence) and are covered by
the same token cap.

`/v1/responses` follows the OpenAI Responses API (string or message-list
`input`, `instructions`, `previous_response_id` chaining, `reasoning.effort`
-> the template's `reasoning_effort`, SSE events `response.created` ...
`response.reasoning_text.delta` / `response.output_text.delta` ...
`response.completed`); `../transformers/responses.py` works against it
unchanged.

Reasoning and tool calls: Inkling emits typed blocks
(`<|message_model|>[name]<|content_thinking|>|<|content_text|>|<|content_invoke_tool_json|> ... <|end_message|>`).
`photon/inkling_format.py` parses them incrementally — the same job as vLLM's
`--reasoning-parser inkling --tool-call-parser inkling`. Chat completions
return `reasoning_content` + `tool_calls` (finish_reason `tool_calls`), accept
`tools` and tool-result messages; Responses return `reasoning` / `message` /
`function_call` items, accept Responses-style `tools`, `function_call` and
`function_call_output` input items. `tool_choice` is accepted but not
enforced (no grammar-constrained decoding in this engine). Parser and
protocol tests with a fake engine and the real tokenizer: `tests/test_server.py`.

The adapter directory holds only the hierarchy (~0.4 GB bf16) and a reference
(symlink) to the untouched base checkpoint. vLLM loads the base in its shipped
NVFP4/MXFP8 form; the hierarchy runs as plain torch modules in the same process
and feeds each token chunk to vLLM as a mixed prompt (`R_1` converter rows as
`prompt_embeds` + the chunk's known tokens). The LLM's KV cache therefore never
exceeds `R_1 + C_1` tokens per sequence; the context lives in the hierarchy's
small caches. Nothing is re-quantised, so the precision problems of re-packing
block-scaled weights (`../transformers/block_quant.py` documents them) do not
arise.

Why not a native vLLM model plugin: vLLM's scheduler grows one KV cache per
request and its attention kernels cannot express "attend only to this chunk's
window plus `R_1` injected rows that change every chunk". PHOTON's token level
needs a fresh short request per chunk, which is exactly what `engine.py` does
on top of vLLM's own `LLMEngine`.

## Interpretation (decisions that the paper leaves open)

1. **Teacher forcing.** During training the autoregressive inputs of `G^(l)` are the
   *encoder-side* units `X^(l-1)` (tokens at level 1). The paper's eq. (6) writes
   `X̂` for these inputs; feeding the decoder's own outputs would make the token
   level non-autoregressive, which contradicts the next-token loss (eq. 10) and
   the decoder-side embedder in Table 10.
2. **Alignment of converter and decoder output ("no-gap" convention).** `G^(l)`
   is a standard shifted causal decoder: the output after consuming unit `s-1`
   is the prediction `X̂^(l-1)_s` of the encoder state *after* chunk `s`. The
   level-`(l-1)` chunk `s` is conditioned on `U^(l-1)(X̂^(l-1)_s)`, i.e. the latest
   prediction, which has seen everything up to chunk `s-1`. Reading eq. (5)–(7)
   literally (`U_{g-1} = U(X̂_{g-1})` with `X̂_{g-1}` predicted from units `< g-1`)
   would leave a one-chunk blind spot before every chunk; we assume that is not
   intended. At the top level there is no decoder above, so chunk `g` is
   conditioned on `X^(L)_{g-1}` with a learned start latent for `g = 1`, exactly
   as in the paper.
3. **HierGen vs RecGen** differ only in what is fed back: HierGen pushes the
   re-encoded `X^(l-1)` into the `G^(l)` input stream and into `C^(l)`; RecGen
   pushes `X̂^(l-1)`. Under `X̂ = X` they coincide (Theorem A.6).
4. **Recursive loss levels.** The cosine loss is applied at the interfaces
   `l = 2..L` by default. At `l = 1` it would compare a decoder hidden state with
   a token embedding, which only makes sense when both live in the same space
   (the paper's decoder embedder is 1664-d vs a 416-d encoder embedder, so there
   too it cannot have been applied literally). It can be enabled per level.
5. **Prompts whose length is not a multiple of `prod(C)`.** Full chunks are encoded;
   the remainder at each level populates the currently-open chunk and generation
   continues from there. Prefill is identical for both decoding modes.

## mPHOTON additions beyond the paper

- **Memory loss** (`--mem-lags 2,4,8,16,32 --beta 0.3`): from the level-1 latent that conditions
  chunk `s`, linear heads must reconstruct the chunker summaries `A^(1)_{s-k}` (cosine distance).
  Added after the diagnosis in HANDOVER 3i: with a frozen LLM the token loss only rewards the
  previous chunk, and the hierarchy learned exactly that; this term pays for carrying far content.
- **Prefix curriculum** (`--raw-prefix`; `--anneal-prefix START,END`): stage 1 trains only a LoRA
  on the LLM's attention with the previous chunk's *raw* embeddings as the prefix (no compression),
  proving the decoder can read a prefix at all; the anneal then blends `(1-λ)·raw + λ·converter`
  with λ ramped 0→1 over training so the readout is never asked to jump from uncompressed to
  compressed input. Inference always uses the converter (λ=1).
- **LoRA on the token decoder's attention** (`--lora-rank`): exported in PEFT format, served by
  vLLM's Inkling2 LoRA support with the NVFP4 base packed.
- **Frozen LLM as top-level context encoder** (`--llm-encoder`): the chunk latents are run through
  the LLM itself (as input embeddings) so the coarse stream lives in its representation space.
- **Mid-layer encoder input** (`--encoder-layers 6`): `X^(0)` is the LLM's hidden state after its
  six pre-loop layers instead of the token embedding (HF backbone only). `--llm-encoder-level 1
  --llm-encoder-layers 6` instead puts the LLM's pre-loop layers in as F^(1).
- **Training-signal reshaping** (12-12, after a multi-model review): `--pos-weight/--pos-tau`
  (loss weight concentrated on the first tokens of each chunk, where the prefix matters);
  `--cf-gamma/--cf-margin` (counterfactual negatives: the same window decoded with another
  sequence's latent must lose by a margin, so the decoder is forced to depend on the latent's
  content); `--kl-weight` (KL to the full-context vanilla model's cached top-k distribution,
  `scripts/build_teacher.py`). None of these change inference.
- **KV-level memory** (`--kv-slots S`, HF backbone only): besides the soft prefix, the level-1 latent
  is projected into `S` key/value slots per attention layer of the frozen LLM, with a `log(16)`
  mass bias and a learned per-head offset (design informed by kmizu/photon-plugin and
  Altena-Works/Lux, which inject compressed context at the KV level; re-implemented). The
  hypothesis: a slot that already lives in a layer's K/V space is readable by frozen attention,
  whereas a soft prefix must be decoded through 24 layers first. Diagnostic; not servable by vLLM.
- Chat-only training with assistant masks, self-distilled targets, synthetic retrieval tasks.

## What was learned (summary of HANDOVER 3)

1. The mechanics reproduce: hierarchical prefill, chunk-parallel local decoding, HierGen ==
   RecGen under consistency, KV independent of context length, 2.4x throughput / 7x less KV at
   2k-token prompts on the NVFP4 base, a servable adapter format with LoRA.
2. Converting a *frozen* pretrained decoder did not yield a model that uses context beyond the
   previous chunk, across every lever tried at ~25M tokens per run: chunk size, prefix width,
   retrieval-style data, memory loss, attention LoRA, LLM-space latents, prefix curricula.
   The far content *is* in the latent (memory heads reconstruct chunks 512 tokens back at cosine
   0.94), and the decoder's loss does not move when it is. The decoder reads an uncompressed
   previous chunk through a prefix (loss 2.41 vs 3.55) but no learned compressed one.
3. The paper's recipe trains the decoder from scratch on 134B tokens; the public "converted
   Inkling" results elsewhere rest on a lexical retrieval side channel, not on the hierarchy
   (HANDOVER 3m). Both facts are consistent with 2.
4. Still open at the time of writing: the one-day run (4x data) and the training-signal run.

## Status (2026-12-12)

- Core, HF training backbone, vLLM inference backbone, engine, OpenAI-compatible server
  (chat / completions / Responses, reasoning + tool-call parsing, LoRA, admission control);
  57 tests.
- Best adapters so far: `models/mphoton-ink16x4-r16-lora` (LoRA r=32 + memory loss) and
  `models/mphoton-ink16x4-r16-llmenc` (frozen LLM as F^(2)); chat-val loss 2.70-2.73,
  previous-chunk context only (HANDOVER 3k/3n). Runs in progress: `runs/long_lora_mem`
  (10k steps) and `runs/signal_lora` (position weights + counterfactual negatives + KL).
- Inference (vLLM NVFP4, batch 8): PF 2048/128 — 2.4x throughput, 7.2x less KV, 17x TPM vs
  vanilla; DE 128/2048 — parity (vLLM step-latency bound); 64 concurrent sequences through the
  HTTP server: 813 tok/s. PF numbers predate the mixed-prompt fix (HANDOVER 3e) and are to be
  re-measured.

Numbers, traps and incidents: `HANDOVER.md`. Plan: `PLANS.md`.
