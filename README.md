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
  lora.py          LoRA on the LLM's attention projections (HF training, PEFT export for vLLM)
  kvmem.py         KV-level memory slots (projector, custom attention, anchor / ranking losses) - HF side
  vllm_kvmem.py    the same slots merged into vLLM's Inkling2 attention (out/lse partition merge)
  data.py          text, chat (assistant masks, reasoning), retrieval-synthetic and teacher-cache corpora
  ruler.py, mc.py  RULER-style and multiple-choice long-context task generators
  progress.py      progress bar + ETA lines for every long-running script
train.py           training loop (WSD schedule, resume, all mPHOTON options)
eval.py            PPL vs vanilla, greedy samples, needle-in-haystack
bench.py           KV memory + throughput (PF / DE) vanilla vs HierGen vs RecGen
longeval.py        long-context quality: position-binned loss + context-ablation delta, RULER-style
                   tasks (photon/ruler.py); cached per (task, model, config) in bench_cache/, resumable,
                   `report` compares cached runs without a GPU
scripts/           data builders, queues (`queue_*.sh`: unattended train -> export -> probe -> longeval),
                   diagnostics (`probe_range.py`: effective range / delta / memory heads; `diag_prefix.py`:
                   true / start / shuffled / other-document prefix ablation), verification of vLLM paths
tests/             pytest unit tests (tiny scratch model, tiny Inkling2Loop config, fake engine) - CPU
```

Data under `data/cache/` (built by `scripts/build_*.py`, ~1.2 GB, not in git): fineweb-edu/fineweb-2
text, ultrachat / magpie-sft chat, smoltalk2 and Tengentoppa reasoning SFT, 15k self-distilled
Inkling turns, 9k synthetic retrieval records, PG-19 / ja-Wikipedia long documents, vanilla
top-8 teacher distributions for the KL term.

## Quick start: serve the released adapter

Code: <https://github.com/CaffeeLake/mphoton>. Adapter:
<https://huggingface.co/Uniboshi/Inkling-2-Mini-Uncensored-V1-mPHOTON-Preview1> (= `mphoton-kv2`).
The base model is downloaded separately; it is never included in an adapter.

```
git clone https://github.com/CaffeeLake/mphoton.git && cd mphoton
uv sync --extra serve --torch-backend=cu130               # pyproject.toml + uv.lock
.venv/bin/vllm download-kernels                           # flashinfer kernels (not uv-managed)
hf download Uniboshi/Inkling-2-Mini-Uncensored-V1 --local-dir ../Inkling-2-Mini-Uncensored-V1   # base, ~19 GB
hf download Uniboshi/Inkling-2-Mini-Uncensored-V1-mPHOTON-Preview1 --local-dir models/mphoton-kv2
ln -s ../../../Inkling-2-Mini-Uncensored-V1 models/mphoton-kv2/base   # or: export MPHOTON_BASE_MODEL=/path/to/base
.venv/bin/python -m photon.server --adapter models/mphoton-kv2 --port 8001 --max-total-tokens 32768
```

The adapter's model card (`models/mphoton-kv2/README.md`) has the full setup, the architecture,
quality and speed numbers. ~25 GiB of GPU memory (NVFP4 base in vLLM + adapter + KV pool).

## Quick start: train

```
.venv/bin/python -m pytest tests -q                       # 60 tests, CPU
.venv/bin/python scripts/build_data.py                    # ~40M train tokens -> data/cache
.venv/bin/python train.py --backbone inkling --out runs/ink16x4 --chunks 16,4 --prefix 4,4 \
    --dim 1024 --layers 4 --batch 4 --seq-len 2048 --window-fraction 0.25 --steps 1200
.venv/bin/python eval.py  --run runs/ink16x4 --ppl --gen --needle
.venv/bin/python -m photon.export --run runs/ink16x4 --out models/ink16x4 --link-base
.venv/bin/python bench.py --adapter models/ink16x4 --batch 8 --regimes pf,de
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

## What was learned (summary; details and numbers in HANDOVER 0.1-0.2)

1. **The mechanics reproduce and deploy.** Hierarchical prefill, chunk-parallel local decoding,
   HierGen == RecGen under consistency (unit-tested), KV independent of context length, and on the
   NVFP4 Inkling-2-Mini through vLLM: KV per sample flat in prompt length (13-16 MiB vs 236-684),
   TTFT 0.2-0.7 s, 1.6x throughput at batch 8 and 2.7-4.7x at batch 16-32 (2k-8k prompts); 813 tok/s
   with 64 concurrent sequences through the HTTP server. The engine runs at the plain-vLLM floor.
   Adapters (hierarchy + optional attention LoRA + optional KV-memory projector) are served with the
   base model untouched and still quantised.
2. **Converting a frozen pretrained decoder did not give a model that uses context beyond the
   previous chunk**, in 18 training runs covering: chunk size, prefix width, chat / self-distilled /
   retrieval-style data, a memory loss, attention LoRA (r=32), the LLM itself as context encoder,
   a prefix curriculum (raw -> compressed, by replacement and by annealing), reshaped training
   signals (position weights, counterfactual negatives, KL to the full-context model), 2x data,
   and KV-level injection with 1/2/4/8 slots per layer, anchor and ranking losses.
   Context-ablation delta stayed at 0.00-0.03 nats (vanilla: +0.12), RULER recall at 0 (vanilla:
   0.87-0.89), needle 0/3.
3. **Where the information stops.** The hierarchy carries far content (memory heads reconstruct
   chunks 512 tokens back at cosine 0.84-0.94, and with the LLM as encoder 0.94); the decoder can
   be made to *attend* to the latent (ranking loss -> 0) and to *depend* on its identity (a wrong
   latent costs +9 nats); and it reads an *uncompressed* previous chunk through a prefix almost as
   well as real context (loss 2.41 vs 3.55). What never happened is reading a *learned compressed*
   representation, at the embedding level or the K/V level. The paper trains the decoder from
   scratch on 134B tokens; the public "converted Inkling" needle results elsewhere come from a
   lexical retrieval side channel (HANDOVER 3m/3s). Both are consistent with 2.
4. **Of the injection points, K/V slots are the better one** (faster early learning, the only
   non-zero far-context delta) and are servable. The slot sweep is non-monotone with the optimum
   at the low end: S=2 gives +0.026 / +0.030 nats (4k / 8k, positive on 31 of 32 documents, about a
   quarter of vanilla's +0.12), S=4 +0.023, S=8 ~0. Even at its best this is a small perplexity
   smoothing over long documents, not an addressable memory (RULER 0).

## Status (2026-12-15)

- Code: core, HF training backbone (packed NVFP4 experts, JIT dequant), vLLM inference backbone,
  engine, OpenAI-compatible server (chat / completions / Responses, reasoning + tool-call parsing,
  LoRA, KV memory, admission control, 16-token KV pages); 60 tests. Long-context evaluation harness
  with cached, resumable, offline-comparable results.
- Runs: 18 adapters in `models/` (HANDOVER 0.3). Best chat loss `mphoton-ink16x4-r16-llmenc`
  (valchat 2.70 vs 2.74 for the plain chat run); best far-context delta `mphoton-kv2` (+0.026).
- All planned experiments are complete. Not planned: more variants without a new idea on the
  decoder side of the interface (HANDOVER 3y); open engineering item: re-measure `bench.py` PF rows.

Numbers, traps and incidents: `HANDOVER.md`. Plan: `PLANS.md`.
