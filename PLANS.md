# Plan and status (mPHOTON)

Legend: `[ ]` todo, `[~]` in progress, `[x]` done, `[-]` dropped (reason given).
Results live in `HANDOVER.md` (0.1 = every run in one table, 0.2 = decision tree); this file is
the plan and its status only. Rewritten 2026-12-15 from the chronological log (history in git).

## 1. Core (paper-faithful, scratch backbone)

- [x] Config, LLaMA-style layers with explicit KV cache, chunker / converter, `PhotonModel`
  (teacher-forced forward with `L_token + alpha L_rec`; prefill; HierGen; RecGen; per-sequence API).
- [x] Tests: causality, teacher-forced == streamed logits (both modes), RecGen == HierGen before the
  first top-level boundary, cache bounds, per-sequence API == lockstep, batched updates == individual.

## 2. Inkling-2-Mini as the token decoder

- [x] HF backbone for training (`inkling_hf.py`), experts kept packed with JIT Triton dequant
  (`inkling_jit.py`) after the bf16 load OOM-killed the machine (HANDOVER 2).
- [x] vLLM backbone for inference (`inkling_vllm.py`): NVFP4 packed, mixed `prompt_embeds` chunks,
  LoRA requests, hidden-state hook (llm_encoder), KV-slot merge (`vllm_kvmem.py`).
- [x] Export format (`export.py`): hierarchy (+ LoRA in PEFT format, + KV projector) with the base
  referenced by relative symlink; never re-quantised.
- [x] `PhotonEngine` (continuous scheduler, one vLLM request per chunk, batched hierarchy updates,
  admission control) and `photon.server` (chat / completions / Responses, streaming, reasoning and
  tool-call block parsing, `tool_choice` by prefill, `--max-total-tokens`, 16-token KV pages).
- [-] Native vLLM model plugin: not feasible (per-chunk fresh prefix; no append-to-request API).
- [-] GGUF export: vLLM path is the deliverable.

## 3. Data and training

- [x] Text (fineweb-edu / fineweb-2), chat with assistant masks (ultrachat, magpie-sft), reasoning
  SFT (smoltalk2 think, Tengentoppa), self-distilled Inkling turns (15k, continuous-submission
  engine), synthetic retrieval records (RULER-style, training filler), teacher top-k caches.
- [x] `train.py`: WSD schedule, resume, NaN guard + best checkpoint, loss mask, window subsampling,
  all mPHOTON options; progress/ETA lines everywhere (AGENTS.md).

## 4. Evaluation

- [x] `eval.py` (PPL vs vanilla, samples, needle), `bench.py` (KV / throughput PF-DE),
  `longeval.py` (ctxloss position bins + context-ablation delta; RULER subset; multiple choice),
  cached per (task, model, config), resumable, `report` offline.
- [x] Diagnostics: `scripts/probe_range.py` (effective range, delta, memory heads),
  `scripts/diag_prefix.py` (true / start / shuffled / other-doc prefix ablation).
- [x] Reviewed external re-implementations (kiyo2010 1.2-1.4, kmizu/photon-plugin, Altena-Works/Lux):
  design only, no code reuse; their long-context numbers rest on raw-token re-injection (HANDOVER 3m/3s).
- [-] Multiple-choice runs (QuALITY / LongBench-v2): implemented, not scheduled (user).
- [x] `bench.py` rewritten to drive adapters through `PhotonEngine`; re-measured on kv2 (HANDOVER 4).
- [x] Hierarchy update cost: the 40-55 ms was a hidden-sync artefact of vLLM's async scheduling; real host cost 0.4-0.8 ms/step after
  keeping ids on the host, merging states only at chunk close and batching chunk starts (HANDOVER 4a). Engine is at the plain-vLLM
  floor for soft-prefix adapters, 3-7 % below it with KV memory (merge kernel). Throughput lever is batch, not the hierarchy.

## 5. Experiments on the far-context problem (all run; see HANDOVER 0.1 / 0.2)

- [x] Chunk size C=(8,4) - worse. Prefix width R=16 + chat/retrieval data - no change.
- [x] Memory loss (far-chunk reconstruction heads) - latent carries content, decoder ignores it.
- [x] Attention LoRA r=32 - reads a raw prefix (2.41), not a compressed one.
- [x] Frozen LLM as F^(2) / as F^(1) (whole or layers 0-5) - best chat loss, far context unchanged.
- [x] Prefix curriculum (stage 1 -> 2; anneal) - readout does not transfer to compressed prefixes.
- [x] Training signal (position weights, counterfactual negatives, KL to full-context teacher) -
  decoder becomes latent-dependent, not latent-reading.
- [x] 2x data (5000 steps) - local gain only.
- [x] KV-level slots S=1/4/8 with anchor + ranking losses, served via vLLM - delta +0.02 at S=4,
  0 at S=8; RULER 0 throughout.
- [x] KV slots S=2 - best delta of the project (+0.026 / +0.030, 31/32 docs), RULER 0 (HANDOVER 3z).

## 6. Not planned (would need a new idea on the decoder side of the interface)

- Late-layer-only slots; per-head anchors to attended keys; longer KV training (HANDOVER 3y).
- Lexical retrieval / raw-token re-injection side channels (out of scope by user decision).
- Full decoder fine-tuning or MoE-expert LoRA (not servable in NVFP4; outside the conversion premise).

## 7. Docs

- [x] README (layout, quick start, deployment, evaluation, additions, learned, status), HANDOVER
  (0.1 table, 0.2 tree, 0.3 adapters, chronological record), AGENTS (conventions), LICENSE.
- [x] kv2 recorded; docs closed 2026-12-15. Adapter README: `models/mphoton-kv2/README.md`
  (models/ is git-ignored; the README travels with the adapter directory).
