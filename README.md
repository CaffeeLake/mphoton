# PHOTON — hierarchical autoregressive LM, re-implemented from the paper

Re-implementation of **PHOTON: Hierarchical Autoregressive Modeling for Lightspeed
and Memory-Efficient Language Generation** (Ichikawa et al., arXiv:2512.20687,
ACL 2026), with two backbones:

- a **from-scratch** LLaMA-style backbone (paper-faithful, used for unit tests and
  small training runs), and
- a **converted LLM** backbone: `../Inkling-2-Mini-Uncensored-V1` is used frozen as
  the level-1 token decoder, the token embedding and the LM head; the hierarchical
  encoder / converter / level-2 decoder are new, trained modules. This is the
  "convert an existing LLM into PHOTON" experiment from the two note.com articles
  by Kiyoyuki Shingu, done independently.

This is not Fujitsu's implementation. Where the paper is ambiguous the choice made
here is written down in "Interpretation" below.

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
  config.py      PhotonConfig / LevelConfig / TransformerConfig
  layers.py      RMSNorm, RoPE, GQA attention (SDPA), SwiGLU, CausalTransformer + KVCache
  modules.py     Chunker, ContextEncoder, Converter, LocalDecoder
  backbone.py    Backbone protocol + ScratchBackbone (paper-style embed / token decoder / head)
  inkling.py     InklingBackbone: frozen Inkling-2-Mini as embed / token decoder / head
  model.py       PhotonModel: training forward, prefill, HierGen / RecGen generation
  data.py        tokenised packed text dataset
  train.py       training loop
  bench.py       KV memory + throughput benchmark (vanilla vs HierGen vs RecGen)
tests/           pytest unit tests on a tiny scratch model (CPU)
```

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

## Status

See `PLANS.md` for the plan and `HANDOVER.md` for measured results and traps.
