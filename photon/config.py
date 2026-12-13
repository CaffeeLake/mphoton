"""Configuration dataclasses.

Notation follows the paper: level ``l`` in ``1..L`` has chunk length ``C_l``
(``chunk_sizes[l-1]``), latent width ``D_l`` (``dims[l]``; ``dims[0]`` is the
token-embedding width the chunker at level 1 consumes), and converter width
``R_l`` (``prefix_lens[l-1]``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TransformerConfig:
    """A small LLaMA-style causal transformer (used for F^(l) and G^(l), l >= 2)."""

    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int | None = None
    ffn_dim: int | None = None
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.ffn_dim is None:
            # LLaMA rule: 2/3 * 4 * dim rounded up to a multiple of 256
            self.ffn_dim = 256 * math.ceil(8 * self.dim / 3 / 256)
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0


@dataclass
class PhotonConfig:
    """Hyper-parameters of the hierarchy.

    ``dims[0]`` is the width of the encoder-side token embedding (``X^(0)``);
    ``decoder_dim`` is the width of the token decoder's input/hidden space.
    They coincide for the Inkling backbone (both are the frozen 2304-d
    embedding) and may differ for the scratch backbone (paper: 416 vs 1664).
    """

    chunk_sizes: list[int] = field(default_factory=lambda: [4, 4])
    prefix_lens: list[int] = field(default_factory=lambda: [2, 2])
    dims: list[int] = field(default_factory=lambda: [416, 1664, 1664])
    encoder: list[TransformerConfig] = field(default_factory=list)   # F^(1..L)
    decoder: list[TransformerConfig] = field(default_factory=list)   # G^(2..L)
    decoder_dim: int = 1664
    alpha: float = 0.3                 # weight of the recursive loss
    rec_levels: list[int] | None = None  # interfaces l where L_rec is applied (default: 2..L)
    # memory loss (mPHOTON addition, not in the paper): from the level-1 latent conditioning chunk s,
    # linear heads reconstruct the chunker summaries A^(1)_{s-k} for each lag k (cosine distance).
    # Forces the hierarchy to carry far content regardless of how much the token loss asks for it.
    mem_lags: list[int] = field(default_factory=list)
    beta: float = 0.0                  # weight of the memory loss
    vocab_size: int = 32000            # scratch backbone only
    tie_scratch_embeddings: bool = False
    token_decoder: TransformerConfig | None = None   # scratch backbone only
    encoder_layers: int = 0            # Inkling backbone: X^(0) = hidden after this many pre-loop LLM layers (0 = embedding)
    lora_rank: int = 0                 # Inkling backbone: LoRA rank on the LLM attention projections (0 = frozen)
    lora_alpha: float = 0.0
    # curriculum stage 1 (mPHOTON addition): the level-1 prefix is the *raw decoder embedding of the
    # previous chunk* (requires R_1 == C_1); the hierarchy is bypassed and only the LoRA learns to read
    # chunk content from the prefix position. Stage 2 switches back to the converter output.
    raw_prefix: bool = False
    # curriculum "anneal" (mPHOTON addition): during training the level-1 prefix is
    # (1 - lam) * raw previous-chunk embeddings + lam * converter(latent), with lam ramped 0 -> 1 by
    # train.py (``PhotonModel.prefix_blend``). Requires R_1 == C_1. Inference always uses lam = 1.
    anneal_prefix: bool = False
    # --- training-signal reshaping (mPHOTON additions, 12-12; none affects inference) ---
    # position weights inside a chunk: token j gets weight 1 + pos_weight * exp(-j / pos_tau); the first
    # tokens of a chunk are the ones that depend on the prefix (HANDOVER 3i), so they carry the gradient
    # that teaches the decoder to read it
    pos_weight: float = 0.0
    pos_tau: float = 2.0
    # counterfactual negatives: the same windows are decoded once more with a *wrong* level-1 latent
    # (latents of another sequence in the batch); the loss adds gamma * max(0, margin - (CE_wrong - CE_true))
    # per token, so the decoder is pushed to depend on the latent's content rather than on the tokens alone
    cf_gamma: float = 0.0
    cf_margin: float = 1.0
    # KL distillation towards the full-context vanilla model: kl_weight * KL(teacher || student) over the
    # teacher's cached top-k next-token distribution (data.py teacher cache); zero = off
    kl_weight: float = 0.0
    # KV-level memory (photon/kvmem.py): the level-1 latent also becomes `kv_slots` key/value slots in every
    # attention layer of the frozen LLM (HF backbone only; not servable by vLLM yet). 0 = off.
    kv_slots: int = 0
    kv_rank: int = 256
    kv_mass: float = 16.0
    kv_anchor: float = 0.0             # (a) weight of the chunk-K/V anchor loss on slot 0
    kv_rank_weight: float = 0.0        # (b) weight of the far-query slot-ranking loss (needs retrieval records in the batch)
    # top-level context encoder F^(L) = the frozen LLM itself, run over the chunk latents as input
    # embeddings (idea taken from kiyo2010's re-implementation, re-implemented): requires
    # dims[L] == backbone.dim; the latent stream then lives in the LLM's own representation space.
    llm_encoder: bool = False
    # generalisation (idea (i) of HANDOVER 3l): which level's F^(l) is the LLM (0 = llm_encoder's default,
    # the top level) and how much of it: 0 = the whole frozen model (vLLM-servable through the
    # hidden-state hook), N > 0 = only its first N pre-loop layers (HF backbone only).
    llm_encoder_level: int = 0
    llm_encoder_layers: int = 0

    # ------------------------------------------------------------------ helpers
    @property
    def num_levels(self) -> int:
        return len(self.chunk_sizes)

    @property
    def meta_context(self) -> int:
        """C_{<=L}: tokens generated per top-level step."""
        return math.prod(self.chunk_sizes)

    def cumulative_chunk(self, level: int) -> int:
        """C_{<=l}: tokens per level-``level`` unit."""
        return math.prod(self.chunk_sizes[:level])

    def validate(self) -> None:
        L = self.num_levels
        assert L >= 1
        assert len(self.prefix_lens) == L, "one R_l per level"
        assert len(self.dims) == L + 1, "dims = [D_0, D_1, ..., D_L]"
        assert len(self.encoder) == L, "one context encoder per level (the top one is ignored with llm_encoder)"
        assert len(self.decoder) == L - 1, "one context decoder per level l >= 2 (level 1 is the backbone)"
        for l in range(L):
            assert self.encoder[l].dim == self.dims[l + 1]
        for l in range(L - 1):
            # G^(l+2) operates in the level-(l+1) latent space
            assert self.decoder[l].dim == self.dims[l + 1]
        if self.rec_levels is None:
            self.rec_levels = list(range(2, L + 1))
        for l in self.rec_levels:
            assert 2 <= l <= L, "recursive loss at level 1 is not supported (token space)"

    # ------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PhotonConfig":
        d = dict(d)
        d["encoder"] = [TransformerConfig(**e) for e in d.get("encoder", [])]
        d["decoder"] = [TransformerConfig(**e) for e in d.get("decoder", [])]
        if d.get("token_decoder") is not None:
            d["token_decoder"] = TransformerConfig(**d["token_decoder"])
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PhotonConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


def tiny_config(vocab_size: int = 101, L: int = 2) -> PhotonConfig:
    """A CPU-sized config for unit tests."""
    chunk = [3, 2, 2][:L]
    prefix = [2, 1, 2][:L]
    dims = [16] + [24] * L
    enc = [TransformerConfig(dim=24, n_layers=1, n_heads=2, ffn_dim=48) for _ in range(L)]
    dec = [TransformerConfig(dim=24, n_layers=1, n_heads=2, ffn_dim=48) for _ in range(L - 1)]
    cfg = PhotonConfig(chunk_sizes=chunk, prefix_lens=prefix, dims=dims, encoder=enc, decoder=dec,
                       decoder_dim=32, alpha=0.3, vocab_size=vocab_size,
                       token_decoder=TransformerConfig(dim=32, n_layers=2, n_heads=2, ffn_dim=64))
    cfg.validate()
    return cfg
