"""Token-level backbone: embedding, local token decoder G^(1) and LM head.

``PhotonModel`` only talks to the backbone through this interface, so the same
hierarchy code runs on top of the scratch LLaMA-style decoder (tests, small
experiments), the frozen Inkling-2-Mini via transformers (training) and via
vLLM (inference).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from .config import PhotonConfig, TransformerConfig
from .layers import CausalTransformer, KVCache


Sampler = Callable[[torch.Tensor], torch.Tensor]   # logits (B, V) -> token ids (B,)


def greedy(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(-1)


class Backbone(nn.Module):
    """Interface. Subclasses set ``dim`` (decoder space), ``enc_dim`` (encoder
    embedding space ``D_0``) and ``vocab_size``."""

    dim: int
    enc_dim: int
    vocab_size: int
    trainable: bool = True

    # --- embeddings -------------------------------------------------------
    def encoder_embed(self, ids: torch.Tensor) -> torch.Tensor:      # X^(0)
        raise NotImplementedError

    def decoder_embed(self, ids: torch.Tensor) -> torch.Tensor:      # G^(1) inputs
        raise NotImplementedError

    def decoder_embed_scale(self) -> torch.Tensor | float:
        """Initial gain for the level-1 converter's output norm."""
        return 1.0

    # --- parallel (training / teacher forcing) ----------------------------
    def decode(self, embeds: torch.Tensor, memory=None) -> torch.Tensor:
        """(N, S, dim) window embeddings -> (N, S, dim) final hidden states. ``memory``: optional
        KV-level slots (photon.kvmem.MemorySlots) for backbones that support them."""
        raise NotImplementedError

    def kv_slots_for(self, latent: torch.Tensor):
        """Memory slots from the level-1 latent, or None (default: no KV memory)."""
        return None

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (..., V) float32 logits."""
        raise NotImplementedError

    # --- streaming (generation) ------------------------------------------
    def new_cache(self) -> Any:
        raise NotImplementedError

    def decode_step(self, embeds: torch.Tensor, cache: Any, memory=None) -> torch.Tensor:
        """Append (N, s, dim) to the cached window; return hidden (N, s, dim)."""
        raise NotImplementedError

    def cache_bytes(self, cache: Any) -> int:
        return 0

    @torch.no_grad()
    def generate_chunk(self, prefix: torch.Tensor, known: torch.Tensor, n_new: int,
                       sampler: Sampler = greedy) -> torch.Tensor:
        """Run one local window: ``[prefix; known tokens]`` then sample ``n_new`` tokens.

        prefix: (B, R, dim) converter output; known: (B, r) token ids already in the
        chunk (r may be 0). Returns (B, n_new) ids. The default implementation
        streams token by token through ``decode_step``; backends with their own
        engine (vLLM) override it.
        """
        B = prefix.shape[0]
        cache = self.new_cache()
        embeds = prefix
        if known.shape[1] > 0:
            embeds = torch.cat([prefix, self.decoder_embed(known).to(prefix.dtype)], dim=1)
        hidden = self.decode_step(embeds, cache)
        out = []
        for _ in range(n_new):
            nxt = sampler(self.logits(hidden[:, -1]))
            out.append(nxt)
            if len(out) == n_new:
                break
            hidden = self.decode_step(self.decoder_embed(nxt[:, None]).to(prefix.dtype), cache)
        return torch.stack(out, dim=1) if out else known.new_zeros(B, 0)


class LLMEncoder(nn.Module):
    """F^(L) realised by the frozen token decoder: the chunk latents A^(L) (width = backbone.dim)
    are fed as input embeddings, the LLM's final hidden state is the contextualised stream X^(L).

    Same contract as ``CausalTransformer``: ``forward(x, cache)`` appends to the backbone cache.
    A learned per-channel gain (initialised to the embedding RMS) scales the latents into the
    range the LLM expects at its input; ``out_norm`` RMS-normalises the output so downstream
    converters see a stable scale.
    """

    def __init__(self, backbone: "Backbone", n_layers: int = 0):
        super().__init__()
        from .layers import RMSNorm
        self.backbone = [backbone]                        # list: not a registered submodule
        self.n_layers = n_layers                          # 0 = whole model; N = first N pre-loop layers
        self.in_norm = RMSNorm(backbone.dim)
        scale = backbone.decoder_embed_scale()
        with torch.no_grad():
            if isinstance(scale, torch.Tensor):
                self.in_norm.weight.copy_(scale.float().reshape(-1))
            else:
                self.in_norm.weight.fill_(float(scale))
        self.out_norm = RMSNorm(backbone.dim)

    @property
    def cfg(self):
        return self

    class _History:
        """Cache for the partial-layer variant: no KV cache exists for a layer prefix, so the latent
        history is kept and re-run (O(n^2) over a short latent stream)."""

        def __init__(self):
            self.latents = None

        @property
        def seq_len(self):
            return 0 if self.latents is None else self.latents.shape[1]

        def num_bytes(self):
            return 0 if self.latents is None else self.latents.numel() * self.latents.element_size()

    def new_cache(self):
        return self._History() if self.n_layers > 0 else self.backbone[0].new_cache()

    def forward(self, x: torch.Tensor, cache=None) -> torch.Tensor:
        bb = self.backbone[0]
        emb = self.in_norm(x)
        if self.n_layers > 0:
            if cache is not None:
                cache.latents = emb if cache.latents is None else torch.cat([cache.latents, emb], 1)
                h = bb.pre_loop_hidden(cache.latents, self.n_layers)[:, -emb.shape[1]:]
            else:
                h = bb.pre_loop_hidden(emb, self.n_layers)
        else:
            h = bb.decode_step(emb, cache) if cache is not None else bb.decode(emb)
        return self.out_norm(h.float()).to(x.dtype)


class ScratchBackbone(Backbone):
    """Paper-style from-scratch token level: separate encoder / decoder embedders,
    a LLaMA-style local decoder and an untied LM head."""

    def __init__(self, cfg: PhotonConfig, token_decoder: TransformerConfig):
        super().__init__()
        assert token_decoder.dim == cfg.decoder_dim
        self.dim = cfg.decoder_dim
        self.enc_dim = cfg.dims[0]
        self.vocab_size = cfg.vocab_size
        self.enc_embed = nn.Embedding(cfg.vocab_size, cfg.dims[0])
        self.dec_embed = nn.Embedding(cfg.vocab_size, cfg.decoder_dim)
        self.decoder = CausalTransformer(token_decoder)
        self.head = nn.Linear(cfg.decoder_dim, cfg.vocab_size, bias=False)
        nn.init.normal_(self.enc_embed.weight, std=0.02)
        nn.init.normal_(self.dec_embed.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        if cfg.tie_scratch_embeddings:
            self.head.weight = self.dec_embed.weight

    def encoder_embed(self, ids):
        return self.enc_embed(ids)

    def decoder_embed(self, ids):
        return self.dec_embed(ids)

    def decoder_embed_scale(self):
        return self.dec_embed.weight.detach().float().pow(2).mean().sqrt().item()

    def decode(self, embeds, memory=None):
        return self.decoder(embeds)

    def logits(self, hidden):
        return self.head(hidden).float()

    def new_cache(self):
        return self.decoder.new_cache()

    def decode_step(self, embeds, cache, memory=None):
        return self.decoder(embeds, cache)

    def cache_bytes(self, cache: KVCache):
        return cache.num_bytes()
