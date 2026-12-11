"""LLaMA-style building blocks with an explicit KV cache.

Used for the context encoders ``F^(l)``, the context decoders ``G^(l)`` for
``l >= 2`` and the scratch token decoder. Attention goes through
``F.scaled_dot_product_attention``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, device, dtype):
    """positions: (S,) int -> cos, sin of shape (S, head_dim)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = positions.float()[:, None] * inv[None, :]          # (S, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    # x: (B, H, S, hd); cos/sin: (S, hd)
    return x * cos[None, None] + rotate_half(x) * sin[None, None]


class KVCache:
    """Per-layer growing key/value tensors for one ``CausalTransformer``.

    ``keys[i]``/``values[i]`` have shape (B, n_kv, S, hd). ``seq_len`` is the
    number of positions already stored.
    """

    def __init__(self, n_layers: int):
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        return 0 if self.keys[0] is None else self.keys[0].shape[2]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.keys[layer] is None:
            self.keys[layer], self.values[layer] = k, v
        else:
            self.keys[layer] = torch.cat([self.keys[layer], k], dim=2)
            self.values[layer] = torch.cat([self.values[layer], v], dim=2)
        return self.keys[layer], self.values[layer]

    def num_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.keys + self.values if t is not None)

    @staticmethod
    def cat(caches: list["KVCache"]) -> "KVCache":
        """Concatenate caches of equal seq_len along the batch dimension."""
        out = KVCache(len(caches[0].keys))
        for i in range(len(out.keys)):
            if caches[0].keys[i] is not None:
                out.keys[i] = torch.cat([c.keys[i] for c in caches], 0)
                out.values[i] = torch.cat([c.values[i] for c in caches], 0)
        return out

    def split(self, sizes: list[int]) -> list["KVCache"]:
        outs = [KVCache(len(self.keys)) for _ in sizes]
        for i, (k, v) in enumerate(zip(self.keys, self.values)):
            if k is not None:
                for o, kk, vv in zip(outs, k.split(sizes, 0), v.split(sizes, 0)):
                    o.keys[i], o.values[i] = kk, vv
        return outs

    def select(self, index: torch.Tensor) -> "KVCache":
        """Reorder / subset the batch dimension (for beam-free batched decoding)."""
        out = KVCache(len(self.keys))
        for i, (k, v) in enumerate(zip(self.keys, self.values)):
            if k is not None:
                out.keys[i], out.values[i] = k[index], v[index]
        return out


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache: KVCache | None):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        past = 0
        if cache is not None:
            past = cache.seq_len
            k, v = cache.update(self.layer_idx, k, v)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                 dropout_p=self.dropout if self.training else 0.0)
        else:
            # queries at positions past..past+S-1 attend to keys 0..past+S-1
            kv_len = k.shape[2]
            qpos = torch.arange(past, past + S, device=x.device)[:, None]
            kpos = torch.arange(kv_len, device=x.device)[None, :]
            mask = kpos <= qpos                                   # (S, kv_len) bool
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                 dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CausalTransformer(nn.Module):
    """Pre-norm causal transformer over continuous inputs, (B, S, dim) -> (B, S, dim).

    With ``cache`` given, ``x`` is appended after the cached positions (streaming).
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.head_dim = cfg.dim // cfg.n_heads
        self.apply(self._init)
        for blk in self.layers:   # scaled init for the residual writers
            nn.init.normal_(blk.attn.o_proj.weight, std=0.02 / (2 * max(1, cfg.n_layers)) ** 0.5)
            nn.init.normal_(blk.ffn.down_proj.weight, std=0.02 / (2 * max(1, cfg.n_layers)) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layers)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        past = cache.seq_len if cache is not None else 0
        pos = torch.arange(past, past + S, device=x.device)
        cos, sin = rope_cos_sin(pos, self.head_dim, self.cfg.rope_theta, x.device, x.dtype)
        for blk in self.layers:
            x = blk(x, cos, sin, cache)
        return self.norm(x)
