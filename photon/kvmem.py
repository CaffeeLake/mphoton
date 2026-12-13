"""KV-level memory injection (mPHOTON addition, 12-13; design informed by kmizu/photon-plugin and
Altena-Works/Lux, re-implemented): the level-1 latent conditioning a token chunk is turned into
extra key/value slots that every attention layer of the frozen LLM can attend to, next to the
chunk's own tokens.

Why: a soft prefix at the embedding layer has to be *decoded* through 24 frozen layers before it
means anything to attention; a slot that already lives in a layer's K/V space is readable by the
frozen attention with no new pathway. Each slot carries a log-mass bias (``+log(16)``: "this slot
stands for 16 tokens") and a learned per-layer/per-head bias so the frozen heads can also learn to
*ignore* it; the LoRA, if present, adapts the queries.

Mechanism: a custom attention function is registered under the name ``"photon_kvmem"`` in
transformers' ``ALL_ATTENTION_FUNCTIONS``; when the model is run with that implementation, each
attention call reads the current memory slots for its layer from a context object set by the
caller (``with inject(...)``). Slots are projected from the latent by ``KVMemProjector``
(latent -> per-layer K and V for the n_kv heads), zero-initialised V so the untrained model is
unchanged. Loop layers share one projector per *physical* layer (same weights as the model).

Serving: not expressible in vLLM's paged attention without a kernel change; HF-only diagnostic
until it proves worth that work.
"""

from __future__ import annotations

import contextlib
import math
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

# Process-global, not thread-local: activation-checkpoint recomputation runs on the autograd engine's
# thread, where a thread-local set by the forward would be empty (and the recompute would then see a
# different graph than the original forward -> CheckpointError). One training process drives one model.
_state = type("S", (), {"slots": None})()


def current_slots():
    return getattr(_state, "slots", None)


class Capture:
    """Side channel filled by the attention function during one forward (training-time diagnostics /
    losses): per physical layer, the real token K/V means of each window and the attention mass the
    window's queries put on each memory slot."""

    def __init__(self):
        self.kv_mean: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}     # l -> (N, n_kv, hd) x2
        self.slot_mass: dict[int, torch.Tensor] = {}                        # l -> (N, H, Q, S)


def set_capture(cap: "Capture | None"):
    _state.capture = cap


def current_capture():
    return getattr(_state, "capture", None)


@contextlib.contextmanager
def inject(slots: "MemorySlots | None"):
    """Make ``slots`` visible to the attention function. With activation checkpointing the layer forward
    is *recomputed during backward*, i.e. after this block has exited; the slots therefore stay set
    after the block (``sticky``) until the next ``inject`` call or ``clear()`` replaces them. Each
    training step injects its own slots, so a stale set is never read by a different forward."""
    _state.slots = slots
    try:
        yield
    finally:
        pass                                   # sticky on purpose (see above)


def clear():
    _state.slots = None


class MemorySlots:
    """Lazy per-layer memory K/V: holds the latent (N, D) and the projector; ``get(l)`` computes layer l's
    K (N, n_kv, S, hd), V (N, n_kv, S, hd) and bias (n_heads, S) when the attention asks for them.

    Computing inside the attention call (rather than once up front) matters under activation
    checkpointing: the recompute pass then performs the same ops and saves the same tensors as the
    original forward. Results are not cached across layers of one pass (cheap: a small matmul).
    """

    def __init__(self, latent: torch.Tensor, projector: "KVMemProjector"):
        self.latent, self.proj = latent, projector
        self.n_layers = projector.n_layers

    def layer_of(self, module) -> int:
        return module.layer_idx            # loop passes reuse the module -> same physical layer

    def get(self, l: int):
        return self.proj.layer_kv(self.latent, l)


def photon_kvmem_attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
                           position_bias=None, sinks=None, **kwargs):
    """Eager attention + memory slots. Mirrors the model's eager path for the real tokens and appends
    the slot logits (no mask, no relative-position bias) before the softmax."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

    slots = current_slots()
    # only the token-mixing attentions carry memory; the depth-wise attn_res / message mixers (no layer_idx,
    # 3-D inputs) and anything else routed through the interface fall back to the plain eager path
    if slots is not None and (not hasattr(module, "layer_idx") or query.dim() != 4 or key.shape[1] != getattr(module, "num_key_value_heads", key.shape[1])):
        slots = None
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    logits = torch.matmul(query, k.transpose(2, 3)) * scaling
    if position_bias is not None:
        logits = logits + position_bias
    if attention_mask is not None:
        logits = logits + attention_mask
    extra = None
    if slots is not None:
        mk_, mv_, bias = slots.get(slots.layer_of(module))
        mk = repeat_kv(mk_.to(query.dtype), module.num_key_value_groups)                 # (N, H, S, hd)
        mv = repeat_kv(mv_.to(query.dtype), module.num_key_value_groups)
        if mk.shape[0] != query.shape[0]:                                               # broadcast over batch
            mk = mk.expand(query.shape[0], -1, -1, -1); mv = mv.expand(query.shape[0], -1, -1, -1)
        extra = torch.matmul(query, mk.transpose(2, 3)) * scaling                        # (N, H, Q, S)
        extra = extra + bias.to(extra.dtype)[None, :, None, :]
        logits = torch.cat([logits, extra], dim=-1)
    n_real = k.shape[2]
    if sinks is not None:
        combined = torch.cat([logits, sinks], dim=-1).float()
        w = F.softmax(combined, dim=-1)[..., :-1].to(query.dtype)
    else:
        w = F.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    w = F.dropout(w, p=dropout, training=module.training)
    out = torch.matmul(w[..., :n_real], v)
    if extra is not None:
        out = out + torch.matmul(w[..., n_real:], mv)
    cap = current_capture()
    if cap is not None and hasattr(module, "layer_idx") and query.dim() == 4:
        l = module.layer_idx
        if l not in cap.kv_mean:                       # first pass of a loop layer; (N, n_kv, hd) over the window's tokens
            cap.kv_mean[l] = (key.detach().float().mean(2), value.detach().float().mean(2))
        if extra is not None and l not in cap.slot_mass:
            cap.slot_mass[l] = w[..., n_real:].float()
    return out.transpose(1, 2).contiguous(), w


def register() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if "photon_kvmem" not in ALL_ATTENTION_FUNCTIONS.valid_keys():
        ALL_ATTENTION_FUNCTIONS["photon_kvmem"] = photon_kvmem_attention
    if "photon_kvmem" not in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
        # masks are looked up by implementation name as well, and the early-exit check reads the *global*
        # mapping (not the per-instance one `__setitem__` writes to): register there
        ALL_MASK_ATTENTION_FUNCTIONS._global_mapping["photon_kvmem"] = ALL_MASK_ATTENTION_FUNCTIONS["eager"]


class KVMemProjector(nn.Module):
    """latent (N, D) -> memory K/V for every physical layer: S slots per layer.

    K: a learned linear map from the latent (so the slot is addressable by the frozen queries);
    V: zero-initialised linear map (the untrained model is exactly the base model).
    bias: log(mass) + learned per-layer, per-head offset (init 0).
    """

    def __init__(self, d_latent: int, n_layers: int, n_kv_heads: int, n_heads: int, head_dim: int,
                 slots: int = 4, mass: float = 16.0, rank: int = 256):
        super().__init__()
        self.n_layers, self.n_kv, self.n_heads, self.hd, self.S = n_layers, n_kv_heads, n_heads, head_dim, slots
        self.down = nn.Linear(d_latent, rank, bias=False)
        self.k_up = nn.Linear(rank, n_layers * slots * n_kv_heads * head_dim, bias=True)
        self.v_up = nn.Linear(rank, n_layers * slots * n_kv_heads * head_dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02); nn.init.normal_(self.k_up.weight, std=0.02)
        nn.init.zeros_(self.v_up.weight)
        self.log_mass = math.log(mass)
        self.head_bias = nn.Parameter(torch.zeros(n_layers, n_heads, slots))

    def forward(self, latent: torch.Tensor) -> MemorySlots:
        return MemorySlots(latent, self)

    def layer_kv(self, latent: torch.Tensor, l: int):
        N = latent.shape[0]
        per = self.S * self.n_kv * self.hd
        h = self.down(latent.float())
        k = F.linear(h, self.k_up.weight[l * per:(l + 1) * per], self.k_up.bias[l * per:(l + 1) * per]).view(N, self.n_kv, self.S, self.hd)
        v = F.linear(h, self.v_up.weight[l * per:(l + 1) * per]).view(N, self.n_kv, self.S, self.hd)
        return k, v, self.log_mass + self.head_bias[l]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def anchor_loss(self, latent: torch.Tensor, cap: "Capture") -> torch.Tensor:
        """(a) pull the *first* slot of every layer towards the mean real K/V of the window's own chunk
        tokens (cosine distance), so the slot starts out as "the average key/value of a chunk", a thing
        frozen attention already reads. Lux showed this needs no training to be attended to; here it
        anchors the learned slots in the right subspace while the remaining slots stay free."""
        losses = []
        for l, (mk, mv) in cap.kv_mean.items():
            k, v, _ = self.layer_kv(latent, l)
            losses.append(1.0 - F.cosine_similarity(k[:, :, 0].float(), mk, dim=-1).mean())
            losses.append(1.0 - F.cosine_similarity(v[:, :, 0].float(), mv, dim=-1).mean())
        return torch.stack(losses).mean() if losses else latent.new_zeros(())


def ranking_loss(cap: "Capture", target: torch.Tensor, slot: int = 0) -> torch.Tensor:
    """(b) far-query ranking: given per-window attention mass on the memory slots (N, H, Q, S) and a
    (N,) 0/1 target saying which windows hold a latent that *contains* content the window needs
    (e.g. a retrieval-task answer chunk), maximise the slot mass on positive windows relative to
    negative ones: a logistic loss on (mass_pos - mass_neg) averaged over layers/heads/queries."""
    if not cap.slot_mass or target.sum() == 0 or (1 - target).sum() == 0:
        return target.new_zeros((), dtype=torch.float32)
    losses = []
    for l, m in cap.slot_mass.items():
        s = m[..., slot].mean((1, 2))                               # (N,): mass on the slot, mean over heads/queries
        pos, neg = s[target.bool()].mean(), s[~target.bool()].mean()
        losses.append(F.softplus(-(pos - neg) * 10.0))             # want pos > neg; scale so 0.1 mass gap ~ 1 nat
    return torch.stack(losses).mean()
