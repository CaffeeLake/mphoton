"""Frozen Inkling-2-Mini (transformers, bf16) as the PHOTON token level G^(1).

Used for training (gradients flow *through* the frozen LLM into the converter)
and for exact-logit checks. The LLM is treated as an opaque
``inputs_embeds -> hidden`` function; see HANDOVER.md for why it must not be
sliced (no residual stream, 3-pass loop over layers 6-17).

Embeddings: ``text.embed_tokens`` already applies ``embed_norm``; the converter
output is normalised with the same gain so prefix vectors live where token
embeddings live.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import Backbone


class InklingHFBackbone(Backbone):
    trainable = False

    def __init__(self, model_id: str = "../Inkling-2-Mini-Uncensored-V1", device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, experts_implementation: str | None = None,
                 activation_checkpointing: bool = True, drop_vision: bool = True,
                 packed_experts: bool = True, use_triton: bool = True):
        super().__init__()
        from transformers import AutoModelForImageTextToText

        if packed_experts:
            from .inkling_jit import attach_jit_experts, install_packed_loading
            install_packed_loading()
        kw = {}
        if experts_implementation is not None:
            kw["experts_implementation"] = experts_implementation
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map=device, **kw)
        if drop_vision and hasattr(model.model, "vision_tower"):
            model.model.vision_tower = None
        if packed_experts:
            n = attach_jit_experts(model.model.language_model, use_triton=use_triton)
            assert n == model.model.language_model.config.num_hidden_layers, n
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.lm = model
        self.text = model.model.language_model
        self.lm_head = model.lm_head
        self.softcap = model.logit_softcap
        self.dim = self.text.config.hidden_size
        self.enc_dim = self.dim
        self.vocab_size = self.lm_head.out_features
        self.model_dtype = dtype
        self.checkpointing = activation_checkpointing
        if activation_checkpointing:
            self.text.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})

    # -- embeddings ---------------------------------------------------------
    def encoder_embed(self, ids):
        with torch.no_grad():
            return self.text.embed_tokens(ids)

    def decoder_embed(self, ids):
        with torch.no_grad():
            return self.text.embed_tokens(ids)

    def decoder_embed_scale(self):
        return self.text.embed_tokens.embed_norm.weight.detach().float().cpu()

    # -- parallel -----------------------------------------------------------
    def decode(self, embeds):
        # checkpointing only engages in train mode; dropout is 0 in this config
        was_training = self.text.training
        if self.checkpointing and torch.is_grad_enabled():
            self.text.train()
        try:
            out = self.text(inputs_embeds=embeds.to(self.model_dtype), use_cache=False)
        finally:
            self.text.train(was_training)
        return out.last_hidden_state

    def logits(self, hidden):
        return self.softcap(self.lm_head(hidden.to(self.model_dtype)).float())

    # -- streaming ----------------------------------------------------------
    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.text.config)

    def decode_step(self, embeds, cache):
        out = self.text(inputs_embeds=embeds.to(self.model_dtype), cache=cache, use_cache=True)
        return out.last_hidden_state

    def cache_bytes(self, cache):
        if cache is None:
            return 0
        total = 0
        for layer in cache.layers:
            for name in ("keys", "values"):
                t = getattr(layer, name, None)
                if isinstance(t, torch.Tensor):
                    total += t.numel() * t.element_size()
            conv = getattr(layer, "conv_states", None)
            if isinstance(conv, dict):
                conv = list(conv.values())
            if isinstance(conv, (list, tuple)):
                total += sum(c.numel() * c.element_size() for c in conv if isinstance(c, torch.Tensor))
            elif isinstance(conv, torch.Tensor):
                total += conv.numel() * conv.element_size()
        return total
