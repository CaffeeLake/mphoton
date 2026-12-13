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
                 packed_experts: bool = True, use_triton: bool = True, encoder_layers: int = 0,
                 lora_rank: int = 0, lora_alpha: float | None = None,
                 kv_slots: int = 0, kv_rank: int = 256, kv_mass: float = 16.0, kv_latent_dim: int | None = None):
        """``encoder_layers`` > 0 makes ``encoder_embed`` return the hidden state after that many
        pre-loop LLM layers instead of the embedding (richer X^(0) for the hierarchy; costs a
        partial LLM pass over the full sequence at training and prefill time)."""
        super().__init__()
        self.encoder_layers = encoder_layers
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
        self.kv_slots = kv_slots
        self.kvmem = None
        if kv_slots > 0:
            from . import kvmem
            kvmem.register()
            tc = model.model.language_model.config
            tc._attn_implementation = "photon_kvmem"
            self.kvmem = kvmem.KVMemProjector(kv_latent_dim or tc.hidden_size, tc.num_hidden_layers,
                                              tc.num_key_value_heads, tc.num_attention_heads, tc.head_dim,
                                              slots=kv_slots, mass=kv_mass, rank=kv_rank).to(device)
            self.trainable = True
        self.lora_rank = lora_rank
        if lora_rank > 0:
            from .lora import attach_lora, lora_parameters
            n = attach_lora(model.model.language_model, rank=lora_rank, alpha=lora_alpha)
            for p in lora_parameters(model.model.language_model):
                p.requires_grad_(True)
            self.trainable = True          # state_dict of the backbone now carries trainable (LoRA) tensors
            self._lora_count = n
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

    def kv_slots_for(self, latent: torch.Tensor):
        """Memory slots for a batch of windows from their level-1 latent (N, D_1); None when off."""
        return self.kvmem(latent) if self.kvmem is not None else None

    def lora_tensors(self) -> dict:
        from .lora import lora_state_dict
        return lora_state_dict(self.text) if self.lora_rank > 0 else {}

    def load_lora(self, sd: dict) -> int:
        from .lora import load_lora_state_dict
        return load_lora_state_dict(self.text, sd)

    # -- embeddings ---------------------------------------------------------
    def encoder_embed(self, ids):
        with torch.no_grad():
            if self.encoder_layers > 0:
                return self.pre_loop_hidden(self.text.embed_tokens(ids), self.encoder_layers)
            return self.text.embed_tokens(ids)

    def pre_loop_hidden(self, inputs_embeds: torch.Tensor, n_layers: int) -> torch.Tensor:
        """Hidden state after the first ``n_layers`` (<= loop start, 6) decoder layers, no cache.

        Layers 0..5 run exactly once with full/sliding attention over the given sequence, so they
        form a clean prefix of the model (the loop restarts from layer 5's output). Returns the
        layer output stream; the parallel ``block_states`` stack is dropped, which is what makes
        this a *feature extractor* rather than a resumable prefix. Mirrors
        Inkling2LoopTextModel.forward's pre-loop section."""
        from transformers.masking_utils import (create_causal_mask, create_recurrent_attention_mask,
                                                create_sliding_window_causal_mask)
        from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance
        text = self.text
        assert 0 < n_layers <= text.config.loop_layer_index_start, n_layers
        x = inputs_embeds.to(self.model_dtype)
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        mk = {"config": text.config, "inputs_embeds": x, "attention_mask": None, "cache": None, "position_ids": position_ids}
        masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk),
                 "linear_attention": create_recurrent_attention_mask(**mk)}
        rel = {"full_attention": get_relative_distance(x, None, is_sliding=False),
               "sliding_attention": get_relative_distance(x, None, is_sliding=True)}
        hidden = x
        block_states = x.new_zeros(*x.shape[:-1], 0, x.shape[-1])
        for layer in text.layers[:n_layers]:
            new_hidden = layer(hidden, block_states, attention_mask=masks[layer.attention_type],
                               relative_distance=rel[layer.attention_type], conv_mask=masks["linear_attention"],
                               cache=None, position_ids=position_ids)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_hidden
        return hidden

    def decoder_embed(self, ids):
        with torch.no_grad():
            return self.text.embed_tokens(ids)

    def decoder_embed_scale(self):
        return self.text.embed_tokens.embed_norm.weight.detach().float().cpu()

    # -- parallel -----------------------------------------------------------
    def decode(self, embeds, memory=None):
        # checkpointing only engages in train mode; dropout is 0 in this config
        from . import kvmem
        was_training = self.text.training
        if self.checkpointing and torch.is_grad_enabled():
            self.text.train()
        try:
            with kvmem.inject(memory):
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

    def decode_step(self, embeds, cache, memory=None):
        from . import kvmem
        with kvmem.inject(memory):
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
