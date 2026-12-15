"""PhotonModel: hierarchical encoder, top-down decoders, training loss and the
two decoding schedules (HierGen / RecGen).

Index conventions (0-based in code, 1-based in the paper):
  level l in 1..L; ``self.chunkers[l-1]`` = C^(l), ``self.encoders[l-1]`` = F^(l),
  ``self.converters[l-1]`` = U^(l), ``self.decoders[l-2]`` = G^(l) for l >= 2,
  ``self.start[l-1]`` = learned start latent X^(l)_0 (width D_l).

Streams: ``A[l]`` chunker outputs (inputs of F^(l)), ``X[l]`` encoder outputs,
``Xhat[l]`` top-down reconstructions, all of shape (B, M_l, D_l). ``A[0]`` is
not used; the token level consumes embeddings directly.

Decoder convention ("post-hoc reconstruction", see README): G^(l) consumes
``[U^(l)(cond_g); A^(l-1)_{units of chunk g}]`` and its output at the position
of unit s is ``Xhat^(l-1)_s``, the reconstruction of ``X^(l-1)_s``. Chunk s+1 of
level l-1 is then conditioned on ``Xhat^(l-1)_s`` (eq. 6 with g-1 = s). At the
token level the backbone is a shifted LM over ``[U^(1)(Xhat^(1)_{s-1}); tokens
of chunk s]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Backbone, LLMEncoder, Sampler, greedy
from .config import PhotonConfig
from .layers import CausalTransformer, KVCache
from .modules import Chunker, Converter


@dataclass
class PhotonOutput:
    loss: torch.Tensor
    token_loss: torch.Tensor
    rec_loss: torch.Tensor
    rec_per_level: dict[int, torch.Tensor]
    logits: torch.Tensor | None = None
    mem_loss: torch.Tensor | None = None
    mem_per_lag: dict[int, torch.Tensor] = field(default_factory=dict)
    cf_loss: torch.Tensor | None = None
    kl_loss: torch.Tensor | None = None
    anchor_loss: torch.Tensor | None = None
    rank_loss: torch.Tensor | None = None


@dataclass
class GenState:
    """Everything that persists between generated chunks (batch in lockstep)."""

    mode: str                                   # "rec" | "hier"
    B: int
    enc_caches: dict[int, KVCache]              # F^(l) caches; l = L always, all l in hier mode
    dec_caches: dict[int, KVCache]              # G^(l) caches for the open chunk, l >= 2
    latest_xhat: dict[int, torch.Tensor]        # Xhat^(l)_s most recent, l = 1..L-1 (B, D_l)
    latest_x_top: torch.Tensor                  # X^(L)_g (B, D_L)
    pending_xhat: dict[int, list[torch.Tensor]] # Xhat^(l) units in the open level-(l+1) chunk
    pending_x: dict[int, list[torch.Tensor]]    # X^(l) units in the open level-(l+1) chunk (hier)
    n_units: dict[int, int]                     # units pushed so far at each level (1..L)
    tokens_in_chunk: list[torch.Tensor] = field(default_factory=list)   # open token chunk, (B,) each
    tok_cache: Any = None                       # backbone cache of the open token chunk
    tok_memory: Any = None                      # KV-level memory slots of the open token chunk (kvmem)
    generated: int = 0

    def cache_bytes(self, model: "PhotonModel") -> dict[str, int]:
        def nbytes(l, c):
            return c.num_bytes() if hasattr(c, "num_bytes") else model.backbone.cache_bytes(c)
        enc = sum(nbytes(l, c) for l, c in self.enc_caches.items())
        dec = sum(c.num_bytes() for c in self.dec_caches.values())
        return {"encoder": enc, "decoder": dec}


class PhotonModel(nn.Module):
    def __init__(self, cfg: PhotonConfig, backbone: Backbone):
        super().__init__()
        cfg.validate()
        assert backbone.enc_dim == cfg.dims[0], (backbone.enc_dim, cfg.dims[0])
        self.cfg = cfg
        self.backbone = backbone
        L = cfg.num_levels
        C, R, D = cfg.chunk_sizes, cfg.prefix_lens, cfg.dims
        self.chunkers = nn.ModuleList(Chunker(C[l], D[l], D[l + 1]) for l in range(L))
        encs = [CausalTransformer(cfg.encoder[l]) for l in range(L)]
        if getattr(cfg, "llm_encoder", False):
            lvl = getattr(cfg, "llm_encoder_level", 0) or L
            assert D[lvl] == backbone.dim, f"llm_encoder needs dims[{lvl}] == backbone.dim ({D[lvl]} vs {backbone.dim})"
            encs[lvl - 1] = LLMEncoder(backbone, n_layers=getattr(cfg, "llm_encoder_layers", 0))
        self.encoders = nn.ModuleList(encs)
        # U^(1) writes into the token-decoder space; U^(l>=2) into the level-(l-1) latent space
        convs = [Converter(D[1], backbone.dim, R[0], norm_init=backbone.decoder_embed_scale())]
        convs += [Converter(D[l + 1], D[l], R[l]) for l in range(1, L)]
        self.converters = nn.ModuleList(convs)
        self.decoders = nn.ModuleList(CausalTransformer(cfg.decoder[l - 1]) for l in range(1, L))
        self.start = nn.ParameterList(nn.Parameter(torch.zeros(D[l + 1])) for l in range(L))
        for p in self.start:
            nn.init.normal_(p, std=0.02)
        self.prefix_blend: float = 1.0          # anneal_prefix: weight of the converter output (training only)
        self.mem_heads = nn.ModuleDict({str(k): nn.Linear(D[1], D[1], bias=True) for k in cfg.mem_lags})
        for h in self.mem_heads.values():
            nn.init.normal_(h.weight, std=0.02); nn.init.zeros_(h.bias)

    # ------------------------------------------------------------------ utils
    @property
    def L(self) -> int:
        return self.cfg.num_levels

    def C(self, l: int) -> int:
        return self.cfg.chunk_sizes[l - 1]

    def R(self, l: int) -> int:
        return self.cfg.prefix_lens[l - 1]

    def chunker(self, l: int) -> Chunker:
        return self.chunkers[l - 1]

    def encoder(self, l: int) -> CausalTransformer:
        return self.encoders[l - 1]

    def converter(self, l: int) -> Converter:
        return self.converters[l - 1]

    def decoder(self, l: int) -> CausalTransformer:
        assert l >= 2
        return self.decoders[l - 2]

    def start_latent(self, l: int, B: int) -> torch.Tensor:
        return self.start[l - 1].unsqueeze(0).expand(B, -1)

    def trainable_parameters(self):
        for n, p in self.named_parameters():
            if p.requires_grad:
                yield p

    # ----------------------------------------------------- parallel primitives
    def encode(self, emb0: torch.Tensor, caches: dict[int, KVCache] | None = None):
        """Bottom-up over complete chunks.

        emb0: (B, T0, D_0) encoder-side token embeddings with T0 a multiple of C_1.
        Returns A, X: dicts level -> (B, M_l, D_l) for the complete units of
        each level (M_l = floor(M_{l-1} / C_l)). Only complete chunks are
        encoded; the remainder is left to the streaming path.
        """
        A, X = {}, {}
        prev = emb0
        for l in range(1, self.L + 1):
            B, M_prev, D = prev.shape
            M = M_prev // self.C(l)
            a = self.chunker(l)(prev[:, : M * self.C(l)].reshape(B, M, self.C(l), D))
            cache = caches.get(l) if caches is not None else None
            x = self.encoder(l)(a, cache) if M > 0 else a
            A[l], X[l] = a, x
            prev = x
        return A, X

    def decode_level(self, l: int, cond: torch.Tensor, units: torch.Tensor) -> torch.Tensor:
        """Chunk-parallel G^(l), l >= 2.

        cond: (B, M_l, D_l) conditioning latent per chunk (X^(l)_{g-1} or Xhat);
        units: (B, M_l * C_l, D_{l-1}) inputs A^(l-1). Returns Xhat^(l-1) of the
        same shape as ``units``.
        """
        B, M, _ = cond.shape
        C, R = self.C(l), self.R(l)
        prefix = self.converter(l)(cond)                                   # (B, M, R, D_{l-1})
        inp = torch.cat([prefix, units.view(B, M, C, -1)], dim=2)           # (B, M, R+C, D)
        out = self.decoder(l)(inp.view(B * M, R + C, -1))
        return out[:, R:, :].reshape(B, M * C, -1)

    def shifted_cond(self, l: int, stream: torch.Tensor) -> torch.Tensor:
        """[X_0 (start latent), X_1, ..., X_{M-1}] from stream (B, M, D_l)."""
        B = stream.shape[0]
        return torch.cat([self.start_latent(l, B).unsqueeze(1).to(stream.dtype), stream[:, :-1]], dim=1)

    def token_windows(self, cond1: torch.Tensor, emb_dec: torch.Tensor) -> torch.Tensor:
        """Build the level-1 local windows [U^(1)(cond); tokens].

        cond1: (B, M_1, D_1); emb_dec: (B, M_1 * C_1, dim). Returns (B*M_1, R_1+C_1, dim).
        """
        B, M, _ = cond1.shape
        C, R = self.C(1), self.R(1)
        prefix = self.converter(1)(cond1).to(emb_dec.dtype)                 # (B, M, R, dim)
        inp = torch.cat([prefix, emb_dec.view(B, M, C, -1)], dim=2)
        return inp.view(B * M, R + C, -1)

    # --------------------------------------------------------------- training
    def forward(self, input_ids: torch.Tensor, return_logits: bool = False,
                window_fraction: float = 1.0, generator: torch.Generator | None = None,
                loss_mask: torch.Tensor | None = None, teacher: tuple[torch.Tensor, torch.Tensor] | None = None,
                needs_far: torch.Tensor | None = None) -> PhotonOutput:
        """Teacher-forced forward over (B, T) tokens, T a multiple of prod(C).

        Every token is predicted from the hierarchy (the first token of each
        chunk from the converter prefix; the first token of the sequence from
        the start latents; the loss includes them all).

        ``loss_mask`` (B, T) bool/0-1 selects the tokens that count in the token
        loss (e.g. assistant turns of a chat). The hierarchy still encodes every
        token. With ``window_fraction < 1`` windows without any masked-in token
        are never sampled.

        ``teacher`` = (top-k token ids (B, T, k), their log-probs (B, T, k)) of the full-context vanilla
        model for the same tokens, used by the KL term when ``cfg.kl_weight > 0``.

        ``needs_far`` (B,) 0/1: sequences whose supervised tokens depend on far context (retrieval
        records); used by the KV-slot ranking loss as positives.

        ``window_fraction < 1`` runs the token decoder on a random subset of the
        level-1 windows only (the hierarchy above is still computed for the
        whole sequence). This trades token-loss coverage for throughput when
        the token decoder is an expensive frozen LLM; ``return_logits`` then
        requires ``window_fraction == 1``.
        """
        cfg = self.cfg
        B, T = input_ids.shape
        assert T % cfg.meta_context == 0, f"T={T} must be a multiple of {cfg.meta_context}"
        emb0 = self.backbone.encoder_embed(input_ids)
        A, X = self.encode(emb0)

        # top-down
        Xhat: dict[int, torch.Tensor] = {}
        rec: dict[int, torch.Tensor] = {}
        for l in range(self.L, 1, -1):
            cond = self.shifted_cond(l, X[l] if l == self.L else Xhat[l])
            Xhat[l - 1] = self.decode_level(l, cond, A[l - 1])
            if l in cfg.rec_levels:
                target = X[l - 1]
                rec[l] = (1.0 - F.cosine_similarity(Xhat[l - 1].float(), target.float(), dim=-1)).mean()

        cond1 = self.shifted_cond(1, Xhat[1] if self.L > 1 else X[1])
        emb_dec = self.backbone.decoder_embed(input_ids)
        R1, C1 = self.R(1), self.C(1)
        raw_mode = getattr(cfg, "raw_prefix", False)
        anneal = getattr(cfg, "anneal_prefix", False) and self.training and self.prefix_blend < 1.0
        if raw_mode or anneal:
            assert R1 == C1, "raw_prefix / anneal_prefix need R_1 == C_1"
            prev = emb_dec.view(B, -1, C1, emb_dec.shape[-1])
            raw = torch.cat([torch.zeros_like(prev[:, :1]), prev[:, :-1]], dim=1)         # (B, M1, C1, dim)
            if raw_mode:
                prefix = raw
                rec = {}                                                                 # hierarchy unused
            else:
                conv = self.converter(1)(cond1).to(raw.dtype)                            # (B, M1, R1, dim)
                lam = self.prefix_blend
                prefix = (1.0 - lam) * raw + lam * conv
            windows = torch.cat([prefix, prev], dim=2).view(B * prev.shape[1], 2 * C1, -1)
        mem: dict[int, torch.Tensor] = {}
        if self.mem_heads and cfg.beta > 0:
            # cond1[:, s] conditions chunk s and is derived from chunks < s; it must recall A^(1)_{s-k}
            for k_str, head in self.mem_heads.items():
                k = int(k_str)
                if cond1.shape[1] > k:
                    pred = head(cond1[:, k:].float())
                    target = A[1][:, :-k].float().detach()
                    mem[k] = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
        if not (raw_mode or anneal):
            windows = self.token_windows(cond1, emb_dec)                    # (B*M1, R1+C1, dim)
        n_win_all = windows.shape[0]
        targets = input_ids.reshape(-1, C1)                                 # (B*M1, C1)
        mask = None if loss_mask is None else loss_mask.to(torch.bool).view(-1, C1)
        keep = None
        if window_fraction < 1.0:
            assert not return_logits
            eligible = torch.arange(n_win_all, device="cpu") if mask is None else mask.any(1).nonzero().flatten().cpu()
            n_keep = max(1, min(len(eligible), int(round(n_win_all * window_fraction))))
            perm = torch.randperm(len(eligible), generator=generator)[:n_keep]
            keep = eligible[perm].to(windows.device)
            windows, targets = windows[keep], targets[keep]
            if mask is not None:
                mask = mask[keep]
        # --- counterfactual negatives: same token windows, wrong latent (another sequence's cond1) ---
        cf = getattr(cfg, "cf_gamma", 0.0) > 0 and self.training and not raw_mode and B > 1
        n_true = windows.shape[0]
        if cf:
            cf_cond = cond1.roll(1, dims=0)                                 # latents of the previous sequence
            cf_windows = self.token_windows(cf_cond, emb_dec)
            if keep is not None:
                cf_windows = cf_windows[keep]
            windows = torch.cat([windows, cf_windows], 0)
        memory = None
        if getattr(cfg, "kv_slots", 0) > 0 and not raw_mode:
            lat = cond1.reshape(-1, cond1.shape[-1])                         # (B*M1, D_1), window order
            if keep is not None:
                lat = lat[keep]
            if cf:
                lat_cf = cf_cond.reshape(-1, cf_cond.shape[-1])
                if keep is not None:
                    lat_cf = lat_cf[keep]
                lat = torch.cat([lat, lat_cf], 0)
            memory = self.backbone.kv_slots_for(lat)
        cap = None
        if memory is not None and self.training and (getattr(cfg, "kv_anchor", 0.0) > 0 or getattr(cfg, "kv_rank_weight", 0.0) > 0):
            from . import kvmem
            cap = kvmem.Capture(); kvmem.set_capture(cap)
        try:
            hidden = self.backbone.decode(windows, memory=memory)
        finally:
            if cap is not None:
                from . import kvmem
                kvmem.set_capture(None)
        pred = hidden[:, R1 - 1: R1 + C1 - 1, :]                            # predicts the C1 chunk tokens
        logits = self.backbone.logits(pred)                                 # (N[+N], C1, V) fp32
        V = logits.shape[-1]
        per_tok = F.cross_entropy(logits.reshape(-1, V), targets.repeat(2 if cf else 1, 1).reshape(-1),
                                  reduction="none").view(-1, C1)
        per_true = per_tok[:n_true]
        w = torch.ones(C1, device=per_tok.device)
        if getattr(cfg, "pos_weight", 0.0) > 0:
            w = w + cfg.pos_weight * torch.exp(-torch.arange(C1, device=w.device).float() / cfg.pos_tau)
        m = torch.ones_like(per_true) if mask is None else mask.float()
        mw = m * w
        token_loss = (per_true * mw).sum() / mw.sum().clamp_min(1.0)
        cf_loss = logits.new_zeros(())
        if cf:
            gap = per_tok[n_true:] - per_true.detach()                      # wrong-latent CE minus true CE
            cf_loss = (F.relu(cfg.cf_margin - gap) * mw).sum() / mw.sum().clamp_min(1.0)
        kl_loss = logits.new_zeros(())
        if teacher is not None and getattr(cfg, "kl_weight", 0.0) > 0:
            t_ids, t_lp = teacher                                           # (B, T, k)
            t_ids = t_ids.reshape(-1, C1, t_ids.shape[-1]); t_lp = t_lp.reshape(-1, C1, t_lp.shape[-1])
            if keep is not None:
                t_ids, t_lp = t_ids[keep], t_lp[keep]
            s_lp = torch.log_softmax(logits[:n_true].float(), -1).gather(-1, t_ids.long())   # (N, C1, k)
            t_p = t_lp.float().exp()
            kl_tok = (t_p * (t_lp.float() - s_lp)).sum(-1)                  # KL over the teacher's top-k support
            kl_loss = (kl_tok * mw).sum() / mw.sum().clamp_min(1.0)
        anchor_loss = logits.new_zeros(()); rank_loss = logits.new_zeros(())
        if cap is not None:
            from . import kvmem
            # the capture holds all windows incl. counterfactual copies; use the true ones only
            if getattr(cfg, "kv_anchor", 0.0) > 0 and cap.kv_mean:
                cap_true = kvmem.Capture()
                cap_true.kv_mean = {l: (mk[:n_true], mv[:n_true]) for l, (mk, mv) in cap.kv_mean.items()}
                anchor_loss = self.backbone.kvmem.anchor_loss(lat[:n_true], cap_true)
            if getattr(cfg, "kv_rank_weight", 0.0) > 0 and cap.slot_mass and needs_far is not None:
                M1 = T // C1
                win_target = needs_far.to(windows.device).float()[:, None].expand(B, M1).reshape(-1)
                if keep is not None:
                    win_target = win_target[keep]
                if mask is not None:                       # only windows with supervised tokens count as positives
                    win_target = win_target * mask.any(1).float()
                cap.slot_mass = {l: m[:n_true] for l, m in cap.slot_mass.items()}
                rank_loss = kvmem.ranking_loss(cap, win_target)
        if return_logits:
            logits = logits[:n_true].view(B, T, -1)
        rec_loss = sum(rec.values()) if rec else logits.new_zeros(())
        mem_loss = (sum(mem.values()) / len(mem)) if mem else logits.new_zeros(())
        loss = (token_loss + cfg.alpha * rec_loss + cfg.beta * mem_loss
                + getattr(cfg, "cf_gamma", 0.0) * cf_loss + getattr(cfg, "kl_weight", 0.0) * kl_loss
                + getattr(cfg, "kv_anchor", 0.0) * anchor_loss + getattr(cfg, "kv_rank_weight", 0.0) * rank_loss)
        return PhotonOutput(loss=loss, token_loss=token_loss, rec_loss=rec_loss, rec_per_level=rec,
                            logits=logits if return_logits else None, mem_loss=mem_loss, mem_per_lag=mem,
                            cf_loss=cf_loss, kl_loss=kl_loss, anchor_loss=anchor_loss, rank_loss=rank_loss)

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor, mode: str = "rec",
                token_level: bool = True) -> tuple[GenState, torch.Tensor | None]:
        """Hierarchical prefill. Returns the state and logits (B, V) for the next token.

        With ``token_level=False`` the backbone is not touched (the remaining
        prompt tokens are left in ``state.tokens_in_chunk`` for ``generate``).
        """
        assert mode in ("rec", "hier")
        cfg, L = self.cfg, self.L
        B, P = prompt_ids.shape
        dev = prompt_ids.device
        # ---- bottom-up over complete chunks, caches kept where needed
        caches = {l: self.encoder(l).new_cache() for l in range(1, L + 1)}
        emb0 = self.backbone.encoder_embed(prompt_ids)
        n = {0: P}
        for l in range(1, L + 1):
            n[l] = n[l - 1] // self.C(l)
        A, X = self.encode(emb0[:, : n[1] * self.C(1)], caches)
        # units A^(l) that exist (complete) per level: n[l]; the first n[l+1]*C_{l+1} are
        # inside complete level-(l+1) chunks, the rest are in the open chunk.
        state = GenState(mode=mode, B=B,
                         enc_caches={l: caches[l] for l in range(1, L + 1)} if mode == "hier" else {L: caches[L]},
                         dec_caches={}, latest_xhat={}, latest_x_top=None,
                         pending_xhat={l: [] for l in range(1, L)}, pending_x={l: [] for l in range(1, L)},
                         n_units={l: n[l] for l in range(1, L + 1)})
        state.latest_x_top = X[L][:, -1] if n[L] > 0 else self.start_latent(L, B).to(emb0.dtype)

        # ---- top-down: complete chunks in parallel, open chunk streamed
        Xhat: dict[int, torch.Tensor] = {}
        for l in range(L, 1, -1):
            full = n[l]                       # complete level-l chunks
            r = n[l - 1] - full * self.C(l)   # level-(l-1) units in the open level-l chunk
            if full > 0:
                stream = X[l] if l == L else Xhat[l][:, : full]
                cond = self.shifted_cond(l, stream)
                xh_full = self.decode_level(l, cond, A[l - 1][:, : full * self.C(l)])
            else:
                xh_full = A[l - 1][:, :0]
            # open chunk: prime G^(l) with the prefix, then stream the r units
            cond_open = state.latest_x_top if l == L else (
                state.latest_xhat[l] if l in state.latest_xhat else self.start_latent(l, B).to(emb0.dtype))
            self._start_chunk(state, l, cond_open)
            xh_open = []
            for u in range(r):
                a = A[l - 1][:, full * self.C(l) + u]
                xh = self.decoder(l)(a.unsqueeze(1), state.dec_caches[l])[:, 0]
                xh_open.append(xh)
                state.pending_xhat[l - 1].append(xh)
                if mode == "hier":
                    state.pending_x[l - 1].append(X[l - 1][:, full * self.C(l) + u])
            xh_all = torch.cat([xh_full] + ([torch.stack(xh_open, 1)] if xh_open else []), dim=1)
            Xhat[l - 1] = xh_all
            if n[l - 1] > 0:
                state.latest_xhat[l - 1] = xh_all[:, -1]
        # ---- token level: open chunk = remaining prompt tokens
        r1 = P - n[1] * self.C(1)
        known = prompt_ids[:, P - r1:]
        cond1 = state.latest_xhat.get(1, None)
        if cond1 is None:
            cond1 = (X[1][:, -1] if (L == 1 and n[1] > 0) else self.start_latent(1, B).to(emb0.dtype))
        if self.L > 1 and 1 not in state.latest_xhat:
            state.latest_xhat[1] = cond1                                    # start latent
        state.tokens_in_chunk = [known[:, i] for i in range(known.shape[1])]
        if not token_level:
            return state, None
        prefix = self.converter(1)(cond1.unsqueeze(1))[:, 0]               # (B, R1, dim)
        logits = self._start_token_chunk(state, prefix, known)
        return state, logits

    def _start_chunk(self, state: GenState, l: int, cond: torch.Tensor) -> None:
        """Open a new level-l chunk (l >= 2): fresh G^(l) cache primed with U^(l)(cond)."""
        prefix = self.converter(l)(cond.unsqueeze(1))[:, 0]                 # (B, R_l, D_{l-1})
        cache = self.decoder(l).new_cache()
        self.decoder(l)(prefix, cache)
        state.dec_caches[l] = cache

    def _start_token_chunk(self, state: GenState, prefix: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """Open a token chunk on the backbone; returns logits for the next token."""
        assert hasattr(self.backbone, "logits"), "token-level stepping needs a backbone with logits(); use chunked=True"
        cache = self.backbone.new_cache()
        emb = prefix
        if known.shape[1] > 0:
            emb = torch.cat([prefix, self.backbone.decoder_embed(known).to(prefix.dtype)], dim=1)
        state.tok_memory = self.backbone.kv_slots_for(self._cond1(state)) if getattr(self.cfg, "kv_slots", 0) > 0 else None
        hidden = self.backbone.decode_step(emb, cache, memory=state.tok_memory)
        state.tok_cache = cache
        state.tokens_in_chunk = [known[:, i] for i in range(known.shape[1])]
        return self.backbone.logits(hidden[:, -1])

    def _push_unit(self, state: GenState, l: int, a: torch.Tensor) -> None:
        """A completed level-l unit A^(l)_s = C^(l)(...) arrives; propagate upward."""
        state.n_units[l] += 1
        if l == self.L:
            x = self.encoder(l)(a.unsqueeze(1), state.enc_caches[l])[:, 0]
            state.latest_x_top = x
            return
        # reconstruction by the decoder above
        xh = self.decoder(l + 1)(a.unsqueeze(1), state.dec_caches[l + 1])[:, 0]
        state.latest_xhat[l] = xh
        state.pending_xhat[l].append(xh)
        if state.mode == "hier":
            x = self.encoder(l)(a.unsqueeze(1), state.enc_caches[l])[:, 0]
            state.pending_x[l].append(x)
        if len(state.pending_xhat[l]) == self.C(l + 1):
            src = state.pending_x[l] if state.mode == "hier" else state.pending_xhat[l]
            a_up = self.chunker(l + 1)(torch.stack(src, dim=1))             # (B, D_{l+1})
            state.pending_xhat[l].clear()
            state.pending_x[l].clear()
            self._push_unit(state, l + 1, a_up)
            cond = state.latest_x_top if l + 1 == self.L else state.latest_xhat[l + 1]
            self._start_chunk(state, l + 1, cond)

    @torch.no_grad()
    def step(self, state: GenState, token: torch.Tensor) -> torch.Tensor:
        """Consume one token (B,) per sequence; return logits (B, V) for the next one."""
        state.tokens_in_chunk.append(token)
        state.generated += 1
        if len(state.tokens_in_chunk) < self.C(1):
            hidden = self.backbone.decode_step(self.backbone.decoder_embed(token[:, None]), state.tok_cache,
                                               memory=state.tok_memory)
            return self.backbone.logits(hidden[:, -1])
        return self._close_token_chunk(state)

    def _chunk_ids(self, state: GenState) -> torch.Tensor:
        """The open chunk's token ids as one (B, n) tensor on the model device. The list may hold CPU
        tensors (the engine keeps generated ids on the host so that appending a token never synchronises
        with the GPU); they are moved in one copy here, at chunk close."""
        toks = state.tokens_in_chunk
        dev = self.start[0].device
        if all(t.device == toks[0].device for t in toks):
            return torch.stack(toks, dim=1).to(dev)
        return torch.stack([t.to(dev) for t in toks], dim=1)

    def _close_token_chunk(self, state: GenState) -> torch.Tensor:
        ids = self._chunk_ids(state)                                        # (B, C1)
        a = self.chunker(1)(self.backbone.encoder_embed(ids))               # (B, D_1)
        self._push_unit(state, 1, a)
        cond1 = self._cond1(state)
        prefix = self.converter(1)(cond1.unsqueeze(1))[:, 0]
        return self._start_token_chunk(state, prefix, ids[:, :0])

    def _cond1(self, state: GenState) -> torch.Tensor:
        """Latent conditioning the next token chunk: Xhat^(1)_s, or X^(1)_s when L == 1."""
        return state.latest_xhat[1] if self.L > 1 else state.latest_x_top

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, mode: str = "rec",
                 sampler: Sampler = greedy, eos_id: int | None = None,
                 chunked: bool = True) -> torch.Tensor:
        """Generate (B, <= max_new_tokens) ids.

        ``chunked=True`` lets the backbone produce a whole token chunk per call
        (``Backbone.generate_chunk``), which is how the vLLM backend works;
        ``chunked=False`` uses ``step`` token by token (identical result for the
        torch backends).
        """
        B = prompt_ids.shape[0]
        out: list[torch.Tensor] = []
        finished = torch.zeros(B, dtype=torch.bool, device=prompt_ids.device)
        if not chunked:
            state, logits = self.prefill(prompt_ids, mode)
            for _ in range(max_new_tokens):
                nxt = sampler(logits)
                out.append(nxt)
                if eos_id is not None:
                    finished |= nxt == eos_id
                    if bool(finished.all()):
                        break
                logits = self.step(state, nxt)
            return torch.stack(out, dim=1)
        # chunk-level driving
        state, _ = self.prefill(prompt_ids, mode, token_level=False)
        known = torch.stack(state.tokens_in_chunk, 1) if state.tokens_in_chunk else prompt_ids[:, :0]
        cond1 = self._cond1(state)
        remaining = max_new_tokens
        while remaining > 0:
            n_new = min(self.C(1) - known.shape[1], remaining)
            prefix = self.converter(1)(cond1.unsqueeze(1))[:, 0]
            new = self.backbone.generate_chunk(prefix, known, n_new, sampler)
            out.append(new)
            remaining -= n_new
            if eos_id is not None:
                finished |= (new == eos_id).any(dim=1)
                if bool(finished.all()):
                    break
            if known.shape[1] + n_new < self.C(1):
                break                                                       # ran out mid-chunk
            ids = torch.cat([known, new], dim=1)
            a = self.chunker(1)(self.backbone.encoder_embed(ids))
            self._push_unit(state, 1, a)
            state.generated += n_new
            cond1 = self._cond1(state)
            known = ids[:, :0]
        return torch.cat(out, dim=1)

    # ------------------------------------------- per-sequence API (engines / servers)
    @torch.no_grad()
    def init_state(self, prompt_ids: torch.Tensor, mode: str = "rec") -> GenState:
        """Hierarchical prefill of one or more prompts; the token level is left to the caller."""
        state, _ = self.prefill(prompt_ids, mode, token_level=False)
        return state

    @torch.no_grad()
    def token_prefix(self, state: GenState) -> torch.Tensor:
        """U^(1) of the latent conditioning the open token chunk: (B, R_1, dim)."""
        return self.converter(1)(self._cond1(state).unsqueeze(1))[:, 0]

    def open_chunk_tokens(self, state: GenState) -> torch.Tensor:
        """Token ids already in the open chunk, (B, r) with 0 <= r < C_1."""
        if not state.tokens_in_chunk:
            return torch.zeros(state.B, 0, dtype=torch.long, device=self.start[0].device)
        return torch.stack(state.tokens_in_chunk, 1)

    @torch.no_grad()
    def push_tokens(self, state: GenState, ids: torch.Tensor) -> None:
        """Append generated/consumed token ids (B, n) to the open chunk; every completed chunk is
        summarised by C^(1) and propagated up the hierarchy (RecGen or HierGen per ``state.mode``).
        ``ids`` may live on the CPU: nothing touches the GPU until a chunk closes."""
        for i in range(ids.shape[1]):
            state.tokens_in_chunk.append(ids[:, i])
            state.generated += 1
            if len(state.tokens_in_chunk) == self.C(1):
                chunk = self._chunk_ids(state)
                state.tokens_in_chunk = []
                a = self.chunker(1)(self.backbone.encoder_embed(chunk))
                self._push_unit(state, 1, a)

    # ------------------------------------- batched hierarchy update across sequences (engine)
    @staticmethod
    def _signature(state: GenState) -> tuple:
        """States with equal signatures have identical cache lengths / pending counts and can be batched."""
        return (state.mode, tuple(sorted(state.n_units.items())), tuple(len(v) for _, v in sorted(state.pending_xhat.items())),
                tuple(sorted(state.enc_caches)), tuple(sorted(state.dec_caches)), len(state.tokens_in_chunk),
                tuple(sorted(state.latest_xhat)))

    @staticmethod
    def _merge_states(states: list[GenState]) -> GenState:
        """Stack B=1 states of equal signature into one batched state (tensors concatenated on dim 0)."""
        s0 = states[0]
        cat = lambda ts: torch.cat(ts, 0)
        merged = GenState(
            mode=s0.mode, B=sum(s.B for s in states),
            enc_caches={l: (KVCache.cat([s.enc_caches[l] for s in states]) if isinstance(s0.enc_caches[l], KVCache)
                            else None) for l in s0.enc_caches},
            dec_caches={l: KVCache.cat([s.dec_caches[l] for s in states]) for l in s0.dec_caches},
            latest_xhat={l: cat([s.latest_xhat[l] for s in states]) for l in s0.latest_xhat},
            latest_x_top=cat([s.latest_x_top for s in states]),
            pending_xhat={l: [cat([s.pending_xhat[l][i] for s in states]) for i in range(len(s0.pending_xhat[l]))] for l in s0.pending_xhat},
            pending_x={l: [cat([s.pending_x[l][i] for s in states]) for i in range(len(s0.pending_x[l]))] for l in s0.pending_x},
            n_units=dict(s0.n_units),
            tokens_in_chunk=[cat([s.tokens_in_chunk[i] for s in states]) for i in range(len(s0.tokens_in_chunk))])
        return merged

    @staticmethod
    def _unmerge_states(merged: GenState, states: list[GenState]) -> None:
        """Write a batched state back into the individual states (in place)."""
        sizes = [s.B for s in states]
        for l, c in merged.enc_caches.items():
            parts = c.split(sizes)
            for s, p in zip(states, parts):
                s.enc_caches[l] = p
        for l, c in merged.dec_caches.items():
            parts = c.split(sizes)
            for s, p in zip(states, parts):
                s.dec_caches[l] = p
        for l, t in merged.latest_xhat.items():
            for s, p in zip(states, t.split(sizes, 0)):
                s.latest_xhat[l] = p
        for s, p in zip(states, merged.latest_x_top.split(sizes, 0)):
            s.latest_x_top = p
        for l, lst in merged.pending_xhat.items():
            for s in states:
                s.pending_xhat[l] = []
            for t in lst:
                for s, p in zip(states, t.split(sizes, 0)):
                    s.pending_xhat[l].append(p)
        for l, lst in merged.pending_x.items():
            for s in states:
                s.pending_x[l] = []
            for t in lst:
                for s, p in zip(states, t.split(sizes, 0)):
                    s.pending_x[l].append(p)
        for s in states:
            s.n_units = dict(merged.n_units)
            s.tokens_in_chunk = []
        for t in merged.tokens_in_chunk:
            for s, p in zip(states, t.split(sizes, 0)):
                s.tokens_in_chunk.append(p)

    @torch.no_grad()
    def push_tokens_many(self, states: list[GenState], ids: list[torch.Tensor]) -> None:
        """``push_tokens`` for several B=1 sequences at once: sequences with equal signature *and* equal
        number of new tokens are merged into one batched state for the hierarchy update (one set of
        kernel launches instead of one per sequence), then split back. Order-independent result."""
        groups: dict[tuple, list[int]] = {}
        for i, (s, t) in enumerate(zip(states, ids)):
            groups.setdefault(self._signature(s) + (t.shape[1],), []).append(i)
        for idx in groups.values():
            s0 = states[idx[0]]
            if len(s0.tokens_in_chunk) + ids[idx[0]].shape[1] < self.C(1):
                # no chunk closes for this group: appending is all there is to do (no GPU work, no merge)
                for i in idx:
                    self.push_tokens(states[i], ids[i])
                continue
            if len(idx) == 1 or any(not isinstance(c, KVCache) for c in s0.enc_caches.values()):
                for i in idx:
                    self.push_tokens(states[i], ids[i])
                continue
            group = [states[i] for i in idx]
            merged = self._merge_states(group)
            self.push_tokens(merged, torch.cat([ids[i] for i in idx], 0))
            self._unmerge_states(merged, group)
            for s, i in zip(group, idx):
                s.generated += ids[i].shape[1]          # push_tokens advanced the merged copy only

    # --------------------------------------------------------------- memory
    def kv_bytes(self, state: GenState) -> dict[str, int]:
        d = state.cache_bytes(self)
        d["token"] = self.backbone.cache_bytes(getattr(state, "tok_cache", None))
        d["total"] = sum(d.values())
        return d
