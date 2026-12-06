"""Chunker C^(l) and converter U^(l)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import RMSNorm


class Chunker(nn.Module):
    """C^(l): concatenate ``chunk`` level-(l-1) units and project to D_l.

    (B, M, chunk, D_in) -> (B, M, D_out). The output is RMS-normalised so every
    latent stream has a comparable scale regardless of what feeds it.
    """

    def __init__(self, chunk: int, d_in: int, d_out: int):
        super().__init__()
        self.chunk, self.d_in, self.d_out = chunk, d_in, d_out
        self.proj = nn.Linear(chunk * d_in, d_out, bias=True)
        self.norm = RMSNorm(d_out)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, units: torch.Tensor) -> torch.Tensor:
        *lead, c, d = units.shape
        assert c == self.chunk and d == self.d_in, (units.shape, self.chunk, self.d_in)
        return self.norm(self.proj(units.reshape(*lead, c * d)))

    def from_flat(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, M*chunk, D_in) -> (B, M, D_out)."""
        B, S, D = seq.shape
        assert S % self.chunk == 0
        return self(seq.view(B, S // self.chunk, self.chunk, D))


class Converter(nn.Module):
    """U^(l): expand one level-l latent into R_l conditioning vectors of width D_{l-1}.

    (B, M, D_in) -> (B, M, R, D_out). Implemented as a linear map (equivalent to
    the paper's 1-d convolution) followed by a per-vector RMSNorm whose gain can
    be initialised to the scale of the space the vectors are injected into (for
    the token level: the LLM's embedding norm).
    """

    def __init__(self, d_in: int, d_out: int, R: int, norm_init: torch.Tensor | float | None = None):
        super().__init__()
        self.R, self.d_out = R, d_out
        self.proj = nn.Linear(d_in, R * d_out, bias=True)
        self.norm = RMSNorm(d_out)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        if norm_init is not None:
            with torch.no_grad():
                if isinstance(norm_init, torch.Tensor):
                    self.norm.weight.copy_(norm_init.detach().float().reshape(-1))
                else:
                    self.norm.weight.fill_(float(norm_init))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        *lead, _ = latent.shape
        return self.norm(self.proj(latent).view(*lead, self.R, self.d_out))
