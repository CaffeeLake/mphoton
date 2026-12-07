"""mPHOTON (PHOTON-modoki): independent re-implementation of PHOTON (arXiv:2512.20687) for
verification only. Not the authors' implementation; see LICENSE."""

from .config import PhotonConfig, TransformerConfig
from .model import PhotonModel

__all__ = ["PhotonConfig", "TransformerConfig", "PhotonModel"]
