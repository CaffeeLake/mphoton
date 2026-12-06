"""PHOTON: hierarchical autoregressive language modelling (arXiv:2512.20687)."""

from .config import PhotonConfig, TransformerConfig
from .model import PhotonModel

__all__ = ["PhotonConfig", "TransformerConfig", "PhotonModel"]
