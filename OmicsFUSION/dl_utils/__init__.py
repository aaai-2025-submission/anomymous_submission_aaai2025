"""
Deep Learning Utilities Package

This package contains modularized deep learning components for genomic data processing,
including models, training utilities, schedulers, and data processing functions.

Modules:
    - models: Core neural network architectures (Encoder, Decoder, AutoEncoder, etc.)
    - lightning_modules: PyTorch Lightning wrappers for training and evaluation
    - positional_embeddings: Rotary positional embedding implementations
    - schedulers: Custom learning rate schedulers
    - masking: data masking utilities for self-supervised learning
    - utils: General utility functions
"""

# PyTorch Lightning modules
from .lightning_modules import LitAutoEncoder, LitEncoder

# data masking utilities
from .masking import _filter_sparse, mask_omics, mask_tokens

# Model architectures
from .models import AutoEncoder, Decoder, DecoderFull, Encoder, EncoderOnly

# Positional embeddings
from .positional_embeddings import RotaryPositionalEmbeddings

# Learning rate schedulers
from .schedulers import CosineAnnealingWarmupRestarts

# General utilities
from .utils import binary_mcc, ceil_pow2

__all__ = [
    # Models
    "Encoder",
    "Decoder",
    "DecoderFull",
    "AutoEncoder",
    "EncoderOnly",
    # Lightning modules
    "LitAutoEncoder",
    "LitEncoder",
    # Embeddings and schedulers
    "RotaryPositionalEmbeddings",
    "CosineAnnealingWarmupRestarts",
    # data processing
    "mask_tokens",
    "mask_omics",
    "_filter_sparse",
    # Utilities
    "ceil_pow2",
    "binary_mcc",
]
