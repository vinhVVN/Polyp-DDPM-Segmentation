"""Inference provider abstraction for Local CPU, Local CUDA, and Hugging Face ZeroGPU."""

from .base import (
    ALLOWED_RECIPES,
    CONTRACT_VERSION,
    GenerationBatchResponse,
    GenerationError,
    GenerationRequest,
    InferenceProvider,
    ProviderStatus,
    ProviderType,
    validate_generation_request,
)
from .hf_zerogpu_provider import HFZeroGPUProvider
from .local_provider import LocalInferenceProvider

__all__ = [
    "ALLOWED_RECIPES",
    "CONTRACT_VERSION",
    "GenerationBatchResponse",
    "GenerationError",
    "GenerationRequest",
    "HFZeroGPUProvider",
    "InferenceProvider",
    "LocalInferenceProvider",
    "ProviderStatus",
    "ProviderType",
    "validate_generation_request",
]
