"""Versioned inference request/response contract and provider base class."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from ..schemas import GenerationResult

CONTRACT_VERSION = "1.0.0"
ALLOWED_RECIPES = {
    "full_reverse_250": {"steps": 250, "requires_reference": False},
    "protected_reverse_120": {"steps": 120, "requires_reference": True},
}
MAX_SEEDS_PER_REQUEST = 4
MAX_INPUT_DIM = 4096


class ProviderType(str, Enum):
    LOCAL_CPU = "local_cpu"
    LOCAL_CUDA = "local_cuda"
    HF_ZEROGPU = "hf_zerogpu"


@dataclass
class ProviderStatus:
    provider: ProviderType
    available: bool
    stage: str  # e.g. "READY", "RUNNING", "PAUSED", "UNAVAILABLE", "NO_CUDA"
    message: str
    hardware: str = "unknown"


@dataclass
class GenerationRequest:
    mask: np.ndarray
    seeds: List[int]
    model_id: str = "polyp_ddpm_diffusion"
    recipe_id: str = "full_reverse_250"
    capture_trace: bool = False
    image_size: int = 256
    reference_image: Optional[np.ndarray] = None
    contract_version: str = CONTRACT_VERSION


@dataclass
class GenerationError:
    code: str
    message: str
    provider: str
    retryable: bool = False


@dataclass
class GenerationBatchResponse:
    contract_version: str
    provider: str
    results: List[GenerationResult] = field(default_factory=list)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    error: Optional[GenerationError] = None

    @property
    def ok(self) -> bool:
        return self.error is None and len(self.results) > 0


def validate_generation_request(req: GenerationRequest) -> None:
    """Strictly validate request inputs; never allow arbitrary paths or invalid masks."""
    if req.contract_version != CONTRACT_VERSION:
        raise ValueError(f"Unsupported contract version: {req.contract_version}")

    if req.recipe_id not in ALLOWED_RECIPES:
        raise ValueError(f"Unsupported recipe_id '{req.recipe_id}'. Allowed: {sorted(ALLOWED_RECIPES)}")

    if not req.model_id or not all(c.isalnum() or c in "_-" for c in req.model_id):
        raise ValueError("Invalid model_id characters.")

    if req.image_size != 256:
        raise ValueError("Polyp-DDPM requires image_size=256 to match trained architecture.")

    if not req.seeds or len(req.seeds) > MAX_SEEDS_PER_REQUEST:
        raise ValueError(f"seeds must contain between 1 and {MAX_SEEDS_PER_REQUEST} integers.")
    for s in req.seeds:
        if not isinstance(s, int) or s < 0 or s > 2_147_483_647:
            raise ValueError(f"Invalid seed value: {s}")

    arr = np.asarray(req.mask)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Mask must be 2D or 3D array, got shape {arr.shape}")
    h, w = arr.shape[:2]
    if h == 0 or w == 0 or h > MAX_INPUT_DIM or w > MAX_INPUT_DIM:
        raise ValueError(f"Mask dimensions out of bounds: {h}x{w}")
    if float(arr.max()) <= 0.0:
        raise ValueError("Mask is empty (no foreground polyp region). Please draw or upload a non-empty mask.")

    if ALLOWED_RECIPES[req.recipe_id]["requires_reference"] and req.reference_image is None:
        raise ValueError(f"Recipe '{req.recipe_id}' requires a reference RGB image.")


class InferenceProvider(ABC):
    """Abstract inference provider for Polyp-DDPM generation."""

    provider_type: ProviderType

    @abstractmethod
    def check_availability(self) -> ProviderStatus:
        """Check whether this provider is ready without triggering heavy GPU allocation."""

    @abstractmethod
    def run(self, req: GenerationRequest) -> GenerationBatchResponse:
        """Execute mask-conditioned generation and return a structured batch response."""
