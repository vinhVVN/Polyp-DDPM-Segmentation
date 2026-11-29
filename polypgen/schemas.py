"""Typed schemas and enums for PolypGen Research Studio."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class ModelStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    MISSING = "MISSING"
    INCOMPATIBLE = "INCOMPATIBLE"
    UNVERIFIED = "UNVERIFIED"


class ProvenanceMode(str, Enum):
    LIVE = "LIVE"
    PRECOMPUTED = "PRECOMPUTED"
    UNAVAILABLE = "UNAVAILABLE"
    TEST_ONLY = "TEST_ONLY"


@dataclass
class ModelInfo:
    id: str
    name: str
    stage: str
    architecture: str
    checkpoint_path: str
    checkpoint_key: str = "model"
    encoder_name: Optional[str] = None
    expected_sha256: Optional[str] = None
    actual_sha256: Optional[str] = None
    source: str = ""
    image_size: int = 256
    preprocess: str = ""
    threshold: float = 0.5
    supports_free_mask: bool = False
    requires_reference: bool = False
    dependencies: List[str] = field(default_factory=list)
    missing_dependencies: List[str] = field(default_factory=list)
    status: ModelStatus = ModelStatus.MISSING
    status_reason: str = ""
    device: str = "cpu"
    notes: str = ""


@dataclass
class GenerationRecipe:
    model_id: str = "polyp_ddpm_diffusion"
    mode: str = "full_reverse"  # "full_reverse" or "protected_reverse"
    seed: int = 42
    image_size: int = 256
    capture_trace: bool = False
    steps: int = 250
    reference_image: Optional[np.ndarray] = None  # RGB uint8 or float [0, 1]


@dataclass
class GenerationResult:
    image: np.ndarray  # HxWx3 uint8 RGB
    mask: np.ndarray   # HxW uint8 {0, 255}
    seed: int
    model_id: str
    checkpoint_sha256: str
    input_sha256: str
    latency_ms: float
    device: str
    provenance: ProvenanceMode = ProvenanceMode.LIVE
    trace_frames: List[Tuple[np.ndarray, str]] = field(default_factory=list)
    run_id: Optional[str] = None
    recipe_id: str = "full_reverse_250"
    reference_sha256: Optional[str] = None
    reference_image: Optional[np.ndarray] = None
    trace_data: Optional[Dict[str, Any]] = None


@dataclass
class SegmentRecipe:
    model_id: str
    threshold: float = 0.5
    image_size: int = 256
    preprocess_version: str = "imagenet_bilinear_256_v1"


@dataclass
class SegmentationResult:
    prob_map: np.ndarray    # HxW float32 [0, 1]
    pred_mask: np.ndarray   # HxW uint8 {0, 1}
    model_id: str
    threshold: float
    checkpoint_sha256: str
    input_sha256: str
    latency_ms: float
    device: str
    provenance: ProvenanceMode = ProvenanceMode.LIVE
    run_id: Optional[str] = None
    logits: Optional[np.ndarray] = None  # HxW float32 raw logits z
    image_size: int = 256
    preprocess_version: str = "imagenet_bilinear_256_v1"
