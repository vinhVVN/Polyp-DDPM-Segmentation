"""Run identity, content-hash keys, coordinate mapping, and cross-page context."""

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def hash_array(arr: Optional[np.ndarray]) -> str:
    """Deterministic SHA-256 hash of array shape, dtype, and raw bytes (never uses filename)."""
    if arr is None:
        return "none"
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.shape}|{a.dtype.str}|".encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def build_seg_run_key(
    image_sha: str,
    model_id: str,
    ckpt_sha: str,
    image_size: int = 256,
    preprocess_version: str = "imagenet_bilinear_256_v1",
) -> str:
    """Build segmentation inference cache key.

    Note: threshold and overlay alpha are intentionally excluded so post-processing
    slider updates never re-trigger model forward inference.
    """
    return f"seg:{image_sha[:16]}:{model_id}:{ckpt_sha[:12]}:{image_size}:{preprocess_version}"


def build_gen_run_key(
    mask_sha: str,
    model_id: str,
    recipe_id: str,
    seeds: List[int],
    image_size: int = 256,
    ref_sha: Optional[str] = None,
) -> str:
    """Build generation run identity key."""
    seed_str = ",".join(str(s) for s in seeds)
    ref_part = ref_sha[:12] if ref_sha else "noref"
    return f"gen:{mask_sha[:16]}:{model_id}:{recipe_id}:s[{seed_str}]:{image_size}:{ref_part}"


def display_to_model_coords(
    click_x: float,
    click_y: float,
    disp_w: float,
    disp_h: float,
    model_size: int = 256,
) -> Tuple[int, int]:
    """Map display/letterbox coordinates to integer model pixel coordinates [0, model_size-1].

    Handles uniform scaling with centered letterboxing when disp_w != disp_h.
    """
    if disp_w <= 0 or disp_h <= 0:
        return 0, 0
    scale = min(disp_w, disp_h) / float(model_size)
    offset_x = (disp_w - model_size * scale) * 0.5
    offset_y = (disp_h - model_size * scale) * 0.5
    mx = int(np.clip(np.floor((click_x - offset_x) / scale), 0, model_size - 1))
    my = int(np.clip(np.floor((click_y - offset_y) / scale), 0, model_size - 1))
    return mx, my


def model_to_orig_coords(
    mx: int,
    my: int,
    orig_w: int,
    orig_h: int,
    model_size: int = 256,
) -> Tuple[int, int]:
    """Map model coordinates (mx, my) back to original image coordinates."""
    if orig_w <= 0 or orig_h <= 0:
        return 0, 0
    ox = int(np.clip(round((mx + 0.5) * orig_w / float(model_size) - 0.5), 0, orig_w - 1))
    oy = int(np.clip(round((my + 0.5) * orig_h / float(model_size) - 0.5), 0, orig_h - 1))
    return ox, oy


@dataclass
class CrossPageGenSample:
    """Payload passed from Generative Studio to Segmentation Lab (never contains secrets)."""

    image: np.ndarray
    condition_mask: np.ndarray
    seed: int
    model_id: str
    recipe_id: str
    checkpoint_sha256: str
    run_id: Optional[str]
    provenance: str
    image_sha256: str
    mask_sha256: str
    reference_trace_summary: Dict[str, Any] = field(default_factory=dict)
