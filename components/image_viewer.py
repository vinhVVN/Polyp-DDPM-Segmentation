"""Image visualization helpers: overlays, probability heatmaps, and boundary crops."""

from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image


def resize_rgb(image: np.ndarray, size: int = 256) -> np.ndarray:
    """Bilinear resize RGB image to (size, size) uint8."""
    return np.asarray(
        Image.fromarray(image).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    )


def make_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (16, 185, 129),
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a binary mask {0, 1} onto an RGB image."""
    base = resize_rgb(image, mask.shape[0]).astype(np.float32)
    m = (np.asarray(mask) > 0)[..., None].astype(np.float32)
    tint = np.array(color, dtype=np.float32)[None, None, :]
    blended = base * (1.0 - alpha * m) + tint * (alpha * m)
    return np.clip(blended, 0, 255).astype(np.uint8)


def make_probability_heatmap(prob_map: np.ndarray) -> np.ndarray:
    """Convert [0, 1] probability map to an RGB VIRIDIS/INFERNO heatmap."""
    u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_boundary_region(
    image: np.ndarray,
    mask: np.ndarray,
    pad: int = 24,
) -> Optional[np.ndarray]:
    """Crop a zoomed bounding box around the mask for boundary inspection."""
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(ys) == 0:
        return None
    h, w = mask.shape[:2]
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    return image[y0:y1, x0:x1]
