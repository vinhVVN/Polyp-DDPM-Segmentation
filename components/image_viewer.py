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
    """Convert [0, 1] probability map to an RGB INFERNO heatmap."""
    u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_logits_heatmap(logits: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Convert raw unbounded logits z to symmetric diverging Blue-White-Red RGB heatmap."""
    arr = np.asarray(logits, dtype=np.float32)
    zmin, zmax = float(arr.min()), float(arr.max())
    scale = max(abs(zmin), abs(zmax), 1e-6)
    hm, _ = make_signed_attribution_heatmap(arr, vmax=scale, percentile_clip=100.0)
    return hm, zmin, zmax


def make_contour_overlay(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    alpha: float = 0.25,
) -> np.ndarray:
    """Render crisp contour(s) on RGB image (Emerald = Prediction, Cyan = GT if provided)."""
    base = resize_rgb(image, pred_mask.shape[0])
    out = make_mask_overlay(base, pred_mask, color=(16, 185, 129), alpha=alpha)
    pred_u8 = (np.asarray(pred_mask) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(pred_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (16, 185, 129), 2)
    if gt_mask is not None:
        gt_u8 = (np.asarray(gt_mask) > 0).astype(np.uint8) * 255
        gt_cnts, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, gt_cnts, -1, (56, 189, 248), 1)
    return out


def make_gradcam_overlay(
    image: np.ndarray,
    cam_norm: np.ndarray,
    alpha: float = 0.50,
) -> np.ndarray:
    """Blend a normalized [0, 1] Grad-CAM heatmap onto an RGB image."""
    base = resize_rgb(image, cam_norm.shape[0]).astype(np.float32)
    u8 = np.clip(cam_norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = base * (1.0 - alpha) + heat * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def make_signed_attribution_heatmap(
    attr_map: np.ndarray,
    vmax: Optional[float] = None,
    percentile_clip: float = 99.0,
) -> Tuple[np.ndarray, float]:
    """Map signed attribution [-scale, +scale] to diverging Blue-White-Red RGB image.

    Uses symmetric percentile clipping (default p99) when vmax is not explicitly provided
    so a few outlier pixels do not wash out the entire attribution map to white.
    """
    arr = np.asarray(attr_map, dtype=np.float32)
    raw_max = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if raw_max <= 1e-12 or not np.isfinite(raw_max):
        return np.full((*arr.shape, 3), 248, dtype=np.uint8), 0.0

    if vmax is not None and vmax > 0:
        scale = float(vmax)
    else:
        p_scale = float(np.percentile(np.abs(arr), percentile_clip))
        scale = p_scale if p_scale > 1e-12 else raw_max

    norm = np.clip(arr / scale, -1.0, 1.0)
    rgb = np.full((*arr.shape, 3), 248.0, dtype=np.float32)
    pos = norm > 0
    neg = norm < 0
    rgb[pos, 0] = 248.0 - (248.0 - 220.0) * norm[pos]
    rgb[pos, 1] = 248.0 * (1.0 - norm[pos]) + 38.0 * norm[pos]
    rgb[pos, 2] = 248.0 * (1.0 - norm[pos]) + 38.0 * norm[pos]
    nabs = -norm[neg]
    rgb[neg, 0] = 248.0 * (1.0 - nabs) + 29.0 * nabs
    rgb[neg, 1] = 248.0 * (1.0 - nabs) + 78.0 * nabs
    rgb[neg, 2] = 248.0 - (248.0 - 216.0) * nabs
    return np.clip(rgb, 0, 255).astype(np.uint8), scale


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
