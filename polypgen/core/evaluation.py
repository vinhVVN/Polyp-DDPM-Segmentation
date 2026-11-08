"""Segmentation evaluation metrics and TP/FP/FN error maps."""

from typing import Any, Dict
import numpy as np
from PIL import Image

from ..utils import ensure_src_on_path


def preprocess_gt_mask(mask: np.ndarray, image_size: int = 256) -> np.ndarray:
    """Resize mask via nearest-neighbor to (image_size, image_size) and binarize (> 127) to {0, 1}."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[2] == 1 else np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"))
    if arr.max() <= 1 and arr.dtype != np.uint8:
        arr = (arr > 0.5).astype(np.uint8) * 255
    pil_mask = Image.fromarray(arr.astype(np.uint8)).convert("L").resize(
        (image_size, image_size), Image.Resampling.NEAREST
    )
    return (np.asarray(pil_mask) > 127).astype(np.uint8)


def evaluate_segmentation(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary segmentation metrics at a given probability threshold.

    Uses the exact Boundary F1 definition from `polyp_ddpm.evaluation.downstream.binary_metrics`
    (morphological erosion boundary + 2-iteration dilation tolerance) while allowing
    arbitrary threshold evaluation from saved probability maps.
    """
    ensure_src_on_path()
    from scipy.ndimage import binary_dilation, binary_erosion

    prob = np.asarray(prob_map, dtype=np.float32)
    gt = np.asarray(gt_mask) > 0
    if prob.shape != gt.shape:
        gt = preprocess_gt_mask(gt.astype(np.uint8) * 255, image_size=prob.shape[0]) > 0

    pred = prob >= float(threshold)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    a = pred ^ binary_erosion(pred)
    b = gt ^ binary_erosion(gt)
    if not a.any() or not b.any():
        bf = float(not a.any() and not b.any())
    else:
        b_prec = (a & binary_dilation(b, iterations=2)).sum() / a.sum()
        b_rec = (b & binary_dilation(a, iterations=2)).sum() / b.sum()
        bf = float(2.0 * b_prec * b_rec / (b_prec + b_rec + 1e-7))

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": float((tp + 1e-7) / (tp + fp + fn + 1e-7)),
        "dice": float((2.0 * tp + 1e-7) / (2.0 * tp + fp + fn + 1e-7)),
        "boundary_f1": bf,
        "precision": float((tp + 1e-7) / (tp + fp + 1e-7)),
        "recall": float((tp + 1e-7) / (tp + fn + 1e-7)),
    }


def build_error_map(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Create RGB TP/FP/FN overlay image: TP=Emerald, FP=Red, FN=Amber, TN=Slate."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    h, w = pred.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = [15, 23, 42]       # TN: dark slate
    canvas[pred & gt] = [16, 185, 129]   # TP: emerald green
    canvas[pred & ~gt] = [239, 68, 68]   # FP: red
    canvas[~pred & gt] = [245, 158, 11]  # FN: amber
    return canvas
