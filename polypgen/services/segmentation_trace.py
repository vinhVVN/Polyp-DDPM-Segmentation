"""Segmentation preprocessing inspector, selective feature hooks, pixel inspector, and export helpers."""

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch

from ..core.segmentation import preprocess_rgb_for_segmenter
from ..schemas import SegmentationResult
from ..utils import ensure_src_on_path


@dataclass
class FeatureLayerCapture:
    layer_name: str
    shape: Tuple[int, ...]
    mean_val: float
    std_val: float
    max_val: float
    channel_maps: List[Tuple[int, np.ndarray, float, float]] = field(default_factory=list)
    summary_note: str = "Chuẩn hóa min-max từng channel chỉ để quan sát phân bố kích hoạt."


def inspect_preprocessing(
    image: np.ndarray,
    image_size: int = 256,
    preprocess_profile: str = "imagenet_rgb_[0,1]",
) -> Dict[str, Any]:
    """Run exact segmenter preprocessing for the given profile and return real tensor stats + denormalized preview."""
    orig_h, orig_w = image.shape[:2]
    tensor = preprocess_rgb_for_segmenter(
        image, image_size=image_size, preprocess_profile=preprocess_profile
    )  # (1, 3, H, W)
    t_np = tensor[0].detach().cpu().numpy()

    mean_t = tensor.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_t = tensor.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    if preprocess_profile == "reference_double_imagenet_pad256":
        denorm_t = ((tensor * std_t + mean_t) * std_t + mean_t).clamp(0.0, 1.0)
        recipe_desc = "PadIfNeeded(256, border=0) → Resize Bilinear 256×256 → [0, 1] → ImageNet Norm ×2 (reference_code)."
    else:
        denorm_t = (tensor * std_t + mean_t).clamp(0.0, 1.0)
        recipe_desc = "Resize Bilinear 256×256 → [0, 1] → Chuẩn hóa ImageNet 1×; Mask dùng Nearest-Neighbor."

    denorm_u8 = (denorm_t[0].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    resized_rgb = denorm_u8

    ch_names = ["R", "G", "B"]
    ch_stats = [
        {
            "Kênh": ch_names[i],
            "Min (norm)": round(float(t_np[i].min()), 4),
            "Max (norm)": round(float(t_np[i].max()), 4),
            "Mean (norm)": round(float(t_np[i].mean()), 4),
            "Std (norm)": round(float(t_np[i].std()), 4),
        }
        for i in range(3)
    ]

    return {
        "orig_shape": (orig_h, orig_w),
        "resized_rgb": resized_rgb,
        "denormalized_rgb": denorm_u8,
        "tensor": tensor,
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(t_np.min()),
        "max": float(t_np.max()),
        "mean": float(t_np.mean()),
        "channel_stats": ch_stats,
        "preprocess_recipe": recipe_desc,
    }


def get_architecture_spec(architecture: str) -> Dict[str, Any]:
    """Return architecture-specific pipeline stages (never a generic diagram for all models)."""
    arch = (architecture or "").lower()
    if arch == "unetpp":
        return {
            "title": "UNet++ (ResNet34 Encoder + Nested Dense Skip Decoder)",
            "stages": [
                "ResNet34 Encoder (conv1 → layer1..layer4)",
                "Nested Dense Skip Nodes (x_0_1 .. x_0_4)",
                "Segmentation Head (Conv2d 3×3 → 1-ch Logits)",
            ],
            "hook_candidates": [
                "encoder.layer1",
                "encoder.layer2",
                "encoder.layer4",
                "decoder.blocks.x_0_4",
                "segmentation_head.0",
            ],
        }
    if arch == "fpn":
        return {
            "title": "FPN (ResNet34 Encoder + Feature Pyramid Top-Down Decoder)",
            "stages": [
                "ResNet34 Bottom-Up Backbone (layer1..layer4)",
                "Top-Down Lateral Pyramid (P5 → P2)",
                "Segmentation Head (Upsample + 1-ch Logits)",
            ],
            "hook_candidates": ["encoder.layer2", "encoder.layer4", "decoder", "segmentation_head.0"],
        }
    if arch == "deeplabv3plus":
        return {
            "title": "DeepLabV3+ (ResNet34 Encoder + ASPP + Low-Level Skip Decoder)",
            "stages": [
                "ResNet34 Backbone (layer1..layer4)",
                "ASPP Multi-Rate Atrous Context",
                "Decoder Fusion + Segmentation Head (1-ch Logits)",
            ],
            "hook_candidates": ["encoder.layer1", "encoder.layer4", "decoder.aspp", "segmentation_head.0"],
        }
    return {
        "title": f"Segmentation Model ({architecture})",
        "stages": ["Encoder", "Decoder", "Segmentation Head"],
        "hook_candidates": ["encoder", "decoder", "segmentation_head"],
    }


def _resolve_submodule(model: torch.nn.Module, name: str) -> Optional[torch.nn.Module]:
    cur: Any = model
    for part in name.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return None
    return cur if isinstance(cur, torch.nn.Module) else None


def capture_feature_maps(
    model: torch.nn.Module,
    x: torch.Tensor,
    architecture: str,
    layer_names: Optional[List[str]] = None,
    max_channels: int = 4,
) -> List[FeatureLayerCapture]:
    """Selectively capture real forward activation shapes and channel summaries.

    Hooks are always removed in `finally` even if forward fails.
    """
    spec = get_architecture_spec(architecture)
    targets = layer_names or spec["hook_candidates"][:3]
    captured: Dict[str, torch.Tensor] = {}
    handles = []

    def _make_hook(lname: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor):
                captured[lname] = t.detach().cpu()
        return _hook

    try:
        for lname in targets:
            mod = _resolve_submodule(model, lname)
            if mod is not None:
                handles.append(mod.register_forward_hook(_make_hook(lname)))

        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                _ = model(x)
        finally:
            if was_training:
                model.train()
    finally:
        for h in handles:
            h.remove()

    results: List[FeatureLayerCapture] = []
    for lname in targets:
        if lname not in captured:
            continue
        feat = captured[lname]
        if feat.ndim != 4:
            continue
        f0 = feat[0].float()
        c_count = min(max_channels, f0.shape[0])
        # Pick channels with highest variance for informative inspection (not biological labels)
        variances = f0.view(f0.shape[0], -1).var(dim=1)
        top_idx = torch.topk(variances, k=c_count).indices.tolist()
        ch_maps = []
        for c_idx in top_idx:
            arr = f0[c_idx].numpy()
            vmin, vmax = float(arr.min()), float(arr.max())
            if vmax - vmin > 1e-8:
                norm_u8 = np.clip((arr - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
            else:
                norm_u8 = np.zeros_like(arr, dtype=np.uint8)
            ch_maps.append((int(c_idx), norm_u8, vmin, vmax))

        results.append(
            FeatureLayerCapture(
                layer_name=lname,
                shape=tuple(feat.shape),
                mean_val=float(f0.mean()),
                std_val=float(f0.std()),
                max_val=float(f0.max()),
                channel_maps=ch_maps,
            )
        )
    return results


def inspect_pixel(
    res: SegmentationResult,
    x: int,
    y: int,
    rgb_256: np.ndarray,
    threshold: float,
    gt_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Inspect real pixel values, logit z, p = sigmoid(z), threshold decision, and GT."""
    h, w = res.prob_map.shape
    px = int(np.clip(x, 0, w - 1))
    py = int(np.clip(y, 0, h - 1))
    p_val = float(res.prob_map[py, px])
    z_val = float(res.logits[py, px]) if res.logits is not None else None
    pred_lbl = int(p_val >= float(threshold))
    rgb_val = tuple(int(v) for v in rgb_256[py, px])
    gt_lbl = int(gt_mask[py, px] > 0) if gt_mask is not None else None

    if z_val is not None:
        formula = f"p = sigmoid({z_val:.4f}) = {p_val:.4f} ; mask = ({p_val:.4f} >= {threshold:.2f}) -> {pred_lbl}"
    else:
        formula = f"p = {p_val:.4f} ; mask = ({p_val:.4f} >= {threshold:.2f}) -> {pred_lbl}"

    return {
        "x": px,
        "y": py,
        "rgb": rgb_val,
        "logit": z_val,
        "prob": p_val,
        "threshold": float(threshold),
        "pred_label": pred_lbl,
        "gt_label": gt_lbl,
        "formula": formula,
    }


def suggest_boundary_zoom_roi(
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    focus_point: Optional[Tuple[int, int]] = None,
    box_size: int = 72,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute a local boundary/error zoom box (x0, y0, x1, y1), not whole-foreground crop."""
    h, w = pred_mask.shape[:2]
    half = box_size // 2

    if focus_point is not None:
        cx, cy = int(np.clip(focus_point[0], 0, w - 1)), int(np.clip(focus_point[1], 0, h - 1))
    else:
        # Prefer error region (FP/FN) if GT is present, else predicted contour point
        target = None
        if gt_mask is not None:
            err = (pred_mask > 0) ^ (gt_mask > 0)
            ys, xs = np.where(err)
            if len(ys) > 0:
                target = (int(np.median(xs)), int(np.median(ys)))
        if target is None:
            u8 = (pred_mask > 0).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea)
                pt = largest[0][0]
                target = (int(pt[0]), int(pt[1]))
        if target is None:
            return None
        cx, cy = target

    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(w, x0 + box_size)
    y1 = min(h, y0 + box_size)
    x0 = max(0, x1 - box_size)
    y0 = max(0, y1 - box_size)
    return (x0, y0, x1, y1)


def build_seg_export_bundle(
    rgb_256: np.ndarray,
    res: SegmentationResult,
    threshold: float,
    overlay_rgb: np.ndarray,
    metrics: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[bytes, str, str]:
    """Return (zip_bytes, json_str, csv_str) for the current segmentation run."""
    pred_mask = (res.prob_map >= float(threshold)).astype(np.uint8)
    fg_pixels = int(pred_mask.sum())
    total_pixels = int(pred_mask.size)
    fg_pct = 100.0 * fg_pixels / max(1, total_pixels)

    summary = {
        "model_id": res.model_id,
        "checkpoint_sha256": res.checkpoint_sha256,
        "input_sha256": res.input_sha256,
        "device": res.device,
        "latency_ms": round(res.latency_ms, 2),
        "threshold": float(threshold),
        "foreground_pixels": fg_pixels,
        "foreground_pct": round(fg_pct, 2),
        "metrics": metrics or {},
        "context": extra_meta or {},
    }
    json_str = json.dumps(summary, indent=2, ensure_ascii=False)

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["model_id", "threshold", "fg_pixels", "fg_pct", "iou", "dice", "boundary_f1", "precision", "recall"])
    m = metrics or {}
    writer.writerow([
        res.model_id,
        f"{threshold:.2f}",
        fg_pixels,
        f"{fg_pct:.2f}",
        m.get("iou", ""),
        m.get("dice", ""),
        m.get("boundary_f1", ""),
        m.get("precision", ""),
        m.get("recall", ""),
    ])
    csv_str = csv_buf.getvalue()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, arr in [("input_256.png", rgb_256), ("pred_mask.png", pred_mask * 255), ("overlay.png", overlay_rgb)]:
            b = io.BytesIO()
            Image.fromarray(arr).save(b, format="PNG")
            zf.writestr(fname, b.getvalue())
        zf.writestr("summary.json", json_str.encode("utf-8"))
        zf.writestr("metrics.csv", csv_str.encode("utf-8"))

    return zip_buf.getvalue(), json_str, csv_str
