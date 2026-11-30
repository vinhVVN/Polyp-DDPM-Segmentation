"""Real Segmentation XAI: Grad-CAM and Integrated Gradients with strict grad/hook lifecycle."""

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

from ..core.segmentation import preprocess_rgb_for_segmenter

_MODEL_XAI_LOCK = threading.Lock()


@dataclass
class GradCAMResult:
    ok: bool
    cam_norm: Optional[np.ndarray]  # HxW float32 [0, 1]
    target_layer: str
    target_desc: str
    scalar_target_value: float
    raw_min: float
    raw_max: float
    message: str = ""


@dataclass
class IGResult:
    ok: bool
    attr_signed: Optional[np.ndarray]  # HxW float32 signed sum across RGB channels
    vmax: float
    steps: int
    batch_size: int
    baseline_desc: str
    target_desc: str
    convergence_delta: Optional[float]
    message: str = ""


def get_xai_target_layers(architecture: str) -> List[str]:
    """Return meaningful Grad-CAM target layers per architecture."""
    arch = (architecture or "").lower()
    if arch == "unetpp":
        return [
            "decoder.blocks.x_0_4",
            "encoder.layer4",
            "encoder.layer3",
            "decoder.blocks.x_1_3",
        ]
    if arch == "fpn":
        return ["decoder", "encoder.layer4", "encoder.layer3"]
    if arch == "deeplabv3plus":
        return ["decoder", "encoder.layer4", "encoder.layer3"]
    return ["decoder", "encoder"]


def _resolve_layer(model: torch.nn.Module, name: str) -> Optional[torch.nn.Module]:
    cur: Any = model
    for part in name.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return None
    return cur if isinstance(cur, torch.nn.Module) else None


def build_target_region_mask(
    pred_mask: np.ndarray,
    target_mode: str,
    point: Optional[Tuple[int, int]] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
    gt_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Build a detached binary {0, 1} region R for scalar target S_R = sum(z_ij * R_ij) / sum(R)."""
    h, w = pred_mask.shape[:2]
    r = np.zeros((h, w), dtype=np.float32)

    if target_mode == "pixel":
        px, py = point or (w // 2, h // 2)
        px = int(np.clip(px, 0, w - 1))
        py = int(np.clip(py, 0, h - 1))
        r[py, px] = 1.0
        desc = f"Pixel ({px}, {py})"
    elif target_mode == "roi":
        if roi is None:
            return r, "ROI rỗng"
        x0, y0, x1, y1 = roi
        x0, x1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
        y0, y1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
        if x1 > x0 and y1 > y0:
            r[y0:y1, x0:x1] = 1.0
        desc = f"ROI [{x0}:{x1}, {y0}:{y1}]"
    elif target_mode == "pred_polyp":
        r = (np.asarray(pred_mask) > 0).astype(np.float32)
        desc = "Toàn vùng polyp dự đoán"
    elif target_mode == "fp_fn":
        if gt_mask is None:
            return r, "Cần Ground Truth để chọn vùng FP/FN"
        r = ((np.asarray(pred_mask) > 0) ^ (np.asarray(gt_mask) > 0)).astype(np.float32)
        desc = "Vùng sai FP/FN so với GT"
    else:
        desc = f"Unknown target ({target_mode})"

    return r, desc


def compute_gradcam(
    model: torch.nn.Module,
    x_cpu: torch.Tensor,
    target_layer_name: str,
    target_region_r: np.ndarray,
    target_desc: str,
    device: str = "cpu",
) -> GradCAMResult:
    """Compute real Grad-CAM on raw polyp logits using S_R = sum(z * R) / sum(R).

    Runs outside inference_mode, protects shared cached model with a lock,
    preserves eval() mode, and cleans up all hooks and gradients in `finally`.
    """
    r_sum = float(target_region_r.sum())
    if r_sum <= 0.0:
        return GradCAMResult(
            ok=False,
            cam_norm=None,
            target_layer=target_layer_name,
            target_desc=target_desc,
            scalar_target_value=0.0,
            raw_min=0.0,
            raw_max=0.0,
            message="Vùng mục tiêu R đang rỗng (sum(R) = 0). Hãy chọn pixel, ROI hoặc vùng khác.",
        )

    layer = _resolve_layer(model, target_layer_name)
    if layer is None:
        return GradCAMResult(
            ok=False,
            cam_norm=None,
            target_layer=target_layer_name,
            target_desc=target_desc,
            scalar_target_value=0.0,
            raw_min=0.0,
            raw_max=0.0,
            message=f"Không tìm thấy layer '{target_layer_name}' trong mô hình.",
        )

    acts: List[torch.Tensor] = []
    grads: List[torch.Tensor] = []

    def _fwd_hook(_m, _inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        acts.append(t)

    def _bwd_hook(_m, _gin, gout):
        g = gout[0] if isinstance(gout, (tuple, list)) else gout
        grads.append(g)

    with _MODEL_XAI_LOCK:
        was_training = model.training
        model.eval()
        h_f = layer.register_forward_hook(_fwd_hook)
        h_b = layer.register_full_backward_hook(_bwd_hook)
        try:
            with torch.enable_grad():
                x = x_cpu.clone().detach().to(device).requires_grad_(True)
                model.zero_grad(set_to_none=True)
                logits = model(x)  # (1, 1, H, W)
                r_t = torch.from_numpy(target_region_r).to(device=device, dtype=logits.dtype)
                scalar_target = (logits[0, 0] * r_t).sum() / r_t.sum()
                scalar_val = float(scalar_target.detach().cpu().item())
                scalar_target.backward()

            if not acts or not grads:
                return GradCAMResult(
                    ok=False,
                    cam_norm=None,
                    target_layer=target_layer_name,
                    target_desc=target_desc,
                    scalar_target_value=scalar_val,
                    raw_min=0.0,
                    raw_max=0.0,
                    message="Không thu được activation/gradient tại target layer.",
                )

            act = acts[0].detach()
            grad = grads[0].detach()
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam_up = F.interpolate(cam, size=x_cpu.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam_np = cam_up.cpu().numpy().astype(np.float32)

            if not np.isfinite(cam_np).all():
                return GradCAMResult(
                    ok=False,
                    cam_norm=None,
                    target_layer=target_layer_name,
                    target_desc=target_desc,
                    scalar_target_value=scalar_val,
                    raw_min=0.0,
                    raw_max=0.0,
                    message="Grad-CAM chứa giá trị không hữu hạn (NaN/Inf).",
                )

            raw_min, raw_max = float(cam_np.min()), float(cam_np.max())
            if raw_max - raw_min <= 1e-12:
                return GradCAMResult(
                    ok=False,
                    cam_norm=None,
                    target_layer=target_layer_name,
                    target_desc=target_desc,
                    scalar_target_value=scalar_val,
                    raw_min=raw_min,
                    raw_max=raw_max,
                    message="Gradient/CAM tại layer này bằng 0 (không có đóng góp dương hữu hạn).",
                )

            cam_norm = (cam_np - raw_min) / (raw_max - raw_min)
            return GradCAMResult(
                ok=True,
                cam_norm=cam_norm,
                target_layer=target_layer_name,
                target_desc=target_desc,
                scalar_target_value=scalar_val,
                raw_min=raw_min,
                raw_max=raw_max,
            )
        finally:
            h_f.remove()
            h_b.remove()
            model.zero_grad(set_to_none=True)
            if was_training:
                model.train()


def compute_integrated_gradients(
    model: torch.nn.Module,
    rgb_image: np.ndarray,
    x_cpu: torch.Tensor,
    target_region_r: np.ndarray,
    target_desc: str,
    steps: int = 16,
    batch_size: int = 8,
    blur_radius: float = 12.0,
    device: str = "cpu",
    preprocess_profile: str = "imagenet_rgb_[0,1]",
) -> IGResult:
    """Compute signed Integrated Gradients via Captum with a blurred-RGB baseline."""
    r_sum = float(target_region_r.sum())
    if r_sum <= 0.0:
        return IGResult(
            ok=False,
            attr_signed=None,
            vmax=0.0,
            steps=steps,
            batch_size=batch_size,
            baseline_desc=f"GaussianBlur(radius={blur_radius})",
            target_desc=target_desc,
            convergence_delta=None,
            message="Vùng mục tiêu R đang rỗng (sum(R) = 0).",
        )

    from captum.attr import IntegratedGradients

    pil_blur = Image.fromarray(rgb_image).convert("RGB").filter(ImageFilter.GaussianBlur(radius=blur_radius))
    baseline_cpu = preprocess_rgb_for_segmenter(
        np.asarray(pil_blur), image_size=x_cpu.shape[-1], preprocess_profile=preprocess_profile
    )
    baseline_desc = f"Ảnh RGB làm mờ GaussianBlur(radius={blur_radius:.1f}) qua cùng tiền xử lý ({preprocess_profile})"

    with _MODEL_XAI_LOCK:
        was_training = model.training
        model.eval()
        try:
            r_t = torch.from_numpy(target_region_r).to(device=device, dtype=torch.float32)

            def _forward_scalar(inp: torch.Tensor) -> torch.Tensor:
                logits = model(inp)  # (B, 1, H, W)
                return (logits[:, 0] * r_t.unsqueeze(0)).sum(dim=(1, 2)) / r_t.sum()

            ig = IntegratedGradients(_forward_scalar)
            with torch.enable_grad():
                x_in = x_cpu.clone().detach().to(device).requires_grad_(True)
                b_in = baseline_cpu.clone().detach().to(device)
                attr, delta = ig.attribute(
                    x_in,
                    baselines=b_in,
                    n_steps=int(steps),
                    internal_batch_size=int(batch_size),
                    return_convergence_delta=True,
                )

            # Signed channel sum: preserves positive and negative pixel contributions
            attr_sum = attr[0].detach().cpu().sum(dim=0).numpy().astype(np.float32)
            delta_val = float(delta[0].detach().cpu().item()) if delta is not None else None

            if not np.isfinite(attr_sum).all():
                return IGResult(
                    ok=False,
                    attr_signed=None,
                    vmax=0.0,
                    steps=steps,
                    batch_size=batch_size,
                    baseline_desc=baseline_desc,
                    target_desc=target_desc,
                    convergence_delta=delta_val,
                    message="Integrated Gradients chứa giá trị không hữu hạn.",
                )

            vmax = float(np.max(np.abs(attr_sum)))
            return IGResult(
                ok=True,
                attr_signed=attr_sum,
                vmax=vmax,
                steps=int(steps),
                batch_size=int(batch_size),
                baseline_desc=baseline_desc,
                target_desc=target_desc,
                convergence_delta=delta_val,
            )
        finally:
            model.zero_grad(set_to_none=True)
            if was_training:
                model.train()
