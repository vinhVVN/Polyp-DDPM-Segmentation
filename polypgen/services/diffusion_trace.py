"""Diffusion trace rendering, mask inspection, and local condition sensitivity."""

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch

_DIFF_SENS_LOCK = threading.Lock()


@dataclass
class ConditionSensitivityResult:
    ok: bool
    signed_map: Optional[np.ndarray]  # HxW float32 signed d(target)/d(condition)
    vmax: float
    scalar_target_value: float
    target_desc: str
    clamp_used: bool
    timestep: int
    message: str = ""


def inspect_condition_mask(mask_u8: np.ndarray) -> Dict[str, Any]:
    """Compute foreground area, connected components, contour preview, and contract info."""
    bin_u8 = (np.asarray(mask_u8) > 127).astype(np.uint8)
    fg_px = int(bin_u8.sum())
    total_px = int(bin_u8.size)
    fg_pct = 100.0 * fg_px / max(1, total_px)
    num_labels, _ = cv2.connectedComponents(bin_u8, connectivity=8)
    n_components = max(0, int(num_labels) - 1)

    contour_vis = np.stack([bin_u8 * 60] * 3, axis=-1).astype(np.uint8)
    cnts, _ = cv2.findContours(bin_u8 * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_vis, cnts, -1, (20, 184, 166), 2)

    warnings: List[str] = []
    if fg_px == 0:
        warnings.append("Mask hoàn toàn rỗng (0% tiền cảnh) — không thể chạy sinh ảnh.")
    elif fg_pct > 95.0:
        warnings.append("Mask phủ >95% khung hình — vùng nền còn lại rất nhỏ.")

    return {
        "fg_pixels": fg_px,
        "fg_pct": fg_pct,
        "num_components": n_components,
        "contour_vis": contour_vis,
        "condition_shape": (1, 3, bin_u8.shape[0], bin_u8.shape[1]),
        "condition_range": "{-1.0, +1.0} (3 kênh lặp lại)",
        "warnings": warnings,
    }


def tensor_to_display_rgb(
    tensor_3chw: np.ndarray,
    kind: str = "image",
    auto_contrast: bool = False,
) -> Tuple[np.ndarray, str]:
    """Convert a 3xHxW float32 diffusion tensor to uint8 RGB with an explicit mapping label.

    - `image` (x_t, x0_clipped, x_next): fixed [-1, 1] -> [0, 255] unless auto_contrast=True.
    - `noise` (epsilon_pred, initial_noise): symmetric [-3, +3] -> [0, 255] (never raw [0,1]).
    """
    arr = np.asarray(tensor_3chw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3:
        hwc = np.transpose(arr, (1, 2, 0))
    else:
        hwc = arr

    if auto_contrast:
        vmin, vmax = float(hwc.min()), float(hwc.max())
        if vmax - vmin > 1e-8:
            scaled = (hwc - vmin) / (vmax - vmin)
        else:
            scaled = np.zeros_like(hwc)
        return np.clip(scaled * 255.0, 0, 255).astype(np.uint8), f"Auto-contrast [{vmin:.2f} .. {vmax:.2f}] -> [0, 255]"

    if kind == "noise":
        scale = 3.0
        scaled = np.clip((hwc + scale) / (2.0 * scale), 0.0, 1.0)
        return (scaled * 255.0).astype(np.uint8), "Ánh xạ cố định [-3.0, +3.0] -> [0, 255]"

    scaled = np.clip((hwc + 1.0) * 0.5, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8), "Ánh xạ cố định [-1.0, +1.0] -> [0, 255]"


def compute_local_condition_sensitivity(
    diff: Any,
    x_t_3hw: np.ndarray,
    timestep: int,
    condition_mask_u8: np.ndarray,
    roi: Tuple[int, int, int, int],
    clamp_x0: bool = True,
    device: str = "cpu",
) -> ConditionSensitivityResult:
    """Compute d(target)/d(condition_scalar) at a single captured timestep with x_t & weights fixed.

    Because the 3-channel condition tensor is a repeat of a single binary mask variable,
    we parameterize `cond_1ch` (1, 1, H, W) with `requires_grad=True` and repeat it 3x,
    so PyTorch autograd sums gradients across all 3 repeated channels properly.
    """
    h, w = condition_mask_u8.shape[:2]
    x0, y0, x1, y1 = roi
    x0, x1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
    y0, y1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return ConditionSensitivityResult(
            ok=False,
            signed_map=None,
            vmax=0.0,
            scalar_target_value=0.0,
            target_desc="ROI rỗng",
            clamp_used=clamp_x0,
            timestep=timestep,
            message="ROI đầu ra rỗng.",
        )

    roi_mask = np.zeros((h, w), dtype=np.float32)
    roi_mask[y0:y1, x0:x1] = 1.0

    cond_base = ((condition_mask_u8 > 127).astype(np.float32) * 2.0 - 1.0)[None, None]  # (1, 1, H, W)
    target_desc = (
        f"Độ sáng trung bình của x0_estimate ({'sau clamp [-1,1]' if clamp_x0 else 'trước clamp'}) "
        f"trong ROI [{x0}:{x1}, {y0}:{y1}] tại t={timestep}"
    )

    with _DIFF_SENS_LOCK:
        was_training = diff.training
        diff.eval()
        try:
            with torch.enable_grad():
                x_t = torch.from_numpy(np.asarray(x_t_3hw, dtype=np.float32)).unsqueeze(0).to(device)
                t_tensor = torch.full((1,), int(timestep), device=device, dtype=torch.long)
                cond_1ch = torch.from_numpy(cond_base).to(device).requires_grad_(True)
                cond_3ch = cond_1ch.repeat(1, 3, 1, 1)

                diff.zero_grad(set_to_none=True)
                eps = diff.denoise_fn(torch.cat([x_t, cond_3ch], dim=1), t_tensor)
                x0_est = diff.predict_start_from_noise(x_t, t=t_tensor, noise=eps)
                if clamp_x0:
                    x0_est = x0_est.clamp(-1.0, 1.0)

                x0_01 = (x0_est + 1.0) * 0.5
                luma = 0.299 * x0_01[0, 0] + 0.587 * x0_01[0, 1] + 0.114 * x0_01[0, 2]
                r_t = torch.from_numpy(roi_mask).to(device=device, dtype=luma.dtype)
                scalar_target = (luma * r_t).sum() / r_t.sum()
                scalar_val = float(scalar_target.detach().cpu().item())
                scalar_target.backward()

            if cond_1ch.grad is None:
                return ConditionSensitivityResult(
                    ok=False,
                    signed_map=None,
                    vmax=0.0,
                    scalar_target_value=scalar_val,
                    target_desc=target_desc,
                    clamp_used=clamp_x0,
                    timestep=timestep,
                    message="Không thu được gradient theo biến condition.",
                )

            grad_np = cond_1ch.grad[0, 0].detach().cpu().numpy().astype(np.float32)
            if not np.isfinite(grad_np).all():
                return ConditionSensitivityResult(
                    ok=False,
                    signed_map=None,
                    vmax=0.0,
                    scalar_target_value=scalar_val,
                    target_desc=target_desc,
                    clamp_used=clamp_x0,
                    timestep=timestep,
                    message="Gradient chứa giá trị không hữu hạn (NaN/Inf).",
                )

            vmax = float(np.max(np.abs(grad_np)))
            if vmax <= 1e-12:
                return ConditionSensitivityResult(
                    ok=False,
                    signed_map=None,
                    vmax=0.0,
                    scalar_target_value=scalar_val,
                    target_desc=target_desc,
                    clamp_used=clamp_x0,
                    timestep=timestep,
                    message=(
                        "Gradient bằng 0 (có thể do clamp([-1, 1]) bão hòa tại ROI này). "
                        "Hãy thử tắt clamp hoặc chọn timestep khác."
                    ),
                )

            return ConditionSensitivityResult(
                ok=True,
                signed_map=grad_np,
                vmax=vmax,
                scalar_target_value=scalar_val,
                target_desc=target_desc,
                clamp_used=clamp_x0,
                timestep=timestep,
            )
        finally:
            diff.zero_grad(set_to_none=True)
            if was_training:
                diff.train()


def build_generation_summary_md(
    results: List[Any],
    proxy_rows: Optional[List[Dict[str, Any]]] = None,
    notes: str = "",
) -> str:
    """Build a factual, template-based run summary from real computed numbers (no LLM)."""
    r0 = results[0]
    fg_pct = 100.0 * float((r0.mask > 127).mean())
    lines = [
        f"# Tóm tắt lượt sinh ảnh Polyp-DDPM (`{r0.recipe_id}`)",
        "",
        f"- **Model:** `{r0.model_id}` (`ckpt={r0.checkpoint_sha256[:12]}...`)",
        f"- **Provenance:** `{r0.provenance.value}` | **Device:** `{r0.device}`",
        f"- **Condition Mask:** 256×256, diện tích tiền cảnh `{fg_pct:.2f}%`",
        f"- **Số seed:** {len(results)} ({', '.join(str(r.seed) for r in results)})",
        f"- **Độ trễ trung bình:** {np.mean([r.latency_ms for r in results]) / 1000.0:.2f} s/ảnh",
        "",
    ]
    if proxy_rows:
        lines.append("## Kiểm tra Nhất quán với Điều kiện (Mask-Consistency Proxy)")
        lines.append("| Seed | Proxy IoU | Proxy Dice | Proxy Boundary F1 | Trạng thái |")
        lines.append("| :--- | :---: | :---: | :---: | :--- |")
        for row in proxy_rows:
            lines.append(
                f"| {row['Seed']} | {row['Proxy IoU']:.4f} | {row['Proxy Dice']:.4f} | {row['Proxy Boundary F1']:.4f} | {row['Status']} |"
            )
        lines.append("")
        lines.append("> Lưu ý: Đây là proxy đo độ nhất quán hình dạng với mask điều kiện, không phải hiệu năng downstream hay đánh giá giải phẫu.")
        lines.append("")
    if notes.strip():
        lines.append("## Ghi chú người dùng")
        lines.append(notes.strip())
    return "\n".join(lines)
