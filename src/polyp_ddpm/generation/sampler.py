"""Reverse diffusion sampling strategies: full 250-step and protected 120-step refiners."""

from typing import Dict, Any, Tuple, List, Optional
import torch
import torch.nn.functional as F

from ..common import fixed_seed
from ..refinement.color import rgb_to_lab, lab_to_rgb, lab_moments
from ..refinement.degradation import protection_regions


def low_pass(x: torch.Tensor, side: int = 32) -> torch.Tensor:
    """Bộ lọc thông thấp (low-pass filter) làm mịn không gian bằng nội suy song tuyến tính."""
    side = max(1, min(side, x.shape[-1], x.shape[-2]))
    small = F.interpolate(
        x, size=(side, side), mode="bilinear", align_corners=False, antialias=True
    )
    return F.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)


def palette_chroma_only(image: torch.Tensor, reference: torch.Tensor, strength: float = 0.25) -> torch.Tensor:
    """Chỉ dịch chuyển các kênh màu sắc a*, b* theo bảng màu tham chiếu, không can thiệp độ sáng L*."""
    lab = rgb_to_lab(image)
    a = lab_moments(image)
    b = lab_moments(reference)
    shift = (b[:, 1:3] - a[:, 1:3]).clamp(-0.08, 0.08)[:, :, None, None]
    corrected = torch.cat([lab[:, :1], lab[:, 1:3] + float(strength) * shift], dim=1)
    return lab_to_rgb(corrected).clamp(0.0, 1.0)


DEFAULT_FULL_TRACE_TIMESTEPS = (249, 224, 199, 174, 149, 124, 99, 74, 49, 24, 9, 0)
DEFAULT_PROTECTED_TRACE_TIMESTEPS = (119, 99, 79, 59, 39, 19, 9, 0)


def _tensor_to_preview_u8(t_3hw: torch.Tensor, size: int = 80) -> Any:
    """Downsample a [-1, 1] (3, H, W) tensor to compact (size, size, 3) uint8 RGB preview."""
    small = F.interpolate(
        t_3hw.unsqueeze(0).float(), size=(size, size), mode="bilinear", align_corners=False
    )[0]
    return ((small.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def full_reverse(
    diff: Any,
    condition: torch.Tensor,
    seed: int,
    trace: bool = False,
    trace_timesteps: Optional[List[int]] = None,
    return_trace_data: bool = False,
) -> Any:
    """Quỹ đạo khuếch tán ngược đầy đủ 250 bước từ nhiễu Gauss trắng N(0, I).
    
    Đầu vào:
    - condition: mặt nạ polyp điều kiện 3 kênh {-1, +1}
    - seed: hạt giống sinh ngẫu nhiên
    - trace: lưu vết các mốc thời gian t = 199, 149, 99, 49, 0 để vẽ minh họa
    - return_trace_data: nếu True, trả thêm dict `trace_data` chứa x_t, epsilon_pred, x0_estimate tại các mốc thưa
      và `all_previews` (80x80 uint8 RGB) cho trạng thái khởi tạo + toàn bộ T bước cập nhật thực.
    """
    from ..models.diffusion import noise_like

    diff.eval()
    device = condition.device
    frames = []
    target_steps = set(trace_timesteps) if trace_timesteps is not None else set(DEFAULT_FULL_TRACE_TIMESTEPS)
    trace_records: List[Dict[str, Any]] = []
    all_previews: List[Tuple[Any, str]] = []
    initial_noise_cpu: Optional[torch.Tensor] = None

    with fixed_seed(seed, device):
        x = torch.randn(condition.shape, device=device)
        if return_trace_data:
            initial_noise_cpu = x[0].detach().cpu().clone()
            all_previews.append((_tensor_to_preview_u8(x[0]), f"Init (t={diff.num_timesteps})"))
        if trace:
            frames.append((x[0].cpu(), "Khởi tạo nhiễu Gauss (t=250)"))
        total_steps = int(diff.num_timesteps)
        for update_idx, timestep in enumerate(reversed(range(total_steps)), start=1):
            t = torch.full((len(x),), timestep, device=device, dtype=torch.long)
            if return_trace_data:
                eps_pred = diff.denoise_fn(torch.cat([x, condition], 1), t)
                x0_raw = diff.predict_start_from_noise(x, t=t, noise=eps_pred)
                x0_clipped = x0_raw.clamp(-1.0, 1.0)
                model_mean, _, model_log_variance = diff.q_posterior(
                    x_start=x0_clipped, x_t=x, t=t, c=condition
                )
                noise = noise_like(x.shape, device, False)
                nonzero_mask = (1 - (t == 0).float()).reshape(len(x), *((1,) * (len(x.shape) - 1)))
                x_next = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
                all_previews.append((_tensor_to_preview_u8(x_next[0]), f"t={timestep}"))

                if timestep in target_steps:
                    x_before_cpu = x[0].detach().cpu().float()
                    eps_cpu = eps_pred[0].detach().cpu().float()
                    x0_raw_cpu = x0_raw[0].detach().cpu().float()
                    x0_clip_cpu = x0_clipped[0].detach().cpu().float()
                    x_after_cpu = x_next[0].detach().cpu().float()
                    alpha_bar = float(diff.alphas_cumprod[timestep].detach().cpu().item())
                    delta_rms = float(torch.sqrt(torch.mean((x_after_cpu - x_before_cpu) ** 2)).item())
                    trace_records.append(
                        {
                            "update_idx": update_idx,
                            "timestep": int(timestep),
                            "alpha_bar": alpha_bar,
                            "x_t": x_before_cpu.numpy(),
                            "epsilon_pred": eps_cpu.numpy(),
                            "x0_raw": x0_raw_cpu.numpy(),
                            "x0_clipped": x0_clip_cpu.numpy(),
                            "x_next": x_after_cpu.numpy(),
                            "stats": {
                                "x_t_mean": float(x_before_cpu.mean()),
                                "x_t_std": float(x_before_cpu.std()),
                                "eps_mean": float(eps_cpu.mean()),
                                "eps_std": float(eps_cpu.std()),
                                "x0_raw_min": float(x0_raw_cpu.min()),
                                "x0_raw_max": float(x0_raw_cpu.max()),
                                "delta_rms": delta_rms,
                            },
                        }
                    )
                x = x_next
            else:
                x = diff.p_sample(x, t, condition_tensors=condition)

            if trace and timestep in [199, 149, 99, 49, 0]:
                frames.append((x[0].cpu(), f"Sau bước t={timestep}"))

    out = (x + 1.0).div(2.0).clamp(0.0, 1.0)
    if not return_trace_data:
        return out, frames

    trace_payload = {
        "schema_version": "1.2.0",
        "recipe_id": "full_reverse_250",
        "seed": int(seed),
        "num_timesteps": int(diff.num_timesteps),
        "captured_timesteps": [r["timestep"] for r in trace_records],
        "initial_noise": initial_noise_cpu.numpy() if initial_noise_cpu is not None else None,
        "all_previews": all_previews,
        "records": trace_records,
    }
    return out, frames, trace_payload


@torch.no_grad()
def protected_reverse(
    diff: Any,
    reference: torch.Tensor,
    condition: torch.Tensor,
    steps: int,
    seed: int,
    cfg: Dict[str, Any],
    palette: Optional[torch.Tensor] = None,
    trace_timesteps: Optional[List[int]] = None,
    return_trace_data: bool = False,
) -> Any:
    """Lấy mẫu ngược có bảo vệ cấu trúc polyp và biên phân đoạn (partial 120 steps).
    
    Đặc điểm then chốt:
    - Bắt đầu từ trạng thái nhiễu một phần (t = steps - 1) thay vì t=250.
    - Duy trì mỏ neo thô (coarse anchor) cho vùng polyp tiền cảnh.
    - Giải phóng hoàn toàn nền ở các bước cuối để tạo kết cấu tự nhiên.
    - Điều chỉnh màu sắc cuối cùng bằng palette_chroma_only.
    """
    diff.eval()
    if not (1 <= steps <= diff.num_timesteps):
        raise ValueError(f"Số bước reverse không hợp lệ: {steps} (tổng bước {diff.num_timesteps})")

    clean = reference * 2.0 - 1.0
    gen = torch.Generator(device=reference.device).manual_seed(int(seed))
    noise = torch.randn(clean.shape, device=clean.device, generator=gen)
    ts = torch.full((len(clean),), steps - 1, device=clean.device, dtype=torch.long)
    x = diff.q_sample(clean, ts, noise)
    partial_noisy_cpu = x[0].detach().cpu().float().numpy() if return_trace_data else None
    all_previews: List[Tuple[Any, str]] = []
    if return_trace_data:
        all_previews.append((_tensor_to_preview_u8(x[0]), f"Init (t={steps - 1})"))

    mask, band, protected = protection_regions(condition, cfg)
    side = 32 if reference.shape[-1] >= 32 else 4

    release_steps = cfg.get("release_last_steps", 20)
    low_side = cfg.get("low_side", 8)
    fg_anchor = cfg.get("foreground_anchor", 0.4)
    fg_floor = cfg.get("foreground_floor", 0.1)
    boundary_floor = cfg.get("boundary_floor", 0.1)
    bg_anchor = cfg.get("background_anchor", 0.2)
    chroma_strength = cfg.get("chroma_strength", 0.25)

    target_steps = set(trace_timesteps) if trace_timesteps is not None else set(DEFAULT_PROTECTED_TRACE_TIMESTEPS)
    trace_records: List[Dict[str, Any]] = []

    for update_idx, t in enumerate(reversed(range(steps)), start=1):
        ts = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        x_in_cpu = x[0].detach().cpu().float() if (return_trace_data and t in target_steps) else None
        eps = diff.denoise_fn(torch.cat([x, condition], 1), ts)
        x0_raw = diff.predict_start_from_noise(x, ts, eps)
        x0 = x0_raw.clamp(-1.0, 1.0)
        mean, _, logvar = diff.q_posterior(x0, x, ts)
        z = torch.randn(x.shape, device=x.device, generator=gen)
        x = mean + (t > 0) * (0.5 * logvar).exp() * z

        fade = max(
            0.0,
            (t - release_steps) / max(steps - 1 - release_steps, 1),
        )
        alpha = diff.alphas_cumprod[t - 1] if t else x.new_tensor(1.0)
        ref = alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise

        coarse_delta = low_pass(ref, side) - low_pass(x, side)
        bg_delta = low_pass(ref, low_side) - low_pass(x, low_side)
        fg_strength = fade * fg_anchor + (1.0 - fade) * fg_floor
        guard_strength = (1.0 - fade) * boundary_floor
        weight = (fg_strength * mask + guard_strength * band).clamp(0.0, 1.0)

        x_before_anchor_cpu = x[0].detach().cpu().float() if (return_trace_data and t in target_steps) else None
        # Cập nhật trạng thái x với hướng dẫn mỏ neo
        x = x + weight * coarse_delta + fade * bg_anchor * (1.0 - protected) * bg_delta
        if return_trace_data:
            all_previews.append((_tensor_to_preview_u8(x[0]), f"t={t}"))

        if return_trace_data and t in target_steps:
            x_after_anchor_cpu = x[0].detach().cpu().float()
            eps_cpu = eps[0].detach().cpu().float()
            x0_raw_cpu = x0_raw[0].detach().cpu().float()
            x0_clip_cpu = x0[0].detach().cpu().float()
            alpha_bar = float(diff.alphas_cumprod[t].detach().cpu().item())
            trace_records.append(
                {
                    "update_idx": update_idx,
                    "timestep": int(t),
                    "alpha_bar": alpha_bar,
                    "fade": float(fade),
                    "fg_strength": float(fg_strength),
                    "guard_strength": float(guard_strength),
                    "weight_map": weight[0, 0].detach().cpu().float().numpy(),
                    "x_t": x_in_cpu.numpy(),
                    "epsilon_pred": eps_cpu.numpy(),
                    "x0_raw": x0_raw_cpu.numpy(),
                    "x0_clipped": x0_clip_cpu.numpy(),
                    "x_before_anchor": x_before_anchor_cpu.numpy(),
                    "x_after_anchor": x_after_anchor_cpu.numpy(),
                    "x_next": x_after_anchor_cpu.numpy(),
                    "stats": {
                        "x_t_mean": float(x_in_cpu.mean()),
                        "x_t_std": float(x_in_cpu.std()),
                        "eps_mean": float(eps_cpu.mean()),
                        "eps_std": float(eps_cpu.std()),
                        "x0_raw_min": float(x0_raw_cpu.min()),
                        "x0_raw_max": float(x0_raw_cpu.max()),
                        "anchor_delta_rms": float(torch.sqrt(torch.mean((x_after_anchor_cpu - x_before_anchor_cpu) ** 2)).item()),
                    },
                }
            )

    out = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    ref_pal = reference if palette is None else palette
    final_out = palette_chroma_only(out, ref_pal, chroma_strength)

    if not return_trace_data:
        return final_out

    a_mom = lab_moments(out)
    b_mom = lab_moments(ref_pal)
    shift_ab = (b_mom[:, 1:3] - a_mom[:, 1:3]).clamp(-0.08, 0.08)[0].detach().cpu().numpy().tolist()

    trace_payload = {
        "schema_version": "1.2.0",
        "recipe_id": "protected_reverse_120",
        "seed": int(seed),
        "steps": int(steps),
        "captured_timesteps": [r["timestep"] for r in trace_records],
        "partial_noisy_init": partial_noisy_cpu,
        "all_previews": all_previews,
        "protection_masks": {
            "foreground": mask[0, 0].detach().cpu().float().numpy(),
            "boundary_band": band[0, 0].detach().cpu().float().numpy(),
            "protected": protected[0, 0].detach().cpu().float().numpy(),
        },
        "before_chroma": out[0].detach().cpu().float().numpy(),
        "after_chroma": final_out[0].detach().cpu().float().numpy(),
        "chroma_shift_ab": [float(chroma_strength) * float(v) for v in shift_ab],
        "chroma_strength": float(chroma_strength),
        "records": trace_records,
    }
    return final_out, trace_payload
