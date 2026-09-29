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


@torch.no_grad()
def full_reverse(
    diff: Any,
    condition: torch.Tensor,
    seed: int,
    trace: bool = False,
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, str]]]:
    """Quỹ đạo khuếch tán ngược đầy đủ 250 bước từ nhiễu Gauss trắng N(0, I).
    
    Đầu vào:
    - condition: mặt nạ polyp điều kiện 3 kênh {-1, +1}
    - seed: hạt giống sinh ngẫu nhiên
    - trace: lưu vết các mốc thời gian t = 199, 149, 99, 49, 0 để vẽ minh họa
    Trả về: ảnh RGB [0, 1] và danh sách frame vết nếu trace=True.
    """
    diff.eval()
    device = condition.device
    frames = []
    with fixed_seed(seed, device):
        x = torch.randn(condition.shape, device=device)
        if trace:
            frames.append((x[0].cpu(), "Khởi tạo nhiễu Gauss (t=250)"))
        for timestep in reversed(range(diff.num_timesteps)):
            t = torch.full((len(x),), timestep, device=device, dtype=torch.long)
            x = diff.p_sample(x, t, condition_tensors=condition)
            if trace and timestep in [199, 149, 99, 49, 0]:
                frames.append((x[0].cpu(), f"Sau bước t={timestep}"))
    return (x + 1.0).div(2.0).clamp(0.0, 1.0), frames


@torch.no_grad()
def protected_reverse(
    diff: Any,
    reference: torch.Tensor,
    condition: torch.Tensor,
    steps: int,
    seed: int,
    cfg: Dict[str, Any],
    palette: Optional[torch.Tensor] = None,
) -> torch.Tensor:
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

    mask, band, protected = protection_regions(condition, cfg)
    side = 32 if reference.shape[-1] >= 32 else 4

    release_steps = cfg.get("release_last_steps", 20)
    low_side = cfg.get("low_side", 8)
    fg_anchor = cfg.get("foreground_anchor", 0.4)
    fg_floor = cfg.get("foreground_floor", 0.1)
    boundary_floor = cfg.get("boundary_floor", 0.1)
    bg_anchor = cfg.get("background_anchor", 0.2)
    chroma_strength = cfg.get("chroma_strength", 0.25)

    for t in reversed(range(steps)):
        ts = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        eps = diff.denoise_fn(torch.cat([x, condition], 1), ts)
        x0 = diff.predict_start_from_noise(x, ts, eps).clamp(-1.0, 1.0)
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

        # Cập nhật trạng thái x với hướng dẫn mỏ neo
        x = x + weight * coarse_delta + fade * bg_anchor * (1.0 - protected) * bg_delta

    out = ((x + 1.0) / 2.0).clamp(0.0, 1.0)
    ref_pal = reference if palette is None else palette
    return palette_chroma_only(out, ref_pal, chroma_strength)
