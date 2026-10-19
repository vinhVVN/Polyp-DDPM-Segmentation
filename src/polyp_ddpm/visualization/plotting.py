"""Matplotlib plotting utilities designed for clear, direct inline presentation."""

from io import BytesIO
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display, Image as InlineImage
import pandas as pd


def show_inline(fig: plt.Figure, dpi: int = 130) -> None:
    """Hiển thị figure trực tiếp inline trong notebook dưới dạng PNG và giải phóng bộ nhớ."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    display(InlineImage(data=buffer.getvalue()))
    plt.close(fig)


def plot_loss_curve(
    history_df: pd.DataFrame,
    title: str = "Đường cong huấn luyện",
    metric: str = "loss",
    step_col: str = "step",
    smooth_window: int = 5,
) -> plt.Figure:
    """Vẽ đường cong loss và đường cong được làm mịn theo số update step."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    if history_df.empty or metric not in history_df.columns:
        ax.text(0.5, 0.5, "Chưa có dữ liệu log", ha="center", va="center")
        return fig

    steps = history_df[step_col]
    vals = history_df[metric]
    ax.plot(steps, vals, alpha=0.35, color="steelblue", label=f"{metric} thực tế")
    if len(vals) >= smooth_window:
        smoothed = vals.rolling(smooth_window, min_periods=1).mean()
        ax.plot(steps, smoothed, color="crimson", lw=1.8, label=f"{metric} (làm mịn MA-{smooth_window})")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Số bước cập nhật (Update Step)")
    ax.set_ylabel(metric.capitalize())
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def show_image_mask_pairs(
    records: List[Dict[str, Any]],
    sample_ids: Optional[List[str]] = None,
    size: int = 256,
    n_samples: int = 3,
) -> plt.Figure:
    """Vẽ đối chiếu ảnh nội soi thật, mặt nạ nhãn và lớp phủ (overlay)."""
    rec_dict = {r["id"]: r for r in records}
    target_ids = sample_ids or [records[i]["id"] for i in range(min(n_samples, len(records)))]

    fig, axes = plt.subplots(len(target_ids), 3, figsize=(9, 3 * len(target_ids)))
    if len(target_ids) == 1:
        axes = np.expand_dims(axes, 0)

    for row_idx, sid in enumerate(target_ids):
        rec = rec_dict.get(sid, records[0])
        with Image.open(rec["image"]) as h:
            img = h.convert("RGB").resize((size, size))
        with Image.open(rec["mask"]) as h:
            mask = h.convert("L").resize((size, size))

        img_arr = np.asarray(img)
        mask_arr = np.asarray(mask) > 127

        overlay = img_arr.copy()
        overlay[mask_arr, 0] = np.clip(overlay[mask_arr, 0].astype(int) + 100, 0, 255)

        axes[row_idx, 0].imshow(img_arr)
        axes[row_idx, 0].set_title(f"Ảnh RGB: {sid}", fontsize=9)
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(mask_arr, cmap="gray")
        axes[row_idx, 1].set_title("Mặt nạ tổn thương", fontsize=9)
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title("Overlay nhãn giải phẫu", fontsize=9)
        axes[row_idx, 2].axis("off")

    fig.tight_layout()
    return fig


def plot_diffusion_trace(frames: List[Tuple[Any, str]]) -> plt.Figure:
    """Vẽ chuỗi các bước khử nhiễu ngược (reverse diffusion trajectory)."""
    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]
    for idx, (frame, title) in enumerate(frames):
        if hasattr(frame, "permute"):
            arr = frame.permute(1, 2, 0).numpy()
        else:
            arr = np.asarray(frame)
        if arr.min() < 0:
            arr = (arr + 1.0) / 2.0
        arr = np.clip(arr, 0.0, 1.0)
        axes[idx].imshow(arr)
        axes[idx].set_title(title, fontsize=8)
        axes[idx].axis("off")
    fig.tight_layout()
    return fig


def show_gallery(
    gallery_df: pd.DataFrame,
    n_cases: int = 3,
    title: str = "Đối chiếu ảnh sinh và ảnh thật",
) -> plt.Figure:
    """Hiển thị hàng đối chiếu trực quan giữa ảnh thật, mask và các kết quả sinh nhân tạo."""
    if gallery_df.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "Chưa có ảnh trong gallery", ha="center", va="center")
        return fig

    rows = gallery_df.head(n_cases)
    cols = ["real", "mask", "image"]
    titles = ["Ảnh thật (Real)", "Mặt nạ (Mask)", "Ảnh sinh (Synthetic)"]

    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3 * len(cols), 3 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)

    for r_idx, (_, r) in enumerate(rows.iterrows()):
        for c_idx, c_name in enumerate(cols):
            path = r.get(c_name)
            if path and Path(path).exists():
                img = Image.open(path)
                axes[r_idx, c_idx].imshow(img, cmap="gray" if c_name == "mask" else None)
            else:
                axes[r_idx, c_idx].text(0.5, 0.5, "Không tìm thấy file", ha="center", va="center")
            axes[r_idx, c_idx].axis("off")
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(titles[c_idx], fontsize=10, fontweight="bold")

    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    return fig


def show_cropped_comparison(
    real_img: np.ndarray,
    color_img: np.ndarray,
    v2_img: np.ndarray,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> plt.Figure:
    """Crop phóng đại vùng biên polyp để so sánh độ tự nhiên giữa các giai đoạn refiner."""
    if crop_box:
        y1, y2, x1, x2 = crop_box
        c_real = real_img[y1:y2, x1:x2]
        c_color = color_img[y1:y2, x1:x2]
        c_v2 = v2_img[y1:y2, x1:x2]
    else:
        c_real, c_color, c_v2 = real_img, color_img, v2_img

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(c_real)
    axes[0].set_title("Ảnh thật (Tham chiếu)", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(c_color)
    axes[1].set_title("Sau sửa màu (Color LUT)", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(c_v2)
    axes[2].set_title("Sau Refiner v2.1 (Bảo vệ biên)", fontsize=9)
    axes[2].axis("off")

    fig.tight_layout()
    return fig


def show_segmentation_prediction(
    real_img: Union[np.ndarray, Image.Image],
    mask_gt: Union[np.ndarray, Image.Image],
    prob_map: np.ndarray,
    threshold: float = 0.5,
    title_prefix: str = "",
) -> plt.Figure:
    """Hiển thị đối chiếu 4 khung hình: Ảnh thật, Ground truth, Probability map, Binary prediction."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(real_img)
    axes[0].set_title(f"{title_prefix}Ảnh thật (Real)", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(mask_gt, cmap="gray")
    axes[1].set_title("Ground truth", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(prob_map, vmin=0, vmax=1, cmap="viridis")
    axes[2].set_title("Probability Map", fontsize=9)
    axes[2].axis("off")

    axes[3].imshow(prob_map >= threshold, cmap="gray")
    axes[3].set_title(f"Prediction (p >= {threshold})", fontsize=9)
    axes[3].axis("off")

    fig.tight_layout()
    return fig


def plot_downstream_loss_curves(
    loss_frames: Dict[str, pd.DataFrame],
    title: str = "Đường cong huấn luyện Dice loss các mô hình Downstream (100 Epochs)",
) -> plt.Figure:
    """Vẽ đường cong Dice loss của các kiến trúc downstream qua 100 epoch."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name, frame in sorted(loss_frames.items()):
        if not frame.empty and "loss" in frame.columns and "samples" in frame.columns:
            epoch_loss = frame.assign(weighted=frame.loss * frame.samples).groupby("epoch").agg(
                weighted=("weighted", "sum"), n=("samples", "sum")
            )
            ax.plot(epoch_loss.index, epoch_loss.weighted / epoch_loss.n, label=name)

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean training Dice loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    if ax.lines:
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_low_data_budget_iou(
    actual_df: pd.DataFrame,
    budgets: List[int] = [100, 300],
) -> Dict[str, plt.Figure]:
    """Vẽ biểu đồ error bar (mean ± std qua 3 seeds) của Dataset IoU theo ngân sách R100/R300 tách riêng theo từng dataset."""
    figs = {}
    for dataset, frame in actual_df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 3))
        for arm, part in frame.groupby("arm"):
            values = part.groupby("r").dataset_iou.agg(["mean", "std"])
            ax.errorbar(values.index, values["mean"], yerr=values["std"], marker="o", capsize=4, label=arm)
        ax.set(xlabel="Số ảnh thật downstream (Budget R)", ylabel="Dataset IoU", title=f"Dataset IoU vs Budget: {dataset}")
        ax.set_xticks(budgets)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(frameon=True)
        fig.tight_layout()
        figs[dataset] = fig
    return figs


def plot_low_data_deltas(
    deltas_summary_df: pd.DataFrame,
    metric: str = "dataset_iou",
) -> plt.Figure:
    """Vẽ biểu đồ cột thể hiện độ lệch mean delta (mixed - real_matched) kèm độ lệch chuẩn qua 3 seed."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sub = deltas_summary_df[
        (deltas_summary_df["metric"] == metric) &
        (deltas_summary_df["contrast"] == "mixed - real_matched")
    ].copy()

    if sub.empty:
        ax.text(0.5, 0.5, "Không có dữ liệu contrast mixed - real_matched", ha="center", va="center")
        return fig

    datasets = sorted(sub["dataset"].unique())
    x = np.arange(len(datasets))
    width = 0.35

    for idx, r in enumerate([100, 300]):
        r_sub = sub[sub["r"] == r].set_index("dataset").reindex(datasets)
        means = r_sub["mean"].values * 100.0  # chuyển sang điểm phần trăm
        stds = r_sub["std"].values * 100.0
        offset = (idx - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=f"Ngân sách R{r}")

    ax.axhline(0, color="gray", linestyle="--", lw=0.8)
    ax.set_ylabel(f"Delta {metric} (Điểm phần trăm, pp)")
    ax.set_title(f"Hiệu quả tăng cường đối chứng công bằng: mixed - real_matched ({metric})", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    return fig

