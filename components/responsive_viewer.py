"""Role-based bounded image cards, thumbnail strips, contact sheets, and card-bound legends."""

import base64
import io
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import streamlit as st


def _img_to_b64(image: np.ndarray) -> str:
    pil_img = Image.fromarray(np.asarray(image, dtype=np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def colorbar_html(kind: str, vmin: float = 0.0, vmax: float = 1.0, note: str = "") -> str:
    """Return HTML for a colorbar/legend strictly bounded inside its parent card."""
    if kind == "probability":
        grad = "linear-gradient(90deg, #000004, #57106e, #bb3754, #f98e09, #fcffa4)"
        label = f"Xác suất sigmoid [{vmin:.2f} → {vmax:.2f}]"
    elif kind == "logits":
        grad = "linear-gradient(90deg, #1d4ed8 0%, #f8fafc 50%, #dc2626 100%)"
        label = f"Logits z [{vmin:+.2f} → {vmax:+.2f}]"
    elif kind == "gradcam":
        grad = "linear-gradient(90deg, #0f172a, #1d4ed8, #10b981, #f59e0b, #ef4444)"
        label = f"Grad-CAM [{vmin:.2f} → {vmax:.2f}]"
    elif kind == "signed":
        grad = "linear-gradient(90deg, #1d4ed8 0%, #f8fafc 50%, #dc2626 100%)"
        label = f"Signed IG [{vmin:+.4f} | 0 | {vmax:+.4f}]"
    elif kind == "error":
        return (
            '<div class="legend-box">'
            '<span class="leg-item"><i style="background:#10B981;"></i>TP</span>'
            '<span class="leg-item"><i style="background:#EF4444;"></i>FP</span>'
            '<span class="leg-item"><i style="background:#F59E0B;"></i>FN</span>'
            '<span class="leg-item"><i style="background:#0F172A;"></i>TN</span>'
            "</div>"
        )
    else:
        return ""

    extra = f'<div class="legend-note">{note}</div>' if note else ""
    return (
        f'<div class="colorbar-box">'
        f'<div class="colorbar-label">{label}</div>'
        f'<div class="colorbar-bar" style="background:{grad};"></div>'
        f"{extra}</div>"
    )


def render_bounded_image(
    image: np.ndarray,
    caption: str = "",
    max_width_px: int = 320,
    border_color: str = "#334155",
    legend_kind: Optional[str] = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
    legend_note: str = "",
) -> None:
    """Render an image inside a bounded card with optional card-width colorbar."""
    b64 = _img_to_b64(image)
    cap_html = f'<div class="img-frame-cap">{caption}</div>' if caption else ""
    leg_html = colorbar_html(legend_kind, vmin=vmin, vmax=vmax, note=legend_note) if legend_kind else ""
    st.markdown(
        f'<div style="max-width:{max_width_px}px;width:100%;margin:0 auto;">'
        f'<div class="img-frame-wrap" style="border-color:{border_color};">'
        f'<img src="data:image/png;base64,{b64}" alt="{caption or "Polyp image"}" />'
        f"{cap_html}</div>{leg_html}</div>",
        unsafe_allow_html=True,
    )


def render_colorbar_legend(kind: str, vmin: float = 0.0, vmax: float = 1.0, note: str = "") -> None:
    html = colorbar_html(kind, vmin=vmin, vmax=vmax, note=note)
    if html:
        st.markdown(html, unsafe_allow_html=True)


def render_thumbnail_strip(items: List[Tuple[np.ndarray, str]]) -> None:
    """Render a compact responsive grid of 64-96px thumbnails (RGB channels, feature maps)."""
    cells = []
    for img, cap in items:
        b64 = _img_to_b64(img)
        cells.append(
            f'<div class="v2-thumb-item">'
            f'<img src="data:image/png;base64,{b64}" alt="{cap}" loading="lazy" />'
            f'<div class="v2-thumb-cap">{cap}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="v2-thumb-row">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_contact_sheet(items: List[Tuple[np.ndarray, str]]) -> None:
    """Render ALL trajectory frames in a responsive contact-sheet grid (8 cols desktop, 5 tablet, 4 mobile)."""
    cells = []
    for img, cap in items:
        b64 = _img_to_b64(img)
        cells.append(
            f'<div class="v2-contact-cell">'
            f'<img src="data:image/png;base64,{b64}" alt="{cap}" loading="lazy" />'
            f'<div class="v2-contact-lbl">{cap}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="v2-contact-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def draw_crosshair_and_roi(
    image: np.ndarray,
    point: Optional[Tuple[int, int]] = None,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Draw crosshair and/or ROI ONLY when explicitly requested by user."""
    import cv2

    out = np.asarray(image, dtype=np.uint8).copy()
    if out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    h, w = out.shape[:2]

    if roi is not None:
        x0, y0, x1, y1 = roi
        x0, x1 = max(0, min(w - 1, int(x0))), max(0, min(w - 1, int(x1)))
        y0, y1 = max(0, min(h - 1, int(y0))), max(0, min(h - 1, int(y1)))
        if x1 > x0 and y1 > y0:
            cv2.rectangle(out, (x0, y0), (x1, y1), (56, 189, 248), 2)

    if point is not None:
        px, py = int(np.clip(point[0], 0, w - 1)), int(np.clip(point[1], 0, h - 1))
        cv2.line(out, (max(0, px - 8), py), (min(w - 1, px + 8), py), (250, 204, 21), 2)
        cv2.line(out, (px, max(0, py - 8)), (px, min(h - 1, py + 8)), (250, 204, 21), 2)
        cv2.circle(out, (px, py), 3, (239, 68, 68), -1)

    return out
