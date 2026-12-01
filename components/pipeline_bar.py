"""Responsive 5-step pipeline progress bar component."""

from typing import List, Literal, Tuple
import streamlit as st

StepState = Literal["idle", "ready", "running", "failed"]


def render_pipeline_bar(steps: List[Tuple[str, StepState, str]]) -> None:
    """Render a compact, horizontally-scrollable 5-step pipeline bar.

    Each item is (title, state, detail_text).
    State values:
      - 'idle': Chưa chạy
      - 'ready': Đã có dữ liệu
      - 'running': Đang xử lý
      - 'failed': Thất bại
    """
    state_meta = {
        "idle": ("#F1F5F9", "#64748B", "#CBD5E1", "Chưa chạy"),
        "ready": ("#ECFDF5", "#065F46", "#10B981", "Đã có dữ liệu"),
        "running": ("#EFF6FF", "#1E40AF", "#3B82F6", "Đang xử lý"),
        "failed": ("#FEF2F2", "#991B1B", "#EF4444", "Thất bại"),
    }

    cards_html = []
    for idx, (title, state, detail) in enumerate(steps, 1):
        bg, fg, border, label = state_meta.get(state, state_meta["idle"])
        cards_html.append(
            f'<div class="pipe-step" tabindex="0" role="listitem" '
            f'aria-label="Bước {idx}: {title} - {label}" '
            f'style="background:{bg};border:1px solid {border};color:{fg};">'
            f'<div class="pipe-step-head"><span class="pipe-idx">{idx}</span>'
            f'<span class="pipe-title">{title}</span></div>'
            f'<div class="pipe-meta">{label}' + (f" · {detail}" if detail else "") + "</div>"
            f"</div>"
        )

    html = f'<div class="pipeline-strip" role="list" aria-label="Tiến trình pipeline">{"".join(cards_html)}</div>'
    st.markdown(html, unsafe_allow_html=True)
