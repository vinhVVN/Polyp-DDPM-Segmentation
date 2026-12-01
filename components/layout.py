"""Shared V2 design system: compact header, anchor bar, role-based grids, and responsive reflow."""

from typing import List, Tuple
import streamlit as st
from polypgen.schemas import ModelStatus, ProvenanceMode

DISCLAIMER_TEXT = "Chỉ phục vụ nghiên cứu & giảng dạy — không dùng cho chẩn đoán lâm sàng."

STATUS_COLORS = {
    ModelStatus.AVAILABLE.value: ("#ECFDF5", "#065F46", "#10B981"),
    ModelStatus.MISSING.value: ("#FEF2F2", "#991B1B", "#EF4444"),
    ModelStatus.INCOMPATIBLE.value: ("#FFFBEB", "#92400E", "#F59E0B"),
    ModelStatus.UNVERIFIED.value: ("#EFF6FF", "#1E40AF", "#3B82F6"),
}

PROVENANCE_COLORS = {
    ProvenanceMode.LIVE.value: ("#ECFDF5", "#065F46"),
    ProvenanceMode.PRECOMPUTED.value: ("#EFF6FF", "#1E40AF"),
    ProvenanceMode.UNAVAILABLE.value: ("#FEF2F2", "#991B1B"),
    ProvenanceMode.TEST_ONLY.value: ("#F3E8FF", "#6B21A8"),
}


def inject_studio_css() -> None:
    """Apply V2 continuous-pipeline design system with role-based sizing and responsive reflow."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 0.75rem;
            padding-bottom: 2rem;
            max-width: 1360px;
            overflow-x: hidden;
        }
        /* Compact 56-80px header */
        .studio-hero {
            background: #0F766E;
            color: #FFFFFF;
            padding: 0.7rem 1.1rem;
            border-radius: 10px;
            margin-bottom: 0.75rem;
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
        }
        .studio-hero h1 {
            margin: 0;
            font-size: 1.22rem;
            font-weight: 700;
            line-height: 1.25;
            color: #FFFFFF;
        }
        .studio-hero p {
            margin: 0;
            font-size: 0.84rem;
            color: #CCFBF1;
        }
        /* Anchor navigation bar (scrolls to sections, never hides them) */
        .anchor-nav {
            display: flex;
            gap: 8px;
            overflow-x: auto;
            padding: 6px 2px;
            margin-bottom: 10px;
            border-bottom: 1px solid #E2E8F0;
            -webkit-overflow-scrolling: touch;
        }
        .anchor-pill {
            display: inline-flex;
            align-items: center;
            min-height: 36px;
            padding: 4px 10px;
            border-radius: 999px;
            background: #F1F5F9;
            color: #0F172A !important;
            text-decoration: none !important;
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
            border: 1px solid #CBD5E1;
        }
        .anchor-pill:hover, .anchor-pill:focus-visible {
            background: #CCFBF1;
            border-color: #0F766E;
            color: #115E59 !important;
            outline: 2px solid #0F766E;
        }
        /* Section header & flow connector */
        .v2-sec-head {
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 14px 0 8px 0;
            padding-bottom: 4px;
            border-bottom: 1px solid #E2E8F0;
        }
        .v2-sec-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 2px 8px;
            border-radius: 6px;
            background: #0F766E;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .v2-sec-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
        }
        .v2-flow-chip {
            display: inline-block;
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            color: #334155;
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 2px 0 8px 0;
        }
        /* Cards & role-based image sizing */
        .v2-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px;
            box-sizing: border-box;
        }
        .v2-card-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 6px;
        }
        .img-frame-wrap {
            background: #0F172A;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 6px;
            width: 100%;
            box-sizing: border-box;
        }
        .img-frame-wrap img {
            display: block;
            width: 100%;
            height: auto;
            object-fit: contain;
            border-radius: 4px;
        }
        .img-frame-cap {
            color: #CBD5E1;
            font-size: 0.74rem;
            text-align: center;
            margin-top: 4px;
            word-break: break-word;
        }
        /* Colorbar strictly bounded to card width */
        .colorbar-box, .legend-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 6px 8px;
            margin-top: 6px;
            font-size: 0.74rem;
            color: #1E293B;
            width: 100%;
            box-sizing: border-box;
        }
        .colorbar-bar {
            height: 8px;
            border-radius: 999px;
            margin: 4px 0;
        }
        .legend-note {
            font-size: 0.72rem;
            color: #475569;
        }
        .legend-box {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }
        .leg-item {
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }
        .leg-item i {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 2px;
        }
        /* Responsive grids */
        .v2-thumb-row {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(84px, 1fr));
            gap: 8px;
        }
        .v2-thumb-item {
            background: #0F172A;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 4px;
            text-align: center;
        }
        .v2-thumb-item img {
            width: 100%;
            height: auto;
            display: block;
            border-radius: 4px;
        }
        .v2-thumb-cap {
            color: #E2E8F0;
            font-size: 0.68rem;
            margin-top: 3px;
            line-height: 1.15;
        }
        .v2-contact-grid {
            display: grid;
            grid-template-columns: repeat(8, minmax(0, 1fr));
            gap: 6px;
            margin-top: 8px;
        }
        .v2-contact-cell {
            background: #0F172A;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 3px;
            text-align: center;
        }
        .v2-contact-cell img {
            width: 100%;
            height: auto;
            display: block;
            border-radius: 3px;
        }
        .v2-contact-lbl {
            color: #CBD5E1;
            font-size: 0.66rem;
            margin-top: 2px;
        }
        /* Pipeline strip */
        .pipeline-strip {
            display: flex;
            gap: 8px;
            overflow-x: auto;
            padding: 2px 0 6px 0;
            margin-bottom: 8px;
            -webkit-overflow-scrolling: touch;
        }
        .pipe-step {
            flex: 1 1 160px;
            min-width: 140px;
            padding: 6px 8px;
            border-radius: 8px;
            box-sizing: border-box;
        }
        .pipe-step-head {
            display: flex;
            align-items: center;
            gap: 6px;
            font-weight: 600;
            font-size: 0.8rem;
        }
        .pipe-idx {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 18px;
            height: 18px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.1);
            font-size: 0.7rem;
            flex-shrink: 0;
        }
        .pipe-meta {
            font-size: 0.72rem;
            margin-top: 2px;
            opacity: 0.9;
        }
        .stale-banner {
            background-color: #FEF3C7;
            border: 1px solid #F59E0B;
            color: #78350F;
            padding: 0.55rem 0.9rem;
            border-radius: 8px;
            font-size: 0.85rem;
            margin: 0.5rem 0;
        }
        .disclaimer-bar {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
            padding: 0.45rem 0.8rem;
            border-radius: 8px;
            font-size: 0.8rem;
            margin-top: 1.25rem;
        }
        .badge {
            display: inline-block;
            padding: 0.14rem 0.48rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }
        /* Touch target >= 44px on primary controls */
        .stButton > button {
            min-height: 44px;
        }
        /* Tablet 768-1279px */
        @media (max-width: 1279px) {
            .main .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .v2-contact-grid {
                grid-template-columns: repeat(5, minmax(0, 1fr));
            }
        }
        /* Mobile <768px */
        @media (max-width: 767px) {
            .main .block-container {
                padding-left: 0.55rem;
                padding-right: 0.55rem;
            }
            .studio-hero h1 {
                font-size: 1.05rem;
            }
            .v2-contact-grid {
                grid-template-columns: repeat(4, minmax(0, 1fr));
            }
            .pipe-step {
                flex: 0 0 148px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render compact 56-80px header."""
    st.markdown(
        f'<div class="studio-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_anchor_nav(anchors: List[Tuple[str, str]]) -> None:
    """Render horizontal anchor links that scroll to sections in the same document."""
    pills = "".join(f'<a class="anchor-pill" href="#{aid}">{label}</a>' for aid, label in anchors)
    st.markdown(f'<nav class="anchor-nav" aria-label="Điều hướng pipeline">{pills}</nav>', unsafe_allow_html=True)


def render_section_header(anchor_id: str, code: str, title: str, transform_note: str = "") -> None:
    """Render numbered section header with optional transformation label."""
    st.markdown(
        f'<div id="{anchor_id}" class="v2-sec-head">'
        f'<span class="v2-sec-num">{code}</span>'
        f'<span class="v2-sec-title">{title}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if transform_note:
        st.markdown(f'<div class="v2-flow-chip">{transform_note}</div>', unsafe_allow_html=True)


def status_badge(status: str) -> str:
    bg, fg, border = STATUS_COLORS.get(status, ("#F1F5F9", "#334155", "#CBD5E1"))
    return f'<span class="badge" style="background:{bg};color:{fg};border:1px solid {border};">{status}</span>'


def provenance_badge(mode: str) -> str:
    bg, fg = PROVENANCE_COLORS.get(mode, ("#F1F5F9", "#334155"))
    return f'<span class="badge" style="background:{bg};color:{fg};">{mode}</span>'


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-bar"><strong>Lưu ý nghiên cứu:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )
