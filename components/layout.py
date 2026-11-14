"""Shared layout, status badges, and medical-research disclaimer."""

import streamlit as st
from polypgen.schemas import ModelStatus, ProvenanceMode

DISCLAIMER_TEXT = "For research and educational use only — not for clinical diagnosis."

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
    """Apply clean, responsive spacing and card styling without fragile DOM selectors."""
    st.markdown(
        """
        <style>
        .studio-hero {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 60%, #134E4A 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
        }
        .studio-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .studio-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: #CCFBF1;
        }
        .disclaimer-bar {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
            padding: 0.6rem 1rem;
            border-radius: 8px;
            font-size: 0.85rem;
            margin-top: 1.5rem;
        }
        .badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent top hero banner."""
    st.markdown(
        f"""
        <div class="studio-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(status: str) -> str:
    """Return HTML badge for a ModelStatus string."""
    bg, fg, border = STATUS_COLORS.get(status, ("#F1F5F9", "#334155", "#CBD5E1"))
    return (
        f'<span class="badge" style="background:{bg};color:{fg};'
        f'border:1px solid {border};">{status}</span>'
    )


def provenance_badge(mode: str) -> str:
    """Return HTML badge for a ProvenanceMode string."""
    bg, fg = PROVENANCE_COLORS.get(mode, ("#F1F5F9", "#334155"))
    return f'<span class="badge" style="background:{bg};color:{fg};">{mode}</span>'


def render_disclaimer() -> None:
    """Render the mandatory non-clinical disclaimer."""
    st.markdown(
        f'<div class="disclaimer-bar"><strong>Research Disclaimer:</strong> {DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )
