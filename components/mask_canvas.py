"""Interactive binary mask editor using streamlit-drawable-canvas with PNG & sample fallbacks."""

from typing import Optional
import numpy as np
from PIL import Image
import streamlit as st

from polypgen.core.generation import prepare_condition_mask
from polypgen.utils import load_external_dataset


def render_mask_editor(split_info: dict, key_prefix: str = "gen") -> Optional[np.ndarray]:
    """Render a 3-mode mask input widget (Draw Canvas, Upload PNG, Dataset Mask) returning 256x256 {0, 255} mask."""
    source = st.radio(
        "Mask Input Source",
        ["Draw Mask", "Upload Mask PNG", "Dataset Mask"],
        horizontal=True,
        key=f"{key_prefix}_source",
    )

    raw_mask: Optional[np.ndarray] = None

    if source == "Draw Mask":
        try:
            from streamlit_drawable_canvas import st_canvas

            c1, c2 = st.columns([1, 2])
            with c1:
                drawing_mode = st.selectbox(
                    "Tool",
                    ["freedraw", "circle", "rect", "polygon"],
                    index=0,
                    key=f"{key_prefix}_tool",
                )
                stroke_width = st.slider("Brush Size", 4, 48, 22, key=f"{key_prefix}_brush")
                st.caption("Draw white polyp region(s) on black background. Automatically resized nearest-neighbor to 256×256.")
            with c2:
                canvas_res = st_canvas(
                    fill_color="rgba(255, 255, 255, 1.0)",
                    stroke_width=stroke_width,
                    stroke_color="#FFFFFF",
                    background_color="#000000",
                    height=256,
                    width=256,
                    drawing_mode=drawing_mode,
                    update_streamlit=True,
                    key=f"{key_prefix}_canvas",
                )
                if canvas_res.image_data is not None:
                    rgb = canvas_res.image_data[:, :, :3].astype(np.uint8)
                    gray = rgb.max(axis=2)
                    if gray.max() > 0:
                        raw_mask = gray
        except Exception as exc:
            st.warning(f"Drawable canvas unavailable ({exc}). Switch to 'Upload Mask PNG' or 'Kvasir-SEG Mask'.")

    elif source == "Upload Mask PNG":
        up = st.file_uploader("Upload Binary Mask (PNG/JPG)", type=["png", "jpg", "jpeg"], key=f"{key_prefix}_up")
        if up is not None:
            raw_mask = np.asarray(Image.open(up).convert("L"))

    elif source == "Dataset Mask":
        ds_choice = st.selectbox(
            "Dataset",
            ["Kvasir-SEG (split42)", "ETIS-LaribPolypDB (196)", "HyperKvasir (1,000)"],
            key=f"{key_prefix}_ds",
        )
        if ds_choice.startswith("Kvasir-SEG") and split_info.get("available"):
            subset = st.radio("Split (seed=42)", ["train", "test"], horizontal=True, key=f"{key_prefix}_sub")
            ids = split_info["split"][subset]
            sid = st.selectbox("Select Kvasir-SEG Mask ID", ids, index=0, key=f"{key_prefix}_sid")
            with Image.open(split_info["masks"][sid]) as m:
                raw_mask = np.asarray(m.convert("L"))
        elif ds_choice.startswith("ETIS"):
            etis = load_external_dataset("ETIS")
            if etis["available"]:
                sid = st.selectbox("Select ETIS Mask ID", etis["ids"], index=0, key=f"{key_prefix}_etis_sid")
                with Image.open(etis["masks"][sid]) as m:
                    raw_mask = np.asarray(m.convert("L"))
            else:
                st.info(etis["reason"])
        elif ds_choice.startswith("HyperKvasir"):
            hk = load_external_dataset("HyperKvasir")
            if hk["available"]:
                sid = st.selectbox("Select HyperKvasir Mask ID", hk["ids"], index=0, key=f"{key_prefix}_hk_sid")
                with Image.open(hk["masks"][sid]) as m:
                    raw_mask = np.asarray(m.convert("L"))
            else:
                st.info(hk["reason"])
        else:
            st.info("Selected dataset not available locally.")

    if raw_mask is None:
        return None

    binary_u8, _ = prepare_condition_mask(raw_mask, image_size=256)
    return binary_u8
