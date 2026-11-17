"""Segmentation Lab (P0): Live polyp segmentation, error maps, threshold analysis & model comparison."""

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from components.image_viewer import (
    crop_boundary_region,
    make_mask_overlay,
    make_probability_heatmap,
    resize_rgb,
)
from components.layout import provenance_badge, render_disclaimer, render_hero
from polypgen.core.evaluation import build_error_map, evaluate_segmentation, preprocess_gt_mask
from polypgen.core.segmentation import load_segmentation_model, segment
from polypgen.registry import list_available_models
from polypgen.schemas import ModelStatus, SegmentRecipe
from polypgen.utils import load_external_dataset, load_kvasir_split42


@st.cache_resource(show_spinner="Loading segmentation checkpoint...")
def _get_cached_segmenter(model_id: str, ckpt_path: str, ckpt_sha: str):
    from polypgen.registry import get_model_info
    info = get_model_info(model_id, verify_hashes=False)
    return load_segmentation_model(info)


def _load_sample_pair(split_info, subset_key: str, sample_id: str):
    img_path = split_info["images"][sample_id]
    mask_path = split_info["masks"][sample_id]
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(mask_path) as ma:
        gt = preprocess_gt_mask(np.asarray(ma), image_size=256)
    return rgb, gt


def _render_result_panel(
    title: str,
    rgb_256: np.ndarray,
    gt_mask: np.ndarray | None,
    res,
    threshold: float,
    alpha: float,
):
    st.markdown(f"#### {title}")
    st.markdown(
        f"{provenance_badge(res.provenance.value)} &nbsp; `device={res.device}` | `latency={res.latency_ms:.1f} ms` | `ckpt={res.checkpoint_sha256[:10]}...`",
        unsafe_allow_html=True,
    )

    pred_mask = (res.prob_map >= threshold).astype(np.uint8)
    overlay = make_mask_overlay(rgb_256, pred_mask, color=(16, 185, 129), alpha=alpha)
    heatmap = make_probability_heatmap(res.prob_map)

    c1, c2, c3 = st.columns(3)
    c1.image(pred_mask * 255, caption=f"Predicted Mask (thr={threshold:.2f})", use_container_width=True)
    c2.image(overlay, caption="Alpha Overlay", use_container_width=True)
    c3.image(heatmap, caption="Probability Heatmap", use_container_width=True)

    if gt_mask is not None:
        metrics = evaluate_segmentation(res.prob_map, gt_mask, threshold=threshold)
        err_map = build_error_map(pred_mask, gt_mask)
        crop = crop_boundary_region(overlay, gt_mask | pred_mask, pad=20)

        e1, e2 = st.columns(2)
        e1.image(err_map, caption="Error Map (Green=TP, Red=FP, Amber=FN)", use_container_width=True)
        if crop is not None:
            e2.image(crop, caption="Boundary Zoom Crop", use_container_width=True)
        else:
            e2.info("No foreground pixels to crop.")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Image IoU", f"{metrics['iou']:.4f}")
        m2.metric("Dice", f"{metrics['dice']:.4f}")
        m3.metric("Boundary F1", f"{metrics['boundary_f1']:.4f}")
        m4.metric("Precision", f"{metrics['precision']:.4f}")
        m5.metric("Recall", f"{metrics['recall']:.4f}")
        return metrics
    else:
        st.info("No Ground Truth mask provided — IoU/Dice omitted (prediction & probability only).")
        return None


def main() -> None:
    render_hero(
        "Segmentation Lab",
        "Live Polyp Segmentation, Probability Heatmaps, TP/FP/FN Error Maps & Side-by-Side Comparison",
    )

    seg_models = [m for m in list_available_models(verify_hashes=False) if m.stage == "segmentation"]
    avail_models = [m for m in seg_models if m.status == ModelStatus.AVAILABLE]
    unavail_models = [m for m in seg_models if m.status != ModelStatus.AVAILABLE]

    if unavail_models:
        with st.expander(f"Unavailable / Missing Segmentation Models ({len(unavail_models)})", expanded=not avail_models):
            st.dataframe(
                pd.DataFrame(
                    [{"Model": m.name, "Status": m.status.value, "Reason": m.status_reason} for m in unavail_models]
                ),
                use_container_width=True,
                hide_index=True,
            )

    if not avail_models:
        st.error("No segmentation models are currently AVAILABLE. Install `segmentation-models-pytorch==0.5.0` and verify checkpoints.")
        render_disclaimer()
        return

    split_info = load_kvasir_split42()
    etis_info = load_external_dataset("ETIS")
    hk_info = load_external_dataset("HyperKvasir")

    # Controls
    with st.sidebar:
        st.markdown("### Input & Model Controls")
        source_mode = st.radio(
            "Image Source",
            [
                "Kvasir-SEG Test100 (split42)",
                "Kvasir-SEG Train900 (split42)",
                "ETIS-LaribPolypDB (196, Out-of-Domain)",
                "HyperKvasir (1,000, Cross-Domain)",
                "Upload Image",
            ],
            index=0,
        )
        compare_mode = st.checkbox("Side-by-Side Model Comparison", value=len(avail_models) >= 2)
        model_names = {m.name: m for m in avail_models}
        m1_name = st.selectbox("Primary Model", list(model_names.keys()), index=0)
        m2_name = None
        if compare_mode:
            other_names = [n for n in model_names if n != m1_name] or list(model_names.keys())
            m2_name = st.selectbox("Comparison Model", other_names, index=0)

        threshold = st.slider("Probability Threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
        st.caption("Benchmark protocol uses fixed `0.50`. Adjust slider for exploratory probability inspection only.")
        alpha = st.slider("Overlay Alpha", min_value=0.1, max_value=0.9, value=0.45, step=0.05)

    rgb_raw = None
    gt_mask = None
    sample_label = "uploaded"

    if source_mode.startswith("Kvasir-SEG") and split_info["available"]:
        subset_key = "test" if "Test100" in source_mode else "train"
        ids = split_info["split"][subset_key]
        sample_id = st.selectbox(f"Select {subset_key.upper()} Sample ID ({len(ids)} images)", ids, index=0)
        sample_label = f"{subset_key}_{sample_id}"
        rgb_raw, gt_mask = _load_sample_pair(split_info, subset_key, sample_id)
    elif source_mode.startswith("ETIS") and etis_info["available"]:
        ids = etis_info["ids"]
        sample_id = st.selectbox(f"Select ETIS Sample ID ({len(ids)} images)", ids, index=0)
        sample_label = f"etis_{sample_id}"
        rgb_raw, gt_mask = _load_sample_pair(etis_info, "etis", sample_id)
    elif source_mode.startswith("HyperKvasir") and hk_info["available"]:
        st.warning(
            "**Overlap Notice:** HyperKvasir segmented-images shares **946/1,000** perceptual duplicates (dHash) "
            "with Kvasir-SEG; treat single-image inspection as cross-source check rather than strictly disjoint external validation."
        )
        ids = hk_info["ids"]
        sample_id = st.selectbox(f"Select HyperKvasir Sample ID ({len(ids)} images)", ids, index=0)
        sample_label = f"hk_{sample_id}"
        rgb_raw, gt_mask = _load_sample_pair(hk_info, "hyperkvasir", sample_id)
    else:
        up_col1, up_col2 = st.columns(2)
        up_img = up_col1.file_uploader("Upload Colonoscopy RGB Image", type=["png", "jpg", "jpeg"])
        up_gt = up_col2.file_uploader("Optional Ground Truth Mask (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if up_img is not None:
            rgb_raw = np.asarray(Image.open(up_img).convert("RGB"))
            sample_label = up_img.name
        if up_gt is not None:
            gt_mask = preprocess_gt_mask(np.asarray(Image.open(up_gt)), image_size=256)

    if rgb_raw is None:
        st.info("Select a Kvasir-SEG sample or upload an image to run segmentation.")
        render_disclaimer()
        return

    rgb_256 = resize_rgb(rgb_raw, 256)
    in_c1, in_c2 = st.columns(2)
    in_c1.image(rgb_256, caption=f"Input (256×256 bilinear): {sample_label}", use_container_width=True)
    if gt_mask is not None:
        in_c2.image(gt_mask * 255, caption="Ground Truth Mask (256×256 nearest)", use_container_width=True)
    else:
        in_c2.info("No Ground Truth mask attached.")

    run_clicked = st.button("Run Live Segmentation", type="primary", use_container_width=True)

    # Cache probability maps in session_state so threshold slider updates instantaneously
    cache_key = f"seg_cache_{sample_label}_{m1_name}_{m2_name}"
    if run_clicked:
        results = {}
        for m_name in ([m1_name, m2_name] if m2_name else [m1_name]):
            info = model_names[m_name]
            model = _get_cached_segmenter(info.id, info.checkpoint_path, info.expected_sha256 or "")
            results[m_name] = segment(rgb_raw, SegmentRecipe(model_id=info.id, threshold=0.5, image_size=256), model_info=info, loaded_model=model)
        st.session_state["last_seg_key"] = cache_key
        st.session_state["last_seg_results"] = results

    if st.session_state.get("last_seg_key") == cache_key:
        results = st.session_state["last_seg_results"]
        if len(results) == 1:
            name, res = next(iter(results.items()))
            _render_result_panel(name, rgb_256, gt_mask, res, threshold, alpha)
        else:
            col_a, col_b = st.columns(2)
            names = list(results.keys())
            with col_a:
                m_a = _render_result_panel(names[0], rgb_256, gt_mask, results[names[0]], threshold, alpha)
            with col_b:
                m_b = _render_result_panel(names[1], rgb_256, gt_mask, results[names[1]], threshold, alpha)
            if m_a and m_b:
                st.markdown("#### Paired Comparison Delta (Model B − Model A)")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Metric": k,
                                names[0]: round(m_a[k], 4),
                                names[1]: round(m_b[k], 4),
                                "Delta (B - A)": round(m_b[k] - m_a[k], 4),
                            }
                            for k in ["iou", "dice", "boundary_f1", "precision", "recall"]
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    render_disclaimer()


main()
