"""Overview Page (P0): Research framing, pipeline summary, and honest system readiness."""

import pandas as pd
import streamlit as st

from components.layout import render_disclaimer, render_hero, status_badge
from polypgen.artifacts import load_experiment_table
from polypgen.registry import list_available_models, summarize_registry
from polypgen.utils import detect_compute_device, load_external_dataset, load_kvasir_split42


@st.cache_data(show_spinner=False)
def _cached_registry_summary():
    # Skip full SHA-256 on every rerun if desired; here we verify hashes once and cache.
    models = list_available_models(verify_hashes=True)
    return models, summarize_registry(models)


@st.cache_data(show_spinner=False)
def _cached_split_status():
    return {
        "kvasir": load_kvasir_split42(),
        "etis": load_external_dataset("ETIS"),
        "hyperkvasir": load_external_dataset("HyperKvasir"),
    }


def main() -> None:
    render_hero(
        "PolypGen Research Studio",
        "Mask-Conditioned Polyp-DDPM → Synthetic Polyp Images → Segmentation → Downstream Evaluation",
    )

    device, device_desc = detect_compute_device()
    models, counts = _cached_registry_summary()
    ds_all = _cached_split_status()
    split_info = ds_all["kvasir"]
    etis_info = ds_all["etis"]
    hk_info = ds_all["hyperkvasir"]

    # Top readiness metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Compute Runtime", "GPU" if device == "cuda" else "CPU Showcase", device_desc)
    with col2:
        ds_state = "Verified (900/100)" if split_info["available"] else "Missing"
        st.metric("Kvasir-SEG (seed=42)", ds_state, "1,000 matched pairs" if split_info["available"] else "Check dataset/")
    with col3:
        ext_count = int(etis_info["available"]) + int(hk_info["available"])
        ext_detail = f"ETIS: {len(etis_info['ids'])} | HK: {len(hk_info['ids'])}"
        st.metric("External Datasets", f"{ext_count} / 2 Ready", ext_detail)
    with col4:
        st.metric("Available Models", f"{counts['AVAILABLE']} / {len(models)}", f"Missing: {counts['MISSING']}")

    st.markdown("### Research Question & End-to-End Pipeline")
    st.markdown(
        """
        This workbench accompanies our **Polyp-DDPM** research study evaluating whether **mask-conditioned
        denoising diffusion** (with CIELAB color calibration & boundary-protected refinement) generates
        clinically plausible synthetic colonoscopy polyps that improve **downstream segmentation generalization**
        across in-domain (`Kvasir_Test100`), cross-domain (`HyperKvasir`), and out-of-domain (`ETIS`) benchmarks.
        """
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.info("**1. Mask Conditioning**\n\nBinary polyp masks (256×256, nearest-neighbor) paired with Kvasir-SEG `split42` (900 train / 100 test).")
    p2.info("**2. Polyp-DDPM (28.45M)**\n\n6-channel UNet + 250-step cosine diffusion (`full_reverse`), plus 49k continuation checkpoint.")
    p3.info("**3. Segmentation Lab**\n\nUNet++, FPN, DeepLabV3+ (`ResNet34`) with ImageNet normalization and fixed `0.5` benchmark threshold.")
    p4.info("**4. Downstream Evidence**\n\n54-row benchmark comparing `real`, `Polyp-DDPM`, `mixed`, `SinGAN-Seg`, `TextureBackground`, and `mixed_repaired`.")

    st.markdown("### System Readiness & Model Registry")
    rows = []
    for m in models:
        rows.append(
            {
                "Model": m.name,
                "Stage": m.stage,
                "Status": m.status.value,
                "Reason": m.status_reason,
                "SHA-256 (prefix)": (m.actual_sha256[:12] + "...") if m.actual_sha256 else "N/A",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Highlight key precomputed benchmark snapshot (UNet++ Kvasir_Test100)
    st.markdown("### Precomputed Benchmark Snapshot — Kvasir_Test100 (seed=42, `PRECOMPUTED`)")
    df_exp = load_experiment_table()
    snap = df_exp[(df_exp["dataset"] == "Kvasir_Test100") & (df_exp["architecture"] == "unetpp")][
        ["method", "selected_epoch", "dataset_iou", "dataset_dice", "mean_image_iou", "boundary_f1"]
    ].sort_values("dataset_iou", ascending=False)
    st.dataframe(snap, use_container_width=True, hide_index=True)
    st.caption("Source: Team 100-epoch downstream evaluation (`polyp_ddpm.evaluation.downstream`, seed=42). Distinct from original paper Table II.")

    render_disclaimer()


main()
