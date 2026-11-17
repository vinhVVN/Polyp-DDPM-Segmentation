"""Research Evidence (P0): Downstream benchmarks, paired deltas, generative quality & Failure Atlas."""

import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st

from components.image_viewer import make_mask_overlay, resize_rgb
from components.layout import provenance_badge, render_disclaimer, render_hero
from polypgen.artifacts import load_experiment_table, load_generative_quality_table
from polypgen.core.evaluation import build_error_map, evaluate_segmentation, preprocess_gt_mask
from polypgen.core.segmentation import load_segmentation_model, segment
from polypgen.registry import list_available_models
from polypgen.schemas import ModelStatus, SegmentRecipe
from polypgen.utils import ensure_src_on_path, load_external_dataset, load_kvasir_split42


def main() -> None:
    render_hero(
        "Research Evidence",
        "Downstream 100-Epoch Benchmarks, Paired Contrasts, Generative Quality (FID/KID/IS) & Failure Atlas",
    )

    st.markdown(
        f"{provenance_badge('PRECOMPUTED')} &nbsp; **Protocol:** Fixed `seed=42`, 100 epochs, "
        "`best_kvasir_validation` checkpoint selection. Single-seed results are **exploratory**; "
        "team replication & improvements are separated from original paper baselines.",
        unsafe_allow_html=True,
    )

    df = load_experiment_table()
    ensure_src_on_path()
    from polyp_ddpm.evaluation.downstream import load_mixed_comparison

    _, deltas_df = load_mixed_comparison(df)

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    archs = sorted(df["architecture"].unique().tolist())
    datasets = sorted(df["dataset"].unique().tolist())
    methods = df["method"].unique().tolist()
    metrics = ["dataset_iou", "mean_image_iou", "dataset_dice", "boundary_f1"]

    sel_arch = f1.multiselect("Architecture", archs, default=archs)
    sel_ds = f2.multiselect("Dataset", datasets, default=datasets)
    sel_methods = f3.multiselect("Method", methods, default=methods)
    sel_metric = f4.selectbox("Primary Metric", metrics, index=0)

    filtered = df[
        df["architecture"].isin(sel_arch)
        & df["dataset"].isin(sel_ds)
        & df["method"].isin(sel_methods)
    ].copy()

    tab_bench, tab_delta, tab_qual, tab_atlas = st.tabs(
        ["Downstream Benchmark", "Paired Contrasts (Deltas)", "Generative Quality (FID/KID/IS)", "Failure Atlas"]
    )

    with tab_bench:
        if filtered.empty:
            st.warning("No records match the current filters.")
        else:
            fig = px.bar(
                filtered,
                x="method",
                y=sel_metric,
                color="architecture",
                barmode="group",
                facet_col="dataset",
                title=f"Downstream {sel_metric} by Method, Architecture & Dataset (PRECOMPUTED, seed=42)",
                height=440,
            )
            fig.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                filtered[
                    [
                        "architecture",
                        "dataset",
                        "method",
                        "selected_epoch",
                        "dataset_iou",
                        "mean_image_iou",
                        "dataset_dice",
                        "boundary_f1",
                        "n",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    with tab_delta:
        d_filt = deltas_df[
            deltas_df["architecture"].isin(sel_arch)
            & deltas_df["dataset"].isin(sel_ds)
            & (deltas_df["metric"] == sel_metric)
        ].copy()
        if d_filt.empty:
            st.info("No paired contrast rows match the current filters.")
        else:
            fig_d = px.bar(
                d_filt,
                x="contrast",
                y="delta",
                color="architecture",
                barmode="group",
                facet_col="dataset",
                title=f"Paired Delta ({sel_metric}) — Positive = Improvement over Reference",
                height=420,
            )
            fig_d.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
            st.plotly_chart(fig_d, use_container_width=True)
            st.dataframe(d_filt, use_container_width=True, hide_index=True)

    with tab_qual:
        st.info(
            "**Dataset-Level Metrics Only:** FID, KID, and Inception Score require full dataset distributions "
            "(N=1,000) and are never computed on a single image. Missing inputs (e.g., `LDM`) are shown as `N/A`."
        )
        q_df = load_generative_quality_table().copy()
        for col in ["FID", "IS_mean", "IS_std", "KID_mean", "KID_std"]:
            q_df[col] = q_df[col].apply(lambda v: "N/A" if pd.isna(v) else round(float(v), 4))
        st.dataframe(q_df, use_container_width=True, hide_index=True)

    with tab_atlas:
        st.markdown("#### Live Failure & Boundary Inspection (Kvasir Test100 / ETIS / HyperKvasir)")
        seg_avail = [
            m for m in list_available_models(verify_hashes=False)
            if m.stage == "segmentation" and m.status == ModelStatus.AVAILABLE
        ]
        split_info = load_kvasir_split42()
        etis_info = load_external_dataset("ETIS")
        hk_info = load_external_dataset("HyperKvasir")
        if not seg_avail or not split_info["available"]:
            st.warning("Failure Atlas requires an AVAILABLE segmentation checkpoint and dataset.")
        else:
            st.caption("Note: `FPN` and `DeepLabV3+` checkpoints are MISSING; live inspection is available for `UNet++` checkpoints.")
            m_map = {m.name: m for m in seg_avail}
            c0, c1, c2 = st.columns(3)
            atlas_ds = c0.selectbox(
                "Evaluation Dataset",
                ["Kvasir_Test100 (split42)", "ETIS (196, Out-of-Domain)", "HyperKvasir (1,000)"],
                key="atlas_ds",
            )
            atlas_model_name = c1.selectbox("Segmentation Model", list(m_map.keys()), key="atlas_model")
            n_scan = c2.slider("Number of Samples to Scan", min_value=5, max_value=25, value=10, step=5)

            if atlas_ds.startswith("ETIS") and etis_info["available"]:
                scan_images, scan_masks, scan_ids = etis_info["images"], etis_info["masks"], etis_info["ids"][:n_scan]
            elif atlas_ds.startswith("HyperKvasir") and hk_info["available"]:
                scan_images, scan_masks, scan_ids = hk_info["images"], hk_info["masks"], hk_info["ids"][:n_scan]
            else:
                scan_images, scan_masks, scan_ids = split_info["images"], split_info["masks"], split_info["split"]["test"][:n_scan]

            if st.button(f"Scan {atlas_ds.split(' ')[0]} Subset for Lowest-IoU Cases", type="primary"):
                info = m_map[atlas_model_name]
                model = load_segmentation_model(info)
                records = []
                prog = st.progress(0.0)
                for idx, sid in enumerate(scan_ids):
                    with Image.open(scan_images[sid]) as im:
                        rgb = np.asarray(im.convert("RGB"))
                    with Image.open(scan_masks[sid]) as ma:
                        gt = preprocess_gt_mask(np.asarray(ma), image_size=256)
                    res = segment(rgb, SegmentRecipe(model_id=info.id, threshold=0.5, image_size=256), model_info=info, loaded_model=model)
                    met = evaluate_segmentation(res.prob_map, gt, threshold=0.5)
                    records.append({"id": sid, "iou": met["iou"], "dice": met["dice"], "bf1": met["boundary_f1"], "rgb": resize_rgb(rgb, 256), "gt": gt, "pred": res.pred_mask})
                    prog.progress((idx + 1) / len(scan_ids))
                records.sort(key=lambda r: r["iou"])
                st.session_state["atlas_records"] = records

            atlas_recs = st.session_state.get("atlas_records")
            if atlas_recs:
                st.dataframe(
                    pd.DataFrame([{"Sample ID": r["id"], "Image IoU": round(r["iou"], 4), "Dice": round(r["dice"], 4), "Boundary F1": round(r["bf1"], 4)} for r in atlas_recs]),
                    use_container_width=True,
                    hide_index=True,
                )
                worst = atlas_recs[0]
                st.markdown(f"**Lowest-IoU Case in Scanned Subset:** `{worst['id']}` (IoU={worst['iou']:.4f})")
                a1, a2, a3 = st.columns(3)
                a1.image(worst["rgb"], caption="Original (256×256)", use_container_width=True)
                a2.image(make_mask_overlay(worst["rgb"], worst["gt"], color=(59, 130, 246)), caption="Ground Truth Overlay", use_container_width=True)
                a3.image(build_error_map(worst["pred"], worst["gt"]), caption="Error Map (Green=TP, Red=FP, Amber=FN)", use_container_width=True)

    render_disclaimer()


main()
