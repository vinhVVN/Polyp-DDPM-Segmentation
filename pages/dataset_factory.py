"""Dataset Factory (P1): Kvasir-SEG, ETIS & HyperKvasir gallery, overlap audit & ZIP export."""

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st

from components.image_viewer import make_mask_overlay, resize_rgb
from components.layout import render_disclaimer, render_hero
from polypgen.core.evaluation import preprocess_gt_mask
from polypgen.utils import (
    compute_dhash_overlap,
    compute_sha256,
    get_project_root,
    load_external_dataset,
    load_kvasir_split42,
)


def _check_legacy_split_overlap(split_info: dict) -> dict:
    root = get_project_root()
    train_txt = root / "dataset" / "train.txt"
    val_txt = root / "dataset" / "val.txt"
    if not train_txt.is_file() or not val_txt.is_file():
        return {"present": False}
    t_ids = set(train_txt.read_text(encoding="utf-8").splitlines())
    v_ids = set(val_txt.read_text(encoding="utf-8").splitlines())
    test42 = set(split_info["split"]["test"])
    return {
        "present": True,
        "legacy_train": len(t_ids),
        "legacy_val": len(v_ids),
        "test42_in_legacy_train": len(test42 & t_ids),
    }


def main() -> None:
    render_hero(
        "Dataset Factory",
        "Kvasir-SEG (split42), ETIS (196) & HyperKvasir (1,000) Gallery, Overlap Audit & ZIP Export",
    )

    split_info = load_kvasir_split42()
    etis_info = load_external_dataset("ETIS")
    hk_info = load_external_dataset("HyperKvasir")

    dataset_choice = st.radio(
        "Select Dataset",
        ["Kvasir-SEG (1,000, split42)", "ETIS-LaribPolypDB (196, Out-of-Domain)", "HyperKvasir (1,000, Cross-Domain)"],
        horizontal=True,
    )

    if dataset_choice.startswith("Kvasir-SEG"):
        if not split_info["available"]:
            st.error(f"Dataset unavailable: {split_info['reason']}")
            render_disclaimer()
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Matched Pairs", "1,000", "Exact stem match")
        c2.metric("Canonical Split (seed=42)", "900 Train / 100 Test", "Overlap = 0")
        legacy = _check_legacy_split_overlap(split_info)
        if legacy.get("present"):
            c3.metric(
                "Legacy train.txt/val.txt",
                f"{legacy['legacy_train']} / {legacy['legacy_val']}",
                f"{legacy['test42_in_legacy_train']} Test100 IDs in legacy train.txt",
                delta_color="inverse",
            )
            st.warning(
                f"**Split Integrity Notice:** `dataset/train.txt` ({legacy['legacy_train']}/{legacy['legacy_val']}) "
                f"contains {legacy['test42_in_legacy_train']} of the 100 test IDs from `split42`. "
                "All Studio benchmarks enforce `split42` (900/100) to prevent data leakage."
            )

        f1, f2, f3 = st.columns([1, 2, 1])
        subset = f1.radio("Split Subset", ["test", "train"], horizontal=True)
        search_q = f2.text_input("Filter by Stem ID (substring)", value="")
        max_show = int(f3.slider("Items to Display", 4, 24, 8, step=4))

        active_images = split_info["images"]
        active_masks = split_info["masks"]
        ids = [sid for sid in split_info["split"][subset] if search_q.lower() in sid.lower()]
        export_tag = f"kvasir_split42_{subset}"
    else:
        ext = etis_info if dataset_choice.startswith("ETIS") else hk_info
        if not ext["available"]:
            st.error(f"Dataset unavailable: {ext['reason']}")
            render_disclaimer()
            return

        c1, c2 = st.columns(2)
        c1.metric(ext["name"], f"{len(ext['ids'])} pairs", ext["reason"])
        with c2:
            if split_info["available"] and st.button(f"Run Perceptual Overlap Check vs Kvasir-SEG (dHash)"):
                n_dup = compute_dhash_overlap(split_info["images"], ext["images"])
                st.session_state[f"overlap_{ext['name']}"] = n_dup
            cached_dup = st.session_state.get(f"overlap_{ext['name']}")
            if cached_dup is not None:
                st.metric("Perceptual Overlap vs Kvasir-SEG", f"{cached_dup} / {len(ext['ids'])}")
            else:
                st.info("Click to measure perceptual duplicate overlap against Kvasir-SEG.")

        if ext["name"] == "HyperKvasir":
            st.warning(
                "**Cross-Domain Overlap Note:** HyperKvasir segmented-images shares substantial perceptual overlap "
                "with Kvasir-SEG; always report overlap alongside external evaluation metrics."
            )

        f2, f3 = st.columns([3, 1])
        search_q = f2.text_input("Filter by Stem ID (substring)", value="")
        max_show = int(f3.slider("Items to Display", 4, 24, 8, step=4))

        active_images = ext["images"]
        active_masks = ext["masks"]
        ids = [sid for sid in ext["ids"] if search_q.lower() in sid.lower()]
        export_tag = ext["name"].lower().replace("-", "_")

    st.caption(f"Showing {min(len(ids), max_show)} of {len(ids)} matching samples.")
    shown_ids = ids[:max_show]
    cols = st.columns(4)
    for idx, sid in enumerate(shown_ids):
        with Image.open(active_images[sid]) as im:
            rgb = resize_rgb(np.asarray(im.convert("RGB")), 256)
        with Image.open(active_masks[sid]) as ma:
            gt = preprocess_gt_mask(np.asarray(ma), image_size=256)
        area_pct = 100.0 * float(gt.mean())
        overlay = make_mask_overlay(rgb, gt, color=(16, 185, 129), alpha=0.4)
        cols[idx % 4].image(overlay, caption=f"{sid}\nArea: {area_pct:.1f}%", use_container_width=True)

    if shown_ids:
        st.markdown("### Export Filtered Selection (ZIP + Manifest)")
        if st.button("Prepare ZIP Export for Displayed Samples"):
            buf = io.BytesIO()
            manifest_rows = []
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for sid in shown_ids:
                    img_p = Path(active_images[sid])
                    mask_p = Path(active_masks[sid])
                    zf.write(img_p, arcname=f"images/{img_p.name}")
                    zf.write(mask_p, arcname=f"masks/{mask_p.name}")
                    manifest_rows.append(
                        {
                            "id": sid,
                            "dataset": export_tag,
                            "image_sha256": compute_sha256(img_p),
                            "mask_sha256": compute_sha256(mask_p),
                        }
                    )
                zf.writestr(
                    "manifest.json",
                    json.dumps(
                        {
                            "dataset": export_tag,
                            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                            "samples": manifest_rows,
                        },
                        indent=2,
                    ),
                )
            st.download_button(
                "Download Dataset Selection ZIP",
                data=buf.getvalue(),
                file_name=f"{export_tag}_n{len(shown_ids)}.zip",
                mime="application/zip",
                use_container_width=True,
            )

    render_disclaimer()


main()
