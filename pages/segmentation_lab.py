"""Segmentation Lab (V2): Continuous S1->S5 visual pipeline with single-run orchestration & real XAI."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from components.image_viewer import (
    make_contour_overlay,
    make_gradcam_overlay,
    make_logits_heatmap,
    make_mask_overlay,
    make_probability_heatmap,
    make_signed_attribution_heatmap,
    resize_rgb,
)
from components.layout import (
    inject_studio_css,
    provenance_badge,
    render_anchor_nav,
    render_disclaimer,
    render_hero,
    render_section_header,
)
from components.pipeline_bar import render_pipeline_bar
from components.responsive_viewer import (
    draw_crosshair_and_roi,
    render_bounded_image,
    render_thumbnail_strip,
)
from polypgen.core.evaluation import build_error_map, evaluate_segmentation, preprocess_gt_mask
from polypgen.core.segmentation import load_segmentation_model, segment
from polypgen.registry import list_available_models
from polypgen.schemas import ModelStatus, SegmentRecipe
from polypgen.services.run_context import (
    CrossPageGenSample,
    build_seg_run_key,
    hash_array,
    model_to_orig_coords,
)
from polypgen.services.segmentation_trace import (
    build_seg_export_bundle,
    capture_feature_maps,
    get_architecture_spec,
    inspect_pixel,
    inspect_preprocessing,
)
from polypgen.services.segmentation_xai import (
    build_target_region_mask,
    compute_gradcam,
    compute_integrated_gradients,
    get_xai_target_layers,
)
from polypgen.utils import load_external_dataset, load_kvasir_split42


@st.cache_resource(show_spinner="Đang tải checkpoint phân đoạn...")
def _get_cached_segmenter(model_id: str, ckpt_path: str, ckpt_sha: str):
    from polypgen.registry import get_model_info

    info = get_model_info(model_id, verify_hashes=False)
    return load_segmentation_model(info)


def _load_sample_pair(split_info: dict, sample_id: str) -> Tuple[np.ndarray, np.ndarray]:
    with Image.open(split_info["images"][sample_id]) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(split_info["masks"][sample_id]) as ma:
        gt = preprocess_gt_mask(np.asarray(ma), image_size=256)
    return rgb, gt


def _run_xai_for_model(
    model: torch.nn.Module if False else Any,
    info: Any,
    rgb_raw: np.ndarray,
    prep_tensor: Any,
    res: Any,
    threshold: float,
    target_mode: str,
    point: Optional[Tuple[int, int]],
    roi: Optional[Tuple[int, int, int, int]],
    gt_mask: Optional[np.ndarray],
    layer_name: str,
    ig_steps: int,
) -> Dict[str, Any]:
    pred_mask = (res.prob_map >= threshold).astype(np.uint8)
    r_mask, r_desc = build_target_region_mask(pred_mask, target_mode, point=point, roi=roi, gt_mask=gt_mask)
    g_res = compute_gradcam(model, prep_tensor, layer_name, r_mask, r_desc, device=res.device)
    ig_res = compute_integrated_gradients(
        model,
        rgb_raw,
        prep_tensor,
        r_mask,
        r_desc,
        steps=ig_steps,
        batch_size=8,
        device=res.device,
        preprocess_profile=info.preprocess or "imagenet_rgb_[0,1]",
    )
    return {"gradcam": g_res, "ig": ig_res, "target_desc": r_desc}


def _render_model_result_row(
    title: str,
    rgb_256: np.ndarray,
    gt_mask: Optional[np.ndarray],
    gt_role_label: str,
    res: Any,
    threshold: float,
    alpha: float,
    point: Optional[Tuple[int, int]],
    roi: Optional[Tuple[int, int, int, int]],
) -> Optional[Dict[str, Any]]:
    st.markdown(
        f"**{title}** &nbsp; {provenance_badge(res.provenance.value)} &nbsp; `device={res.device}` · `latency={res.latency_ms:.1f} ms`",
        unsafe_allow_html=True,
    )
    pred_mask = (res.prob_map >= threshold).astype(np.uint8)
    fg_px = int(pred_mask.sum())
    fg_pct = 100.0 * fg_px / max(1, pred_mask.size)

    contour_img = draw_crosshair_and_roi(
        make_contour_overlay(rgb_256, pred_mask, gt_mask=gt_mask, alpha=alpha * 0.5), point=point, roi=roi
    )
    mask_img = draw_crosshair_and_roi(np.stack([pred_mask * 255] * 3, axis=-1), point=point, roi=roi)

    cols = st.columns(3 if gt_mask is not None else 2)
    with cols[0]:
        render_bounded_image(contour_img, caption="Ảnh + Contour (Xanh lá: Dự đoán)", max_width_px=280)
    with cols[1]:
        render_bounded_image(mask_img, caption=f"Mask dự đoán (thr={threshold:.2f})", max_width_px=280)
    if gt_mask is not None:
        err_img = draw_crosshair_and_roi(build_error_map(pred_mask, gt_mask), point=point, roi=roi)
        with cols[2]:
            render_bounded_image(err_img, caption="Bản đồ đối chiếu (TP/FP/FN)", max_width_px=280, legend_kind="error")

    if gt_mask is not None:
        metrics = evaluate_segmentation(res.prob_map, gt_mask, threshold=threshold)
        m1, m2, m3, m4 = st.columns(4)
        if gt_role_label == "condition":
            m1.metric("Độ khớp IoU (cond)", f"{metrics['iou']:.4f}", help="Đo độ khớp hình dạng với mask điều kiện (không phải Expert GT).")
            m2.metric("Độ khớp Dice (cond)", f"{metrics['dice']:.4f}")
        else:
            m1.metric("Image IoU", f"{metrics['iou']:.4f}")
            m2.metric("Dice", f"{metrics['dice']:.4f}")
        m3.metric("Boundary F1", f"{metrics['boundary_f1']:.4f}", help="Dung sai biên giãn nở 2 px.")
        m4.metric("Diện tích", f"{fg_pct:.1f}%", f"{fg_px:,} px")
        return metrics

    m1, m2 = st.columns(2)
    m1.metric("Diện tích dự đoán", f"{fg_pct:.1f}%", f"{fg_px:,} px")
    m2.metric("Xác suất tối đa", f"{float(res.prob_map.max()):.4f}")
    return None


def main() -> None:
    try:
        st.set_page_config(page_title="Polyp-DDPM Research Studio", page_icon="🔬", layout="wide")
    except Exception:
        pass
    inject_studio_css()
    render_hero(
        "Polyp-DDPM Research Studio — Segmentation Lab",
        "Pipeline giải thích liên tục: Tiền xử lý → Đặc trưng → Logits/Mask → Kết quả → XAI",
    )

    render_anchor_nav(
        [
            ("s1", "S1. Đầu vào & Tiền xử lý"),
            ("s2", "S2. Đặc trưng mô hình"),
            ("s3", "S3. Logits → Mask"),
            ("s4", "S4. Kết quả"),
            ("s5", "S5. XAI (Grad-CAM & IG)"),
        ]
    )

    seg_models = [m for m in list_available_models(verify_hashes=False) if m.stage == "segmentation"]
    avail_models = [m for m in seg_models if m.status == ModelStatus.AVAILABLE]
    unavail_models = [m for m in seg_models if m.status != ModelStatus.AVAILABLE]

    if not avail_models:
        st.error("Chưa có checkpoint phân đoạn nào sẵn sàng (`AVAILABLE`).")
        render_disclaimer()
        return

    split_info = load_kvasir_split42()
    etis_info = load_external_dataset("ETIS")
    hk_info = load_external_dataset("HyperKvasir")
    gen_handoff: Optional[CrossPageGenSample] = st.session_state.get("cross_page_gen_sample")

    source_options = [
        "Kvasir-SEG Test100 (split42)",
        "Kvasir-SEG Train900 (split42)",
        "ETIS-LaribPolypDB (196)",
        "HyperKvasir (1,000)",
        "Upload Image",
    ]
    if gen_handoff is not None:
        source_options.insert(0, "Từ Generative Studio (ảnh sinh)")

    with st.sidebar:
        st.markdown("### Nguồn & Mô hình")
        source_mode = st.radio("Nguồn ảnh", source_options, index=0)
        compare_mode = st.checkbox("So sánh A/B hai mô hình", value=False)
        model_names = {m.name: m for m in avail_models}
        m1_name = st.selectbox("Mô hình A", list(model_names.keys()), index=0)
        m2_name = None
        if compare_mode:
            others = [n for n in model_names if n != m1_name] or list(model_names.keys())
            m2_name = st.selectbox("Mô hình B", others, index=0)

        alpha = st.slider("Độ mờ Overlay", 0.10, 0.90, 0.45, 0.05)

    rgb_raw: Optional[np.ndarray] = None
    gt_mask: Optional[np.ndarray] = None
    gt_role_label = "gt"
    sample_label = "uploaded"

    if source_mode == "Từ Generative Studio (ảnh sinh)" and gen_handoff is not None:
        rgb_raw = gen_handoff.image
        gt_mask = preprocess_gt_mask(gen_handoff.condition_mask, image_size=256)
        gt_role_label = "condition"
        sample_label = f"gen_seed{gen_handoff.seed}"
    elif source_mode.startswith("Kvasir-SEG") and split_info["available"]:
        subset = "test" if "Test100" in source_mode else "train"
        ids = split_info["split"][subset]
        sid = st.selectbox(f"Chọn mẫu {subset.upper()} ({len(ids)} ảnh)", ids, index=0)
        sample_label = f"{subset}_{sid}"
        rgb_raw, gt_mask = _load_sample_pair(split_info, sid)
    elif source_mode.startswith("ETIS") and etis_info["available"]:
        sid = st.selectbox(f"Chọn mẫu ETIS ({len(etis_info['ids'])} ảnh)", etis_info["ids"], index=0)
        sample_label = f"etis_{sid}"
        rgb_raw, gt_mask = _load_sample_pair(etis_info, sid)
    elif source_mode.startswith("HyperKvasir") and hk_info["available"]:
        sid = st.selectbox(f"Chọn mẫu HyperKvasir ({len(hk_info['ids'])} ảnh)", hk_info["ids"], index=0)
        sample_label = f"hk_{sid}"
        rgb_raw, gt_mask = _load_sample_pair(hk_info, sid)
    else:
        c_up1, c_up2 = st.columns(2)
        up_img = c_up1.file_uploader("Tải ảnh nội soi RGB", type=["png", "jpg", "jpeg"])
        up_gt = c_up2.file_uploader("Nhãn tham chiếu tùy chọn", type=["png", "jpg", "jpeg"])
        if up_img is not None:
            rgb_raw = np.asarray(Image.open(up_img).convert("RGB"))
            sample_label = up_img.name
        if up_gt is not None:
            gt_mask = preprocess_gt_mask(np.asarray(Image.open(up_gt)), image_size=256)

    if rgb_raw is None:
        st.info("Chọn mẫu dữ liệu hoặc tải ảnh lên để chạy pipeline phân đoạn.")
        render_disclaimer()
        return

    rgb_256 = resize_rgb(rgb_raw, 256)
    image_sha = hash_array(rgb_raw)
    info_a = model_names[m1_name]
    ckpt_sha_a = info_a.actual_sha256 or info_a.expected_sha256 or "unverified"
    prof_a = info_a.preprocess or "imagenet_rgb_[0,1]"
    run_key = build_seg_run_key(image_sha, info_a.id, ckpt_sha_a, 256, prof_a)
    if m2_name:
        info_b = model_names[m2_name]
        ckpt_sha_b = info_b.actual_sha256 or info_b.expected_sha256 or "unverified"
        prof_b = info_b.preprocess or "imagenet_rgb_[0,1]"
        run_key = f"{run_key}__{info_b.id}:{ckpt_sha_b[:12]}:{prof_b}"

    has_run = st.session_state.get("seg_run_key") == run_key and "seg_results" in st.session_state
    has_features = st.session_state.get("seg_feat_key") == run_key and "seg_features" in st.session_state
    has_xai = st.session_state.get("seg_xai_key") == run_key and "seg_xai_bundle" in st.session_state

    render_pipeline_bar(
        [
            ("S1. Đầu vào", "ready", f"{rgb_raw.shape[1]}×{rgb_raw.shape[0]}"),
            ("S2. Đặc trưng", "ready" if has_features else "idle", "Encoder→Head" if has_features else "Chờ chạy"),
            ("S3. Logits/Mask", "ready" if has_run else "idle", "Sigmoid→Thr" if has_run else "Chờ chạy"),
            ("S4. Kết quả", "ready" if has_run else "idle", f"{len(st.session_state.get('seg_results', {}))} model" if has_run else "Chờ chạy"),
            ("S5. XAI", "ready" if has_xai else "idle", "Grad-CAM & IG" if has_xai else "Chờ chạy"),
        ]
    )

    run_all = st.button("Phân tích toàn bộ (Run Full Pipeline)", type="primary", use_container_width=True)
    if run_all:
        prog = st.progress(0, text="Đang tiền xử lý & nạp mô hình...")
        prep_a = inspect_preprocessing(rgb_raw, image_size=256, preprocess_profile=prof_a)
        results = {}
        xai_bundle = {}
        feat_caps = []
        active_names = [m1_name, m2_name] if m2_name else [m1_name]
        arch_spec = get_architecture_spec(info_a.architecture)

        for idx_m, m_name in enumerate(active_names):
            info = model_names[m_name]
            prof_m = info.preprocess or "imagenet_rgb_[0,1]"
            prep_m = prep_a if m_name == m1_name else inspect_preprocessing(rgb_raw, image_size=256, preprocess_profile=prof_m)
            model = _get_cached_segmenter(info.id, info.checkpoint_path, info.expected_sha256 or "")
            prog.progress(20 + idx_m * 20, text=f"Đang suy diễn {m_name}...")
            res = segment(
                rgb_raw,
                SegmentRecipe(model_id=info.id, threshold=0.5, image_size=256, preprocess_version=prof_m),
                model_info=info,
                loaded_model=model,
            )
            results[m_name] = res
            if idx_m == 0:
                prog.progress(45, text="Đang capture feature maps các tầng...")
                feat_caps = capture_feature_maps(
                    model, prep_m["tensor"].to(res.device), info.architecture, arch_spec["hook_candidates"][:4], max_channels=4
                )
            prog.progress(65 + idx_m * 15, text=f"Đang tính Grad-CAM & Integrated Gradients ({m_name})...")
            xai_bundle[m_name] = _run_xai_for_model(
                model,
                info,
                rgb_raw,
                prep_m["tensor"],
                res,
                0.50,
                "pred_polyp",
                None,
                None,
                gt_mask,
                get_xai_target_layers(info.architecture)[0],
                12,
            )
        st.session_state["seg_run_key"] = run_key
        st.session_state["seg_results"] = results
        st.session_state["seg_feat_key"] = run_key
        st.session_state["seg_features"] = feat_caps
        st.session_state["seg_xai_key"] = run_key
        st.session_state["seg_xai_bundle"] = xai_bundle
        prog.progress(100, text="Hoàn thành toàn bộ pipeline!")
        prog.empty()
        has_run = has_features = has_xai = True

    # S1: Input & Preprocessing (always visible)
    render_section_header(
        "s1",
        "S1",
        "Ảnh đầu vào & Tiền xử lý",
        "RGB gốc → Resize Bilinear 256×256 → Chuẩn hóa ImageNet (thay đổi miền số cho mạng, giữ nguyên cấu trúc RGB)",
    )
    prep = inspect_preprocessing(rgb_raw, image_size=256, preprocess_profile=prof_a)
    s1_c1, s1_c2, s1_c3 = st.columns([1.2, 1.2, 1.6])
    with s1_c1:
        render_bounded_image(rgb_256, caption=f"Đầu vào {prep['orig_shape'][1]}×{prep['orig_shape'][0]} → 256×256", max_width_px=240)
    with s1_c2:
        if gt_mask is not None:
            role_txt = "Mask điều kiện (không phải GT)" if gt_role_label == "condition" else "Ground Truth (Nearest 256×256)"
            render_bounded_image(gt_mask * 255, caption=role_txt, max_width_px=240)
        else:
            st.info("Không có nhãn tham chiếu kèm theo.")
    with s1_c3:
        st.markdown("**3 kênh RGB (8-bit sau resize)**")
        render_thumbnail_strip(
            [
                (prep["resized_rgb"][:, :, 0], "Kênh R"),
                (prep["resized_rgb"][:, :, 1], "Kênh G"),
                (prep["resized_rgb"][:, :, 2], "Kênh B"),
            ]
        )
        st.caption(
            f"Tensor vào mạng: `shape={prep['shape']}`, `dtype={prep['dtype']}`, "
            f"`range=[{prep['min']:.2f}, {prep['max']:.2f}]`. Mask dùng nội suy Nearest-Neighbor để giữ nhãn nhị phân."
        )

    # S2: Feature Extraction
    arch_spec = get_architecture_spec(info_a.architecture)
    render_section_header(
        "s2",
        "S2",
        f"Biến đổi đặc trưng qua kiến trúc {arch_spec['title']}",
        " → ".join(arch_spec["stages"]),
    )
    if has_features:
        caps = st.session_state["seg_features"]
        st_cols = st.columns(len(caps)) if caps else []
        for col, cap in zip(st_cols, caps):
            with col:
                st.markdown(f"**`{cap.layer_name}`**")
                st.caption(f"shape `{cap.shape}`")
                render_thumbnail_strip(
                    [(cmap_u8, f"Ch {c_idx}") for c_idx, cmap_u8, _, _ in cap.channel_maps[:4]]
                )
        st.caption("Các bản đồ kích hoạt đã học được thu nhận trực tiếp từ lượt forward thực tế (không gán nhãn giải phẫu tùy ý).")
    else:
        st.info("Nhấn **Phân tích toàn bộ** ở trên để hiển thị feature maps thực tế từ các tầng của mô hình.")

    if not has_run:
        render_disclaimer()
        return

    results = st.session_state["seg_results"]
    res_a = results[m1_name]

    # Optional Pixel / ROI interaction (no default crosshair or ROI box on image!)
    with st.expander("Khám phá Pixel / Vẽ vùng ROI tùy chọn (không mặc định che ảnh)"):
        ic1, ic2, ic3 = st.columns(3)
        enable_pt = ic1.checkbox("Đánh dấu Pixel kiểm tra", value=False, key="v2_enable_pt")
        px_x = int(ic2.number_input("Pixel X", 0, 255, 128, 1, key="v2_px_x", disabled=not enable_pt))
        px_y = int(ic3.number_input("Pixel Y", 0, 255, 128, 1, key="v2_px_y", disabled=not enable_pt))
        enable_roi = st.checkbox("Chọn khung ROI cho XAI", value=False, key="v2_enable_roi")
        custom_roi: Optional[Tuple[int, int, int, int]] = None
        if enable_roi:
            rc1, rc2, rc3, rc4 = st.columns(4)
            custom_roi = (
                int(rc1.number_input("x0", 0, 254, 64, key="v2_rx0")),
                int(rc2.number_input("y0", 0, 254, 64, key="v2_ry0")),
                int(rc3.number_input("x1", 1, 256, 192, key="v2_rx1")),
                int(rc4.number_input("y1", 1, 256, 192, key="v2_ry1")),
            )
    active_point = (px_x, px_y) if enable_pt else None
    active_roi = custom_roi if enable_roi else None

    # S3: Logits -> Sigmoid -> Threshold Mask
    render_section_header(
        "s3",
        "S3",
        "Từ Logits đến Vùng phân đoạn",
        "Raw Logits z  →  p = sigmoid(z) ∈ [0, 1]  →  Mask = (p ≥ threshold)",
    )
    threshold = st.slider(
        "Ngưỡng phân đoạn (Threshold) — cập nhật tức thì không chạy lại mạng",
        0.05,
        0.95,
        0.50,
        0.05,
        key="v2_thr_slider",
    )
    pred_a = (res_a.prob_map >= threshold).astype(np.uint8)
    logits_src = res_a.logits if res_a.logits is not None else np.zeros_like(res_a.prob_map)
    l_hm, zmin, zmax = make_logits_heatmap(logits_src)
    p_hm = make_probability_heatmap(res_a.prob_map)
    m_hm = np.stack([pred_a * 255] * 3, axis=-1)

    c3_1, c3_2, c3_3 = st.columns(3)
    with c3_1:
        render_bounded_image(
            draw_crosshair_and_roi(l_hm, point=active_point, roi=active_roi),
            caption="1. Raw Logits z",
            max_width_px=260,
            legend_kind="logits",
            vmin=zmin,
            vmax=zmax,
        )
    with c3_2:
        render_bounded_image(
            draw_crosshair_and_roi(p_hm, point=active_point, roi=active_roi),
            caption="2. Xác suất p = sigmoid(z)",
            max_width_px=260,
            legend_kind="probability",
            vmin=0.0,
            vmax=1.0,
        )
    with c3_3:
        render_bounded_image(
            draw_crosshair_and_roi(m_hm, point=active_point, roi=active_roi),
            caption=f"3. Mask nhị phân (thr={threshold:.2f})",
            max_width_px=260,
        )
    if active_point is not None:
        px_info = inspect_pixel(res_a, active_point[0], active_point[1], rgb_256, threshold, gt_mask=gt_mask)
        st.code(px_info["formula"], language="text")
        st.caption(f"Tọa độ ảnh gốc tương ứng: `{model_to_orig_coords(active_point[0], active_point[1], rgb_raw.shape[1], rgb_raw.shape[0])}` | RGB: `{px_info['rgb']}`")

    # S4: Results & Comparison (all models visible simultaneously)
    render_section_header("s4", "S4", "Kết quả phân đoạn & Đối chiếu")
    m_a = _render_model_result_row(
        m1_name, rgb_256, gt_mask, gt_role_label, res_a, threshold, alpha, active_point, active_roi
    )
    if m2_name and m2_name in results:
        st.divider()
        m_b = _render_model_result_row(
            m2_name, rgb_256, gt_mask, gt_role_label, results[m2_name], threshold, alpha, active_point, active_roi
        )
        if m_a and m_b:
            st.markdown("**Chênh lệch B − A**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Metric": k,
                            m1_name: round(m_a[k], 4),
                            m2_name: round(m_b[k], 4),
                            "Delta (B - A)": f"{m_b[k] - m_a[k]:+.4f}",
                        }
                        for k in ["iou", "dice", "boundary_f1", "precision", "recall"]
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    ov_exp = make_mask_overlay(rgb_256, pred_a, alpha=alpha)
    zip_b, json_s, csv_s = build_seg_export_bundle(
        rgb_256, res_a, threshold, ov_exp, metrics=m_a, extra_meta={"sample_label": sample_label, "gt_role": gt_role_label}
    )
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button("Tải Bundle ZIP", data=zip_b, file_name=f"seg_{sample_label}.zip", mime="application/zip", use_container_width=True)
    dl2.download_button("Tải JSON", data=json_s, file_name=f"seg_{sample_label}.json", mime="application/json", use_container_width=True)
    dl3.download_button("Tải CSV", data=csv_s, file_name=f"seg_{sample_label}.csv", mime="text/csv", use_container_width=True)

    # S5: XAI in same image context
    render_section_header(
        "s5",
        "S5",
        "Giải thích mô hình (Grad-CAM & Integrated Gradients)",
        "Mặc định giải thích toàn vùng polyp dự đoán; đổi mục tiêu bên dưới để tính lại XAI mà không chạy lại phân đoạn",
    )
    t_opts = ["Toàn vùng polyp dự đoán"]
    if active_roi is not None:
        t_opts.append("ROI đang chọn")
    if active_point is not None:
        t_opts.append("Pixel đang chọn")
    if gt_mask is not None:
        t_opts.append("Vùng sai FP/FN (khi có GT)")

    xc1, xc2, xc3 = st.columns([1.4, 1.4, 1])
    t_choice = xc1.selectbox("Mục tiêu XAI (R)", t_opts, key="v2_xai_target")
    sel_layer = xc2.selectbox("Layer Grad-CAM (Model A)", get_xai_target_layers(info_a.architecture), key="v2_xai_layer")
    if xc3.button("Cập nhật giải thích", use_container_width=True):
        t_mode_map = {
            "Toàn vùng polyp dự đoán": "pred_polyp",
            "ROI đang chọn": "roi",
            "Pixel đang chọn": "pixel",
            "Vùng sai FP/FN (khi có GT)": "fp_fn",
        }
        xai_bundle = {}
        for m_name, m_res in results.items():
            m_info = model_names[m_name]
            m_prof = m_info.preprocess or "imagenet_rgb_[0,1]"
            m_prep = inspect_preprocessing(rgb_raw, image_size=256, preprocess_profile=m_prof)
            m_obj = _get_cached_segmenter(m_info.id, m_info.checkpoint_path, m_info.expected_sha256 or "")
            lyr = sel_layer if m_name == m1_name else get_xai_target_layers(m_info.architecture)[0]
            xai_bundle[m_name] = _run_xai_for_model(
                m_obj, m_info, rgb_raw, m_prep["tensor"], m_res, threshold, t_mode_map[t_choice], active_point, active_roi, gt_mask, lyr, 12
            )
        st.session_state["seg_xai_bundle"] = xai_bundle

    xai_bundle = st.session_state.get("seg_xai_bundle", {})
    for m_name, xdata in xai_bundle.items():
        st.markdown(f"**XAI — {m_name}** (`Target: {xdata['target_desc']}`)")
        g_res = xdata["gradcam"]
        ig_res = xdata["ig"]
        x_col1, x_col2 = st.columns(2)
        with x_col1:
            if g_res.ok:
                ov_cam = make_gradcam_overlay(rgb_256, g_res.cam_norm, alpha=alpha)
                render_bounded_image(
                    ov_cam,
                    caption=f"Grad-CAM ({g_res.target_layer}) | S_R={g_res.scalar_target_value:.3f}",
                    max_width_px=280,
                    legend_kind="gradcam",
                    legend_note="Vùng đóng góp vào điểm logits mục tiêu (không phải bằng chứng lâm sàng).",
                )
            else:
                st.warning(g_res.message)
        with x_col2:
            if ig_res.ok:
                hm_ig, p99_scale = make_signed_attribution_heatmap(ig_res.attr_signed, percentile_clip=99.0)
                render_bounded_image(
                    hm_ig,
                    caption=f"Integrated Gradients ({ig_res.steps} bước, baseline GaussianBlur)",
                    max_width_px=280,
                    legend_kind="signed",
                    vmin=-p99_scale,
                    vmax=p99_scale,
                    legend_note=f"Thang p99 đối xứng ±{p99_scale:.4f} (raw |max|={ig_res.vmax:.4f}); Δ={ig_res.convergence_delta:.5f}.",
                )
            else:
                st.warning(ig_res.message)

    with st.expander("Chi tiết kỹ thuật (Run Key, Channel Stats & Missing Models)"):
        st.write(f"**Run Key:** `{run_key}`")
        st.dataframe(pd.DataFrame(prep["channel_stats"]), use_container_width=True, hide_index=True)
        if unavail_models:
            st.dataframe(
                pd.DataFrame([{"Model": m.name, "Status": m.status.value, "Reason": m.status_reason} for m in unavail_models]),
                use_container_width=True,
                hide_index=True,
            )

    render_disclaimer()


main()
