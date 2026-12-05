"""Generative Studio (V2): Continuous G1->G4 visual pipeline with full contact-sheet trajectory."""

import os
import uuid
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image
import streamlit as st
from huggingface_hub.utils import HFValidationError, validate_repo_id

from components.image_viewer import make_contour_overlay, make_signed_attribution_heatmap
from components.layout import (
    inject_studio_css,
    provenance_badge,
    render_anchor_nav,
    render_disclaimer,
    render_hero,
    render_section_header,
)
from components.mask_canvas import render_mask_editor
from components.pipeline_bar import render_pipeline_bar
from components.responsive_viewer import (
    draw_crosshair_and_roi,
    render_bounded_image,
    render_contact_sheet,
)
from polypgen.core.generation import export_generation_zip, load_diffusion_model
from polypgen.providers import GenerationRequest, HFZeroGPUProvider, LocalInferenceProvider
from polypgen.registry import list_available_models
from polypgen.schemas import ModelStatus
from polypgen.services.diffusion_trace import (
    compute_local_condition_sensitivity,
    inspect_condition_mask,
    tensor_to_display_rgb,
)
from polypgen.services.run_context import (
    CrossPageGenSample,
    build_gen_run_key,
    hash_array,
)
from polypgen.utils import detect_compute_device, load_kvasir_split42


@st.cache_resource(show_spinner="Đang tải checkpoint Polyp-DDPM 49k...")
def _get_cached_ddpm(model_id: str, ckpt_path: str, ckpt_sha: str):
    from polypgen.registry import get_model_info

    info = get_model_info(model_id, verify_hashes=False)
    return load_diffusion_model(info)


def _get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def main() -> None:
    try:
        st.set_page_config(page_title="Polyp-DDPM Research Studio", page_icon="🔬", layout="wide")
    except Exception:
        pass
    inject_studio_css()
    render_hero(
        "Polyp-DDPM Research Studio — Generative Studio",
        "Pipeline sinh ảnh 6 kênh có điều kiện mặt nạ: Mask → Trạng thái trung gian → Toàn bộ Trajectory → Ảnh hoàn thiện",
    )

    render_anchor_nav(
        [
            ("g1", "G1. Mask & Thiết lập"),
            ("g2", "G2. Phép tính & Trạng thái"),
            ("g3", "G3. Toàn bộ Trajectory"),
            ("g4", "G4. Ảnh hoàn thiện"),
        ]
    )

    gen_models = [m for m in list_available_models(verify_hashes=False) if m.stage == "generation"]
    avail_models = [m for m in gen_models if m.status == ModelStatus.AVAILABLE]
    device, _ = detect_compute_device()
    split_info = load_kvasir_split42()

    with st.sidebar:
        st.markdown("### Hạ tầng & Thiết lập")
        default_provider_idx = 0 if device == "cuda" else 2
        provider_choice = st.radio(
            "Inference Provider",
            ["Local CUDA", "Local CPU", "Hugging Face ZeroGPU"],
            index=default_provider_idx,
        )

        hf_space_id = ""
        hf_token = ""
        access_ok = True
        space_id_valid = False
        if provider_choice == "Hugging Face ZeroGPU":
            configured_space = _get_secret_or_env("HF_SPACE_ID").strip()
            configured_token = _get_secret_or_env("HF_TOKEN").strip() if configured_space else ""
            if configured_token:
                # The server token may only be sent to the configured Space.
                hf_space_id = configured_space
                hf_token = configured_token
                st.caption(f"HF Space: `{hf_space_id}`")
            else:
                hf_space_id = st.text_input("HF Space ID", value=configured_space, placeholder="username/polypgen-zerogpu")
                hf_token = st.text_input("HF Token", type="password", placeholder="hf_...")
            required_code = _get_secret_or_env("POLYPGEN_ACCESS_CODE", "")
            if required_code:
                entered_code = st.text_input("Demo Access Code", type="password")
                access_ok = entered_code == required_code
            hf_space_id = hf_space_id.strip()
            if hf_space_id:
                try:
                    validate_repo_id(hf_space_id)
                    space_id_valid = "/" in hf_space_id
                except HFValidationError:
                    pass
                if not space_id_valid:
                    st.warning("Nh?p HF Space ID theo d?ng username/space-name.")
            if st.button("Ki?m tra Remote Space", disabled=not (access_ok and space_id_valid), use_container_width=True):
                st.session_state["hf_space_status"] = (
                    hf_space_id,
                    HFZeroGPUProvider(space_id=hf_space_id, hf_token=hf_token).check_availability(),
                )
            checked_space, hf_status = st.session_state.get("hf_space_status", ("", None))
            if checked_space != hf_space_id or not access_ok:
                hf_status = None
            if hf_status is not None:
                if hf_status.available:
                    st.success(f"{hf_status.stage}: {hf_status.message}")
                else:
                    st.error(f"{hf_status.stage}: {hf_status.message}")

    if provider_choice == "Local CPU":
        provider = LocalInferenceProvider("cpu")
    elif provider_choice == "Local CUDA":
        provider = LocalInferenceProvider("cuda")
    else:
        provider = HFZeroGPUProvider(space_id=hf_space_id, hf_token=hf_token)

    # G1: Mask & Generation Setup
    render_section_header(
        "g1",
        "G1",
        "Mask điều kiện & Thiết lập sinh ảnh",
        "Mask nhị phân 256×256 (Nearest-Neighbor) → lặp 3 kênh {-1, +1} ghép với x_t thành đầu vào 6 kênh cho U-Net",
    )
    model_map = {m.name: m for m in avail_models} if avail_models else {"Polyp-DDPM (49k)": None}
    tb1, tb2, tb3, tb4 = st.columns([1.4, 1.4, 0.8, 0.8])
    selected_name = tb1.selectbox("Mô hình Diffusion", list(model_map.keys()), index=0)
    selected_info = model_map[selected_name]
    mode = tb2.selectbox(
        "Recipe lấy mẫu",
        ["full_reverse (250 bước, mask-only)", "protected_reverse (120 bước, cần reference)"],
        index=0,
    )
    is_protected = mode.startswith("protected_reverse")
    recipe_id = "protected_reverse_120" if is_protected else "full_reverse_250"
    base_seed = int(tb3.number_input("Base Seed", 0, 999999, 42, 1))
    n_vars = int(tb4.slider("Số seed", 1, 4, 1))

    g1_left, g1_right = st.columns([3, 2])
    with g1_left:
        mask_u8 = render_mask_editor(split_info, key_prefix="gen_studio")

    ref_rgb = None
    with g1_right:
        if mask_u8 is not None:
            m_info = inspect_condition_mask(mask_u8)
            st.markdown(
                f"**Metadata Mask:** `256×256` · Diện tích `{m_info['fg_pct']:.2f}%` (`{m_info['fg_pixels']:,} px`) · `{m_info['num_components']}` thành phần"
            )
            st.caption(f"Tensor điều kiện: `{m_info['condition_shape']}`, miền `{m_info['condition_range']}`")
            for w in m_info["warnings"]:
                st.warning(w)
        else:
            st.info("Vẽ mask, tải PNG hoặc chọn mẫu để xem thông số.")

        if is_protected:
            st.markdown("**Ảnh Reference (bắt buộc cho `protected_reverse`)**")
            ref_up = st.file_uploader("Tải ảnh nội soi RGB tham chiếu", type=["png", "jpg", "jpeg"])
            if ref_up is not None:
                ref_rgb = np.asarray(Image.open(ref_up).convert("RGB"))
                render_bounded_image(ref_rgb, caption="Reference RGB", max_width_px=240)

    seeds = [base_seed + i for i in range(n_vars)]
    mask_sha = hash_array(mask_u8)
    ref_sha = hash_array(ref_rgb) if ref_rgb is not None else None
    current_run_key = build_gen_run_key(
        mask_sha,
        selected_info.id if selected_info else "polyp_ddpm_diffusion",
        recipe_id,
        seeds,
        256,
        ref_sha,
    )

    results = st.session_state.get("last_gen_results")
    last_run_key = st.session_state.get("last_gen_run_key")
    is_stale = bool(results) and (last_run_key != current_run_key)
    has_trace = bool(results) and (bool(results[0].trace_data) or bool(results[0].trace_frames))

    render_pipeline_bar(
        [
            ("G1. Mask", "ready" if (mask_u8 is not None and mask_u8.max() > 0) else "idle", f"{inspect_condition_mask(mask_u8)['fg_pct']:.1f}%" if mask_u8 is not None else ""),
            ("G2. Phép tính", "ready" if has_trace else "idle", "x_t, ε_pred, x0" if has_trace else "Chờ chạy"),
            ("G3. Trajectory", "ready" if has_trace else "idle", recipe_id),
            ("G4. Ảnh hoàn thiện", "ready" if results else "idle", f"{len(results)} seed" if results else ""),
        ]
    )

    provider_ready = True
    if provider_choice in ("Local CUDA", "Local CPU"):
        provider_ready = provider.check_availability().available
    else:
        provider_ready = space_id_valid and access_ok and (hf_status is None or hf_status.available)

    can_run = (
        (mask_u8 is not None)
        and (mask_u8.max() > 0)
        and (not is_protected or ref_rgb is not None)
        and provider_ready
        and not st.session_state.get("gen_in_progress", False)
    )

    run_clicked = st.button(
        f"Sinh ảnh & hiển thị quá trình ({provider_choice})",
        type="primary",
        disabled=not can_run,
        use_container_width=True,
    )

    if run_clicked and mask_u8 is not None:
        st.session_state["gen_in_progress"] = True
        try:
            req = GenerationRequest(
                mask=mask_u8,
                seeds=seeds,
                model_id=selected_info.id if selected_info else "polyp_ddpm_diffusion",
                recipe_id=recipe_id,
                capture_trace=True,
                image_size=256,
                reference_image=ref_rgb,
            )
            status_box = st.empty()
            if provider_choice in ("Local CPU", "Local CUDA") and selected_info is not None:
                diff = _get_cached_ddpm(selected_info.id, selected_info.checkpoint_path, selected_info.expected_sha256 or "")
                local_prov = LocalInferenceProvider("cuda" if provider_choice == "Local CUDA" else "cpu", cached_model=diff)
                status_box.info(f"Đang sinh {len(seeds)} seed & ghi nhận toàn bộ trajectory trên {provider_choice}...")
                resp = local_prov.run(req)
            else:
                status_box.info(f"Đang gửi job tới Hugging Face ZeroGPU ({hf_space_id})...")
                resp = provider.run(req, status_callback=lambda msg: status_box.info(f"ZeroGPU: {msg}"))

            if resp.ok:
                run_id = uuid.uuid4().hex[:10]
                for r in resp.results:
                    r.run_id = run_id
                st.session_state["last_gen_results"] = resp.results
                st.session_state["last_gen_timings"] = resp.stage_timings_ms
                st.session_state["last_gen_run_key"] = current_run_key
                st.session_state.pop("gen_export_cache", None)
                results = resp.results
                is_stale = False
                status_box.success(f"Hoàn thành {len(resp.results)} ảnh qua {resp.provider}.")
            else:
                status_box.empty()
                st.error(f"**Sinh ảnh thất bại [{resp.error.code}]:** {resp.error.message}")
        finally:
            st.session_state["gen_in_progress"] = False

    if not results:
        render_disclaimer()
        return

    if is_stale:
        st.markdown(
            '<div class="stale-banner"><strong>Trạng thái chưa khớp input mới:</strong> Kết quả bên dưới thuộc mask/cấu hình trước đó. Nhấn <strong>Sinh ảnh & hiển thị quá trình</strong> để cập nhật.</div>',
            unsafe_allow_html=True,
        )

    # Seed selector when multiple seeds were generated (each seed keeps its own trajectory!)
    seed_idx = 0
    if len(results) > 1:
        seed_idx = st.selectbox(
            "Chọn Seed để xem trajectory & trạng thái trung gian tương ứng",
            list(range(len(results))),
            format_func=lambda i: f"Seed {results[i].seed}",
            key="gen_active_seed_idx",
        )
    active_res = results[seed_idx]
    tdata = active_res.trace_data

    # G2: Computation Diagram & Intermediate States
    render_section_header(
        "g2",
        "G2",
        "Sơ đồ phép tính & Trạng thái trung gian",
        "Mask {-1,+1} + Nhiễu x_t → U-Net (6 kênh, 28.45M) dự đoán ε_pred → Ước lượng x0_estimate → Cập nhật x_{t-1}",
    )
    if tdata and tdata.get("records"):
        records = tdata["records"]
        milestone_idx = st.slider(
            "Mốc phân tích tensor chi tiết (chỉ đọc dữ liệu đã ghi, không chạy lại mô hình)",
            0,
            len(records) - 1,
            value=min(len(records) - 1, len(records) // 2),
            key="g2_milestone_idx",
        )
        rec = records[milestone_idx]
        t_val = rec["timestep"]
        abar = rec["alpha_bar"]
        st.code(
            f"t = {t_val} (Update #{rec['update_idx']}) | alpha_bar_t = {abar:.5f} | "
            f"x0_estimate = (x_t - {np.sqrt(max(0.0, 1.0 - abar)):.4f} * epsilon_pred) / {np.sqrt(abar):.4f}",
            language="text",
        )

        xt_rgb, xt_map = tensor_to_display_rgb(rec["x_t"], kind="image")
        eps_rgb, eps_map = tensor_to_display_rgb(rec["epsilon_pred"], kind="noise")
        x0_rgb, x0_map = tensor_to_display_rgb(rec["x0_clipped"], kind="image")

        c2_1, c2_2, c2_3 = st.columns(3)
        with c2_1:
            render_bounded_image(xt_rgb, caption=f"x_t (trước update, t={t_val}) | {xt_map}", max_width_px=260)
        with c2_2:
            render_bounded_image(eps_rgb, caption=f"ε_pred U-Net (t={t_val}) | {eps_map}", max_width_px=260)
        with c2_3:
            render_bounded_image(x0_rgb, caption=f"x0_estimate sau clamp (t={t_val}) | {x0_map}", max_width_px=260)

        if tdata.get("recipe_id") == "protected_reverse_120":
            st.markdown("**Protected Refinement (`protected_reverse_120`)**")
            pm = tdata.get("protection_masks", {})
            pr_cols = st.columns(3)
            if tdata.get("partial_noisy_init") is not None:
                p_init, _ = tensor_to_display_rgb(tdata["partial_noisy_init"], kind="image")
                with pr_cols[0]:
                    render_bounded_image(p_init, caption="Partial Noising Init (t=119)", max_width_px=220)
            if "foreground" in pm and "boundary_band" in pm:
                reg = np.zeros((256, 256, 3), dtype=np.uint8)
                reg[:, :, 1] = (pm["foreground"] * 220).astype(np.uint8)
                reg[:, :, 0] = (pm["boundary_band"] * 235).astype(np.uint8)
                with pr_cols[1]:
                    render_bounded_image(reg, caption="Foreground (Xanh) & Boundary Band (Đỏ)", max_width_px=220)
            if "after_chroma" in tdata:
                a_u8 = (np.transpose(tdata["after_chroma"], (1, 2, 0)) * 255.0).clip(0, 255).astype(np.uint8)
                ab_s = tdata.get("chroma_shift_ab", [0.0, 0.0])
                with pr_cols[2]:
                    render_bounded_image(a_u8, caption=f"Sau Chroma (Δa*={ab_s[0]:+.4f}, Δb*={ab_s[1]:+.4f})", max_width_px=220)

        with st.expander("Phân tích nâng cao: Local Condition Sensitivity (chỉ khả dụng Local)"):
            if provider_choice in ("Local CPU", "Local CUDA") and selected_info is not None:
                if st.button("Tính Condition Sensitivity tại mốc này", key="v2_btn_sens"):
                    diff = _get_cached_ddpm(selected_info.id, selected_info.checkpoint_path, selected_info.expected_sha256 or "")
                    s_res = compute_local_condition_sensitivity(
                        diff, rec["x_t"], t_val, active_res.mask, (64, 64, 192, 192), clamp_x0=True, device=detect_compute_device()[0]
                    )
                    if s_res.ok:
                        hm, sc = make_signed_attribution_heatmap(s_res.signed_map)
                        render_bounded_image(draw_crosshair_and_roi(hm, roi=(64, 64, 192, 192)), caption=s_res.target_desc, max_width_px=260, legend_kind="signed", vmin=-sc, vmax=sc)
                    else:
                        st.warning(s_res.message)
            else:
                st.info("Remote provider không hỗ trợ backward gradient theo condition.")
    else:
        st.info("Backend hiện tại chỉ trả về các frame ảnh (legacy trace) — chưa có tensor ε_pred và x0_estimate.")

    # G3: ALL CAPTURED FRAMES IN A CONTACT-SHEET GRID
    render_section_header("g3", "G3", "Toàn bộ Trajectory khử nhiễu (Contact Sheet)")
    if tdata and tdata.get("all_previews"):
        previews = tdata["all_previews"]
        n_tot = len(previews)
        st.caption(
            f"Đã ghi **{n_tot}/{n_tot} trạng thái thực** cho Seed {active_res.seed} "
            f"(1 trạng thái khởi tạo nhiễu + {n_tot - 1} cập nhật thực)."
        )
        # Highlight strip of 8 evenly spaced milestones
        hi_indices = sorted(set(np.linspace(0, n_tot - 1, min(8, n_tot), dtype=int).tolist()))
        hi_cols = st.columns(len(hi_indices))
        for hc, hi in zip(hi_cols, hi_indices):
            img_p, lbl_p = previews[hi]
            with hc:
                render_bounded_image(img_p, caption=lbl_p, max_width_px=150)

        st.markdown("**Toàn bộ các frame đã ghi theo thứ tự thời gian**")
        render_contact_sheet(previews)
    elif active_res.trace_frames:
        n_leg = len(active_res.trace_frames)
        st.caption(f"Backend legacy: đã ghi **{n_leg}/{n_leg} mốc** cho Seed {active_res.seed}.")
        render_contact_sheet(active_res.trace_frames)
    else:
        st.info("Không có frame trajectory nào được ghi cho lượt này.")

    # G4: Final Generated Images & Cross-Page Link
    render_section_header("g4", "G4", "Ảnh hoàn thiện & Sử dụng cho Phân đoạn")
    st.markdown(
        f"{provenance_badge(active_res.provenance.value)} &nbsp; `recipe={active_res.recipe_id}` · `device={active_res.device}` · `run={active_res.run_id or 'live'}`",
        unsafe_allow_html=True,
    )
    show_cond_contour = st.checkbox("Hiện contour mask điều kiện trên ảnh sinh", value=False, key="v2_gen_contour")
    g4_cols = st.columns(2 if len(results) >= 2 else 1)
    for i, r in enumerate(results):
        with g4_cols[i % len(g4_cols)]:
            disp = make_contour_overlay(r.image, (r.mask > 127).astype(np.uint8), alpha=0.25) if show_cond_contour else r.image
            render_bounded_image(disp, caption=f"Seed {r.seed} ({r.latency_ms / 1000.0:.1f}s)", max_width_px=320)
            if st.button(f"Phân tích ảnh này trong Segmentation Lab (Seed {r.seed})", key=f"v2_handoff_{r.seed}_{r.run_id}", use_container_width=True):
                st.session_state["cross_page_gen_sample"] = CrossPageGenSample(
                    image=r.image.copy(),
                    condition_mask=r.mask.copy(),
                    seed=r.seed,
                    model_id=r.model_id,
                    recipe_id=r.recipe_id,
                    checkpoint_sha256=r.checkpoint_sha256,
                    run_id=r.run_id,
                    provenance=r.provenance.value,
                    image_sha256=hash_array(r.image),
                    mask_sha256=hash_array(r.mask),
                )
                st.switch_page("pages/segmentation_lab.py")

    # Compact Export (single prepare per run_id)
    exp_cache = st.session_state.get("gen_export_cache")
    if not (exp_cache and exp_cache.get("run_id") == active_res.run_id):
        if st.button("Chuẩn bị tải cặp ảnh–mask (ZIP)", key="v2_prep_zip"):
            zb, _ = export_generation_zip(results, persist_to_disk=True)
            st.session_state["gen_export_cache"] = {"run_id": active_res.run_id, "zip_bytes": zb}
            exp_cache = st.session_state["gen_export_cache"]
    if exp_cache and exp_cache.get("run_id") == active_res.run_id:
        st.download_button(
            "Tải Bundle ZIP (Ảnh + Condition Mask + Manifest)",
            data=exp_cache["zip_bytes"],
            file_name=f"polypgen_seed{results[0].seed}_n{len(results)}.zip",
            mime="application/zip",
        )

    with st.expander("Chi tiết kỹ thuật"):
        st.write(f"**Run Key:** `{last_run_key}`")
        st.write(f"**Model:** `{active_res.model_id}` | `ckpt={active_res.checkpoint_sha256[:16]}...`")

    render_disclaimer()


main()
