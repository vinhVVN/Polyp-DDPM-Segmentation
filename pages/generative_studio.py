"""Generative Studio (P0): Mask-conditioned Polyp-DDPM synthesis via Local CPU/CUDA or HF ZeroGPU."""

import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from components.layout import provenance_badge, render_disclaimer, render_hero
from components.mask_canvas import render_mask_editor
from polypgen.core.generation import export_generation_zip, load_diffusion_model
from polypgen.providers import (
    GenerationRequest,
    HFZeroGPUProvider,
    LocalInferenceProvider,
)
from polypgen.registry import list_available_models
from polypgen.schemas import ModelStatus
from polypgen.utils import detect_compute_device, load_kvasir_split42


@st.cache_resource(show_spinner="Loading Polyp-DDPM 49k checkpoint...")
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
    render_hero(
        "Generative Studio",
        "Mask-Conditioned Polyp-DDPM (28.45M UNet, 250-Step Cosine Diffusion) & Real Timestep Trace",
    )

    gen_models = [m for m in list_available_models(verify_hashes=False) if m.stage == "generation"]
    avail_models = [m for m in gen_models if m.status == ModelStatus.AVAILABLE]
    device, device_desc = detect_compute_device()
    split_info = load_kvasir_split42()

    with st.sidebar:
        st.markdown("### Inference Settings")
        default_provider_idx = 0 if device == "cuda" else 2  # Prefer ZeroGPU when local has no CUDA
        provider_choice = st.radio(
            "Inference Provider",
            ["Local CUDA", "Local CPU", "Hugging Face ZeroGPU"],
            index=default_provider_idx,
        )

        hf_space_id = ""
        hf_token = ""
        access_ok = True
        if provider_choice == "Hugging Face ZeroGPU":
            hf_space_id = st.text_input(
                "HF Space ID",
                value=_get_secret_or_env("HF_SPACE_ID", ""),
                placeholder="username/polypgen-zerogpu",
            )
            hf_token = st.text_input(
                "HF Token (required if Space is Private)",
                value=_get_secret_or_env("HF_TOKEN", ""),
                type="password",
                placeholder="hf_...",
            )
            required_code = _get_secret_or_env("POLYPGEN_ACCESS_CODE", "")
            if required_code:
                entered_code = st.text_input("Demo Access Code", type="password")
                access_ok = entered_code == required_code
                if not access_ok:
                    st.warning("Enter the owner's Demo Access Code to enable ZeroGPU.")

            if st.button("Check Remote Space Status", use_container_width=True):
                prov = HFZeroGPUProvider(space_id=hf_space_id, hf_token=hf_token)
                st.session_state["hf_status"] = prov.check_availability()

            hf_status = st.session_state.get("hf_status")
            if hf_status is not None:
                if hf_status.available:
                    st.success(f"{hf_status.stage}: {hf_status.message}")
                else:
                    st.error(f"{hf_status.stage}: {hf_status.message}")

        st.divider()
        st.markdown("### Generation Controls")
        model_map = {m.name: m for m in avail_models} if avail_models else {"Polyp-DDPM (49k)": None}
        selected_name = st.selectbox("Diffusion Model", list(model_map.keys()), index=0)
        selected_info = model_map[selected_name]

        mode = st.radio(
            "Sampling Mode",
            ["full_reverse (250 steps, mask-only)", "protected_reverse (120 steps, requires reference)"],
            index=0,
        )
        is_protected = mode.startswith("protected_reverse")
        if is_protected:
            st.caption("`protected_reverse` requires a valid RGB reference image and cannot run on mask-only input.")

        base_seed = int(st.number_input("Base Seed", min_value=0, max_value=999999, value=42, step=1))
        n_vars = int(st.slider("Number of Seed Variations", min_value=1, max_value=4, value=1))
        capture_trace = st.checkbox("Capture Real Timestep Trace (t=250→0)", value=True, disabled=is_protected)

    # Provider readiness check
    if provider_choice == "Local CPU":
        provider = LocalInferenceProvider("cpu")
        st.warning(
            f"**CPU Showcase Runtime ({device_desc}):** 250-step DDPM reverse sampling on CPU is slow (~1–3+ min/image). "
            "Switch to **Hugging Face ZeroGPU** in the sidebar for fast GPU inference."
        )
    elif provider_choice == "Local CUDA":
        provider = LocalInferenceProvider("cuda")
        st_cuda = provider.check_availability()
        if not st_cuda.available:
            st.error(f"**Local CUDA Unavailable:** {st_cuda.message}")
    else:
        provider = HFZeroGPUProvider(space_id=hf_space_id, hf_token=hf_token)
        if not hf_space_id.strip():
            st.info("Configure **HF Space ID** in the sidebar (or `HF_SPACE_ID` in `.streamlit/secrets.toml`) to run ZeroGPU.")
        elif st.session_state.get("hf_status") and not st.session_state["hf_status"].available:
            st.error(f"**Remote Space Unavailable:** {st.session_state['hf_status'].message}")

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("### 1. Conditioning Mask Input (256×256 Binary)")
        mask_u8 = render_mask_editor(split_info, key_prefix="gen_studio")

    ref_rgb = None
    if is_protected:
        with col_right:
            st.markdown("### Reference Image (Required)")
            ref_up = st.file_uploader("Upload Reference RGB Image", type=["png", "jpg", "jpeg"])
            if ref_up is not None:
                ref_rgb = np.asarray(Image.open(ref_up).convert("RGB"))
                st.image(ref_rgb, caption="Reference Image", use_container_width=True)
    else:
        with col_right:
            st.markdown("### 2. Conditioning Contract Preview")
            if mask_u8 is not None:
                fg_pct = 100.0 * float((mask_u8 > 127).mean())
                st.image(mask_u8, caption=f"Binarized Mask (256×256) | Polyp Area: {fg_pct:.2f}%", use_container_width=True)
                if fg_pct == 0.0:
                    st.warning("Mask is completely blank (0% polyp area).")
                elif fg_pct > 95.0:
                    st.warning("Mask covers >95% of the frame.")
            else:
                st.info("Draw a mask, upload a PNG, or pick a Kvasir-SEG mask to preview.")

    provider_ready = True
    if provider_choice == "Local CUDA":
        provider_ready = provider.check_availability().available
    elif provider_choice == "Local CPU":
        provider_ready = provider.check_availability().available
    else:
        hf_st = st.session_state.get("hf_status")
        provider_ready = bool(hf_space_id.strip()) and access_ok and (hf_st is None or hf_st.available)

    can_run = (
        (mask_u8 is not None)
        and (mask_u8.max() > 0)
        and (not is_protected or ref_rgb is not None)
        and provider_ready
        and not st.session_state.get("gen_in_progress", False)
    )

    run_clicked = st.button(
        f"Run Live Polyp-DDPM Generation ({provider_choice})",
        type="primary",
        disabled=not can_run,
        use_container_width=True,
    )

    if run_clicked and mask_u8 is not None:
        st.session_state["gen_in_progress"] = True
        try:
            seeds = [base_seed + i for i in range(n_vars)]
            req = GenerationRequest(
                mask=mask_u8,
                seeds=seeds,
                model_id=selected_info.id if selected_info else "polyp_ddpm_diffusion",
                recipe_id="protected_reverse_120" if is_protected else "full_reverse_250",
                capture_trace=capture_trace,
                image_size=256,
                reference_image=ref_rgb,
            )

            status_box = st.empty()
            if provider_choice in ("Local CPU", "Local CUDA") and selected_info is not None:
                diff = _get_cached_ddpm(
                    selected_info.id, selected_info.checkpoint_path, selected_info.expected_sha256 or ""
                )
                local_prov = LocalInferenceProvider(
                    "cuda" if provider_choice == "Local CUDA" else "cpu",
                    cached_model=diff,
                )
                status_box.info(f"Running {provider_choice} inference for {len(seeds)} seed(s)...")
                resp = local_prov.run(req)
            else:
                status_box.info(f"Submitting job to Hugging Face ZeroGPU ({hf_space_id})...")
                resp = provider.run(req, status_callback=lambda msg: status_box.info(f"ZeroGPU: {msg}"))

            if resp.ok:
                status_box.success(f"Completed {len(resp.results)} sample(s) via {resp.provider}.")
                st.session_state["last_gen_results"] = resp.results
                st.session_state["last_gen_timings"] = resp.stage_timings_ms
            else:
                status_box.empty()
                err = resp.error
                st.error(
                    f"**Generation Failed [{err.code}] ({err.provider}):** {err.message}\n\n"
                    "No silent fallback to CPU was performed. Fix the remote issue or explicitly select **Local CPU**."
                )
        finally:
            st.session_state["gen_in_progress"] = False

    results = st.session_state.get("last_gen_results")
    if results:
        st.markdown("### 3. Generated Synthetic Polyp Gallery")
        st.markdown(
            f"{provenance_badge(results[0].provenance.value)} &nbsp; `model={results[0].model_id}` | `device={results[0].device}` | `ckpt={results[0].checkpoint_sha256[:10]}...`",
            unsafe_allow_html=True,
        )
        timings = st.session_state.get("last_gen_timings")
        if timings:
            st.caption("Stage timings (ms): " + " | ".join(f"`{k}={v}`" for k, v in timings.items()))

        cols = st.columns(len(results))
        for col, r in zip(cols, results):
            col.image(r.image, caption=f"Seed {r.seed} ({r.latency_ms/1000:.1f}s)", use_container_width=True)

        if results[0].trace_frames:
            st.markdown("### 4. Real Denoising Timestep Trace (Captured During Live Inference)")
            t_cols = st.columns(len(results[0].trace_frames))
            for tc, (frame_img, label) in zip(t_cols, results[0].trace_frames):
                tc.image(frame_img, caption=label, use_container_width=True)

        zip_bytes, run_dir = export_generation_zip(results, persist_to_disk=True)
        st.download_button(
            "Download Synthetic Bundle (PNGs + Mask + Provenance Manifest ZIP)",
            data=zip_bytes,
            file_name=f"polypgen_seed{results[0].seed}_n{len(results)}.zip",
            mime="application/zip",
            use_container_width=True,
        )
        if run_dir:
            st.caption(f"Saved run provenance to `{run_dir}`")

        # Section 5: Generation -> Segmentation (Mask-Consistency Proxy)
        st.divider()
        st.markdown("### 5. Generation → Segmentation (Mask-Consistency Proxy)")
        st.warning(
            "**Mask-Consistency Proxy Only:** Running a trained segmenter on a synthetic image and comparing "
            "against the conditioning mask measures shape consistency, **NOT** independent expert-annotated "
            "ground truth or downstream generalization."
        )
        seg_avail = [
            m for m in list_available_models(verify_hashes=False)
            if m.stage == "segmentation" and m.status == ModelStatus.AVAILABLE
        ]
        if not seg_avail:
            st.info("No segmentation checkpoint is currently AVAILABLE to run the consistency proxy.")
        else:
            from polypgen.core.evaluation import build_error_map, evaluate_segmentation, preprocess_gt_mask
            from polypgen.core.segmentation import load_segmentation_model, segment
            from polypgen.schemas import SegmentRecipe

            seg_map = {m.name: m for m in seg_avail}
            proxy_model_name = st.selectbox("Select Trained Segmenter for Consistency Check", list(seg_map.keys()), key="proxy_seg_select")
            if st.button("Run Segmentation Proxy on Generated Image(s)", use_container_width=True):
                p_info = seg_map[proxy_model_name]
                p_model = load_segmentation_model(p_info)
                cond_gt = preprocess_gt_mask(results[0].mask, image_size=256)
                proxy_rows = []
                p_cols = st.columns(len(results))
                for col, r in zip(p_cols, results):
                    s_res = segment(r.image, SegmentRecipe(model_id=p_info.id, threshold=0.5, image_size=256), model_info=p_info, loaded_model=p_model)
                    m_eval = evaluate_segmentation(s_res.prob_map, cond_gt, threshold=0.5)
                    flag = "Review (<0.50)" if m_eval["iou"] < 0.50 else "Consistent"
                    err = build_error_map(s_res.pred_mask, cond_gt)
                    col.image(err, caption=f"Seed {r.seed} | Proxy IoU={m_eval['iou']:.3f} ({flag})", use_container_width=True)
                    proxy_rows.append(
                        {
                            "Seed": r.seed,
                            "Proxy IoU": round(m_eval["iou"], 4),
                            "Proxy Dice": round(m_eval["dice"], 4),
                            "Proxy Boundary F1": round(m_eval["boundary_f1"], 4),
                            "Status": flag,
                        }
                    )
                st.dataframe(pd.DataFrame(proxy_rows), use_container_width=True, hide_index=True)

    render_disclaimer()


main()
