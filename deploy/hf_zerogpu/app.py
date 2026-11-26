"""Hugging Face ZeroGPU Gradio Service for Polyp-DDPM.

IMPORTANT: `spaces` MUST be imported before any CUDA initialization.
"""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import spaces  # noqa: E402 — must precede torch/CUDA initialization
import gradio as gr
import numpy as np
from PIL import Image
import torch

from model_loader import load_cpu_diffusion_model
from polyp_ddpm.generation.sampler import full_reverse, protected_reverse

ALLOWED_RECIPES = {"full_reverse_250", "protected_reverse_120"}
ZEROGPU_DURATION = int(os.getenv("HF_ZEROGPU_DURATION", "90"))
STARTUP_T0 = time.perf_counter()

# Load verified model on CPU at startup (never move to CUDA at global scope)
DIFF_MODEL = None
MODEL_META: Dict[str, Any] = {}
LOAD_ERROR: Optional[str] = None

try:
    DIFF_MODEL, MODEL_META = load_cpu_diffusion_model()
except Exception as exc:
    LOAD_ERROR = str(exc)


def _prepare_condition_mask(mask_img: Image.Image, image_size: int = 256) -> Tuple[np.ndarray, torch.Tensor]:
    if mask_img is None:
        raise ValueError("Input mask image is required.")
    pil_mask = mask_img.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    arr = np.asarray(pil_mask)
    if arr.max() == 0:
        raise ValueError("Conditioning mask is empty (no foreground polyp region).")
    binary_u8 = ((arr > 127).astype(np.uint8)) * 255
    y = torch.from_numpy((binary_u8 > 127).astype(np.float32))[None, None]
    cond = y.repeat(1, 3, 1, 1) * 2.0 - 1.0
    return binary_u8, cond


def health_check() -> Dict[str, Any]:
    """Lightweight diagnostic endpoint (does NOT allocate ZeroGPU)."""
    return {
        "status": "READY" if (DIFF_MODEL is not None and LOAD_ERROR is None) else "UNAVAILABLE",
        "contract_version": MODEL_META.get("contract_version", "1.0.0"),
        "model_id": MODEL_META.get("model_id", "polyp_ddpm_diffusion"),
        "checkpoint_sha256": MODEL_META.get("checkpoint_sha256"),
        "startup_load_ms": MODEL_META.get("startup_load_ms"),
        "zerogpu_duration_s": ZEROGPU_DURATION,
        "uptime_s": round(time.perf_counter() - STARTUP_T0, 2),
        "error": LOAD_ERROR,
    }


@spaces.GPU(duration=ZEROGPU_DURATION)
def generate_polyp(
    mask_image: Image.Image,
    seed: int = 42,
    recipe_id: str = "full_reverse_250",
    capture_trace: bool = False,
    reference_image: Optional[Image.Image] = None,
) -> Tuple[Image.Image, List[Tuple[Image.Image, str]], Dict[str, Any]]:
    """Run Polyp-DDPM inference on ZeroGPU and return CPU-resident images + metadata."""
    t_req0 = time.perf_counter()

    if DIFF_MODEL is None or LOAD_ERROR is not None:
        raise gr.Error(f"Model unavailable: {LOAD_ERROR}")

    if recipe_id not in ALLOWED_RECIPES:
        raise gr.Error(f"Invalid recipe_id '{recipe_id}'. Allowed: {sorted(ALLOWED_RECIPES)}")

    if recipe_id == "protected_reverse_120" and reference_image is None:
        raise gr.Error("protected_reverse_120 requires a reference RGB image.")

    seed_int = int(seed)
    if seed_int < 0 or seed_int > 2_147_483_647:
        raise gr.Error(f"Invalid seed: {seed_int}")

    image_size = int(MODEL_META.get("image_size", 256))
    _, cond_cpu = _prepare_condition_mask(mask_image, image_size=image_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DIFF_MODEL.to(device)
    cond = cond_cpu.to(device)

    trace_gallery: List[Tuple[Image.Image, str]] = []
    t_sample0 = time.perf_counter()
    with torch.inference_mode():
        if recipe_id == "full_reverse_250":
            out_tensor, raw_frames = full_reverse(
                DIFF_MODEL, cond, seed=seed_int, trace=bool(capture_trace)
            )
            for frame_t, label in raw_frames:
                vis = ((frame_t.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).byte().permute(1, 2, 0).numpy()
                trace_gallery.append((Image.fromarray(vis), label))
        else:
            ref_pil = reference_image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
            ref_arr = np.asarray(ref_pil, dtype=np.float32) / 255.0
            ref_t = torch.from_numpy(ref_arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
            out_tensor = protected_reverse(
                DIFF_MODEL,
                reference=ref_t,
                condition=cond,
                steps=120,
                seed=seed_int,
                cfg={},
            )
    sampling_ms = (time.perf_counter() - t_sample0) * 1000.0

    t_ser0 = time.perf_counter()
    rgb_arr = (out_tensor[0].clamp(0.0, 1.0) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    out_pil = Image.fromarray(rgb_arr)
    del cond, out_tensor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    serialization_ms = (time.perf_counter() - t_ser0) * 1000.0

    metadata = {
        "contract_version": MODEL_META.get("contract_version", "1.0.0"),
        "model_id": MODEL_META.get("model_id", "polyp_ddpm_diffusion"),
        "checkpoint_sha256": MODEL_META.get("checkpoint_sha256"),
        "recipe_id": recipe_id,
        "seed": seed_int,
        "image_size": image_size,
        "device_used": str(device),
        "sampling_ms": round(sampling_ms, 2),
        "serialization_ms": round(serialization_ms, 2),
        "total_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
    }
    return out_pil, trace_gallery, metadata


with gr.Blocks(title="PolypGen ZeroGPU Inference") as demo:
    gr.Markdown(
        "# PolypGen ZeroGPU Inference Service\n"
        "Mask-conditioned **Polyp-DDPM** (28.45M UNet, 250-step cosine diffusion). "
        "*For research and educational use only — not for clinical diagnosis.*"
    )

    with gr.Row():
        with gr.Column():
            mask_in = gr.Image(label="Conditioning Binary Mask (256x256)", type="pil")
            seed_in = gr.Number(label="Seed", value=42, precision=0)
            recipe_in = gr.Dropdown(
                label="Recipe",
                choices=["full_reverse_250", "protected_reverse_120"],
                value="full_reverse_250",
            )
            trace_in = gr.Checkbox(label="Capture Timestep Trace (t=250->0)", value=False)
            ref_in = gr.Image(label="Optional Reference RGB (only for protected_reverse_120)", type="pil")
            run_btn = gr.Button("Generate on ZeroGPU", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Generated Polyp Image", type="pil")
            out_trace = gr.Gallery(label="Diffusion Timestep Trace", columns=3)
            out_meta = gr.JSON(label="Execution Metadata")

    run_btn.click(
        fn=generate_polyp,
        inputs=[mask_in, seed_in, recipe_in, trace_in, ref_in],
        outputs=[out_img, out_trace, out_meta],
        api_name="generate",
        concurrency_limit=1,
    )

    with gr.Accordion("Service Health & Diagnostics (No GPU)", open=False):
        health_btn = gr.Button("Check Health")
        health_out = gr.JSON(value=health_check)
        health_btn.click(fn=health_check, inputs=None, outputs=health_out, api_name="health")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
