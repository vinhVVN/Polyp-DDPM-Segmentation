"""Mask-conditioned Polyp-DDPM generation adapter wrapping polyp_ddpm.models & sampler."""

import io
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch

from ..artifacts import create_run_dir, save_run_manifest
from ..registry import get_model_info
from ..schemas import (
    GenerationRecipe,
    GenerationResult,
    ModelInfo,
    ModelStatus,
    ProvenanceMode,
)
from ..utils import compute_bytes_sha256, detect_compute_device, ensure_src_on_path


def prepare_condition_mask(mask: np.ndarray, image_size: int = 256) -> Tuple[np.ndarray, torch.Tensor]:
    """Resize mask via nearest-neighbor, binarize (> 127), and build {-1, +1} 3-ch DDPM condition tensor."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[2] == 1 else np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"))
    if arr.size > 0 and arr.max() <= 1 and arr.dtype != np.uint8:
        arr = (arr > 0.5).astype(np.uint8) * 255

    pil_mask = Image.fromarray(arr.astype(np.uint8)).convert("L").resize(
        (image_size, image_size), Image.Resampling.NEAREST
    )
    binary_u8 = ((np.asarray(pil_mask) > 127).astype(np.uint8)) * 255
    y = torch.from_numpy((binary_u8 > 127).astype(np.float32))[None, None]  # (1, 1, H, W)
    cond = y.repeat(1, 3, 1, 1) * 2.0 - 1.0  # (1, 3, H, W) in {-1.0, +1.0}
    return binary_u8, cond


def load_diffusion_model(model_info: ModelInfo, device: Optional[str] = None) -> Any:
    """Instantiate 28.45M UNet + 250-step GaussianDiffusion and strict-load EMA checkpoint."""
    if model_info.status != ModelStatus.AVAILABLE:
        raise RuntimeError(
            f"Model '{model_info.id}' is not available ({model_info.status.value}): {model_info.status_reason}"
        )

    ensure_src_on_path()
    from polyp_ddpm.models.diffusion import GaussianDiffusion
    from polyp_ddpm.models.unet import create_model

    target_device = device or detect_compute_device()[0]
    unet = create_model(
        image_size=model_info.image_size,
        num_channels=64,
        num_res_blocks=2,
        attention_resolutions="16",
        in_channels=6,
        out_channels=3,
    )
    diff = GaussianDiffusion(
        unet,
        image_size=model_info.image_size,
        channels=3,
        timesteps=250,
        loss_type="l1",
    )

    ckpt = torch.load(model_info.checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt[model_info.checkpoint_key] if isinstance(ckpt, dict) and model_info.checkpoint_key in ckpt else ckpt
    diff.load_state_dict(state_dict, strict=True)
    diff.to(target_device)
    diff.eval()
    return diff


def generate(
    mask: np.ndarray,
    recipe: GenerationRecipe,
    model_info: Optional[ModelInfo] = None,
    loaded_model: Optional[Any] = None,
) -> GenerationResult:
    """Run live mask-conditioned DDPM generation."""
    if recipe.mode == "protected_reverse" and recipe.reference_image is None:
        raise ValueError(
            "protected_reverse requires a valid reference RGB image; cannot run on mask-only input."
        )

    info = model_info or get_model_info(recipe.model_id, verify_hashes=False)
    if info is None:
        raise ValueError(f"Unknown generation model: {recipe.model_id}")
    if info.status != ModelStatus.AVAILABLE:
        raise RuntimeError(f"Model '{info.id}' unavailable ({info.status.value}): {info.status_reason}")

    ensure_src_on_path()
    from polyp_ddpm.generation.sampler import full_reverse, protected_reverse

    device, _ = detect_compute_device()
    diff = loaded_model if loaded_model is not None else load_diffusion_model(info, device=device)

    binary_u8, cond = prepare_condition_mask(mask, image_size=recipe.image_size)
    cond = cond.to(device)

    buf = io.BytesIO()
    Image.fromarray(binary_u8).save(buf, format="PNG")
    input_sha = compute_bytes_sha256(buf.getvalue())

    trace_frames: List[Tuple[np.ndarray, str]] = []
    trace_data: Optional[dict] = None
    ref_sha: Optional[str] = None
    ref_snapshot: Optional[np.ndarray] = None
    t0 = time.perf_counter()
    with torch.inference_mode():
        if recipe.mode == "full_reverse":
            if recipe.capture_trace:
                out_tensor, raw_frames, trace_data = full_reverse(
                    diff, cond, seed=int(recipe.seed), trace=True, return_trace_data=True
                )
            else:
                out_tensor, raw_frames = full_reverse(
                    diff, cond, seed=int(recipe.seed), trace=False
                )
            for frame_t, label in raw_frames:
                vis = ((frame_t.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).byte().permute(1, 2, 0).numpy()
                trace_frames.append((vis, label))
        elif recipe.mode == "protected_reverse":
            ref_pil = Image.fromarray(recipe.reference_image).convert("RGB").resize(
                (recipe.image_size, recipe.image_size), Image.Resampling.BILINEAR
            )
            ref_arr = np.asarray(ref_pil, dtype=np.float32) / 255.0
            ref_snapshot = (ref_arr * 255.0).astype(np.uint8)
            rbuf = io.BytesIO()
            ref_pil.save(rbuf, format="PNG")
            ref_sha = compute_bytes_sha256(rbuf.getvalue())

            ref_t = torch.from_numpy(ref_arr.transpose(2, 0, 1)).unsqueeze(0).to(device)
            if recipe.capture_trace:
                out_tensor, trace_data = protected_reverse(
                    diff,
                    reference=ref_t,
                    condition=cond,
                    steps=min(int(recipe.steps), 120),
                    seed=int(recipe.seed),
                    cfg={},
                    return_trace_data=True,
                )
            else:
                out_tensor = protected_reverse(
                    diff,
                    reference=ref_t,
                    condition=cond,
                    steps=min(int(recipe.steps), 120),
                    seed=int(recipe.seed),
                    cfg={},
                )
        else:
            raise ValueError(f"Unsupported generation mode: {recipe.mode}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    rgb_out = (out_tensor[0].clamp(0.0, 1.0) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    ckpt_sha = info.actual_sha256 or info.expected_sha256 or "unverified"
    recipe_id = "protected_reverse_120" if recipe.mode == "protected_reverse" else "full_reverse_250"

    return GenerationResult(
        image=rgb_out,
        mask=binary_u8,
        seed=int(recipe.seed),
        model_id=info.id,
        checkpoint_sha256=ckpt_sha,
        input_sha256=input_sha,
        latency_ms=latency_ms,
        device=device,
        provenance=ProvenanceMode.LIVE,
        trace_frames=trace_frames,
        recipe_id=recipe_id,
        reference_sha256=ref_sha,
        reference_image=ref_snapshot,
        trace_data=trace_data,
    )


def export_generation_zip(
    results: List[GenerationResult],
    persist_to_disk: bool = True,
    notes: str = "",
    summary_text: str = "",
    include_trace_summary: bool = False,
) -> Tuple[bytes, Optional[Path]]:
    """Package generated images, conditioning mask, and provenance manifest into a ZIP archive."""
    if not results:
        raise ValueError("No generation results to export.")

    run_id, run_dir = create_run_dir(prefix="gen") if persist_to_disk else ("mem_run", Path("."))
    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": results[0].model_id,
        "recipe_id": results[0].recipe_id,
        "checkpoint_sha256": results[0].checkpoint_sha256,
        "input_mask_sha256": results[0].input_sha256,
        "reference_sha256": results[0].reference_sha256,
        "device": results[0].device,
        "provenance": results[0].provenance.value,
        "notes": notes,
        "samples": [
            {
                "filename": f"synth_seed_{r.seed}.png",
                "seed": r.seed,
                "latency_ms": round(r.latency_ms, 2),
            }
            for r in results
        ],
    }

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        mask_buf = io.BytesIO()
        Image.fromarray(results[0].mask).save(mask_buf, format="PNG")
        zf.writestr("condition_mask.png", mask_buf.getvalue())

        for r in results:
            img_buf = io.BytesIO()
            Image.fromarray(r.image).save(img_buf, format="PNG")
            zf.writestr(f"synth_seed_{r.seed}.png", img_buf.getvalue())
            if persist_to_disk:
                Image.fromarray(r.image).save(run_dir / f"synth_seed_{r.seed}.png")

        if summary_text:
            zf.writestr("run_summary.md", summary_text.encode("utf-8"))

        if include_trace_summary and results[0].trace_data is not None:
            td = results[0].trace_data
            trace_meta = {
                "schema_version": td.get("schema_version"),
                "recipe_id": td.get("recipe_id"),
                "captured_timesteps": td.get("captured_timesteps", []),
                "records_stats": [
                    {
                        "update_idx": rec["update_idx"],
                        "timestep": rec["timestep"],
                        "alpha_bar": rec.get("alpha_bar"),
                        "stats": rec.get("stats", {}),
                    }
                    for rec in td.get("records", [])
                ],
            }
            zf.writestr("trace_summary.json", json.dumps(trace_meta, indent=2).encode("utf-8"))

        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        zf.writestr("manifest.json", manifest_bytes)
        if persist_to_disk:
            Image.fromarray(results[0].mask).save(run_dir / "condition_mask.png")
            save_run_manifest(run_dir, manifest)

    return zip_buf.getvalue(), (run_dir if persist_to_disk else None)
