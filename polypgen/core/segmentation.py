"""Segmentation inference adapter wrapping polyp_ddpm.evaluation.downstream."""

import io
import time
from typing import Optional
import numpy as np
from PIL import Image
import torch

from ..registry import get_model_info
from ..schemas import ModelInfo, ModelStatus, ProvenanceMode, SegmentRecipe, SegmentationResult
from ..utils import compute_bytes_sha256, detect_compute_device, ensure_src_on_path


def preprocess_rgb_for_segmenter(
    image: np.ndarray,
    image_size: int = 256,
    preprocess_profile: str = "imagenet_rgb_[0,1]",
) -> torch.Tensor:
    """Preprocess RGB image according to checkpoint profile.

    - `imagenet_rgb_[0,1]`: PIL bilinear resize to (image_size, image_size), [0, 1], 1x ImageNet norm.
    - `reference_double_imagenet_pad256`: matches reference_code (PadIfNeeded border=0 -> cv2 bilinear resize -> [0, 1] -> 2x ImageNet norm).
    """
    ensure_src_on_path()
    from polyp_ddpm.data.preprocessing import normalize_segmenter

    if preprocess_profile == "reference_double_imagenet_pad256":
        import cv2

        arr_u8 = np.asarray(Image.fromarray(image).convert("RGB"), dtype=np.uint8)
        h, w = arr_u8.shape[:2]
        if h < image_size or w < image_size:
            pad_h = max(0, image_size - h)
            pad_w = max(0, image_size - w)
            top = pad_h // 2
            bottom = pad_h - top
            left = pad_w // 2
            right = pad_w - left
            arr_u8 = cv2.copyMakeBorder(arr_u8, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        resized = cv2.resize(arr_u8, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        return normalize_segmenter(normalize_segmenter(tensor))

    pil_img = Image.fromarray(image).convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)  # (1, 3, H, W)
    return normalize_segmenter(tensor)


def load_segmentation_model(model_info: ModelInfo, device: Optional[str] = None) -> torch.nn.Module:
    """Instantiate architecture from recipe and strict-load checkpoint weights (never random weights)."""
    if model_info.status != ModelStatus.AVAILABLE:
        raise RuntimeError(
            f"Model '{model_info.id}' is not available ({model_info.status.value}): {model_info.status_reason}"
        )

    ensure_src_on_path()
    from polyp_ddpm.evaluation.downstream import create_segmentation_model

    target_device = device or detect_compute_device()[0]
    model = create_segmentation_model(
        architecture=model_info.architecture,
        encoder_name=model_info.encoder_name or "resnet34",
        encoder_weights=None,  # Weights come strictly from our trained checkpoint
        in_channels=3,
        classes=1,
        cpu_fixture=False,
    )

    ckpt = torch.load(model_info.checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt[model_info.checkpoint_key] if isinstance(ckpt, dict) and model_info.checkpoint_key in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()
    return model


def segment(
    image: np.ndarray,
    recipe: SegmentRecipe,
    model_info: Optional[ModelInfo] = None,
    loaded_model: Optional[torch.nn.Module] = None,
) -> SegmentationResult:
    """Run live segmentation inference on an RGB image."""
    info = model_info or get_model_info(recipe.model_id, verify_hashes=False)
    if info is None:
        raise ValueError(f"Unknown segmentation model: {recipe.model_id}")
    if info.status != ModelStatus.AVAILABLE:
        raise RuntimeError(f"Model '{info.id}' unavailable ({info.status.value}): {info.status_reason}")

    device, _ = detect_compute_device()
    model = loaded_model if loaded_model is not None else load_segmentation_model(info, device=device)

    buf = io.BytesIO()
    Image.fromarray(image).convert("RGB").save(buf, format="PNG")
    input_sha = compute_bytes_sha256(buf.getvalue())

    profile = info.preprocess or recipe.preprocess_version
    x = preprocess_rgb_for_segmenter(image, image_size=recipe.image_size, preprocess_profile=profile).to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits_t = model(x)
        logits_np = logits_t[0, 0].detach().cpu().numpy().astype(np.float32)
        probs = torch.sigmoid(logits_t)[0, 0].detach().cpu().numpy().astype(np.float32)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_mask = (probs >= float(recipe.threshold)).astype(np.uint8)
    ckpt_sha = info.actual_sha256 or info.expected_sha256 or "unverified"

    return SegmentationResult(
        prob_map=probs,
        pred_mask=pred_mask,
        model_id=info.id,
        threshold=float(recipe.threshold),
        checkpoint_sha256=ckpt_sha,
        input_sha256=input_sha,
        latency_ms=latency_ms,
        device=device,
        provenance=ProvenanceMode.LIVE,
        logits=logits_np,
        image_size=int(recipe.image_size),
        preprocess_version=profile,
    )
