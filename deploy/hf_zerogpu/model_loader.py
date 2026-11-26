"""Checkpoint download, SHA-256 verification, and CPU-first model loading for ZeroGPU Space."""

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import yaml

from polyp_ddpm.models.diffusion import GaussianDiffusion
from polyp_ddpm.models.unet import create_model

ROOT = Path(__file__).resolve().parent


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    p = manifest_path or (ROOT / "checkpoint_manifest.yaml")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_checkpoint_path(manifest: Dict[str, Any]) -> Path:
    """Resolve checkpoint from LOCAL_CHECKPOINT_PATH (local test) or Hugging Face Hub."""
    local_override = os.getenv("LOCAL_CHECKPOINT_PATH", "").strip()
    if local_override:
        p = Path(local_override)
        if not p.is_file():
            raise FileNotFoundError(f"LOCAL_CHECKPOINT_PATH does not exist: {p}")
        return p

    repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip()
    if not repo_id:
        raise RuntimeError(
            "HF_MODEL_REPO_ID environment variable/secret is not set. "
            "Configure HF_MODEL_REPO_ID in Hugging Face Space Settings -> Variables and secrets."
        )

    from huggingface_hub import hf_hub_download

    model_cfg = manifest["model"]
    filename = model_cfg["filename"]
    revision = os.getenv("HF_MODEL_REVISION", model_cfg.get("revision", "main")).strip() or "main"
    token = os.getenv("HF_TOKEN", "").strip() or None

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
    )
    return Path(downloaded)


def load_cpu_diffusion_model(manifest_path: Optional[Path] = None) -> Tuple[Any, Dict[str, Any]]:
    """Load and verify Polyp-DDPM on CPU (ZeroGPU rule: never initialize CUDA at global scope)."""
    t0 = time.perf_counter()
    manifest = load_manifest(manifest_path)
    model_cfg = manifest["model"]
    ckpt_path = resolve_checkpoint_path(manifest)

    actual_sha = compute_sha256(ckpt_path)
    expected_sha = model_cfg.get("sha256")
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch! Expected {expected_sha}, got {actual_sha}."
        )

    unet = create_model(
        image_size=int(model_cfg.get("image_size", 256)),
        num_channels=64,
        num_res_blocks=2,
        attention_resolutions="16",
        in_channels=6,
        out_channels=3,
    )
    diff = GaussianDiffusion(
        unet,
        image_size=int(model_cfg.get("image_size", 256)),
        channels=3,
        timesteps=int(model_cfg.get("timesteps", 250)),
        loss_type="l1",
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_key = model_cfg.get("checkpoint_key", "ema")
    state_dict = ckpt[ckpt_key] if isinstance(ckpt, dict) and ckpt_key in ckpt else ckpt
    diff.load_state_dict(state_dict, strict=True)
    diff.eval()

    load_ms = (time.perf_counter() - t0) * 1000.0
    meta = {
        "contract_version": manifest.get("contract_version", "1.0.0"),
        "model_id": model_cfg["id"],
        "checkpoint_sha256": actual_sha,
        "image_size": int(model_cfg.get("image_size", 256)),
        "timesteps": int(model_cfg.get("timesteps", 250)),
        "startup_load_ms": round(load_ms, 2),
    }
    return diff, meta
