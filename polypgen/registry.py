"""Model registry: discovers checkpoints, checks dependencies & SHA-256 without loading weights."""

from pathlib import Path
from typing import Dict, List, Optional

from .schemas import ModelInfo, ModelStatus
from .utils import (
    compute_sha256,
    detect_compute_device,
    get_project_root,
    is_package_installed,
    load_yaml,
    resolve_asset_path,
)


def list_available_models(
    config_path: Optional[Path] = None,
    verify_hashes: bool = True,
) -> List[ModelInfo]:
    """Load `configs/models.yaml` and evaluate runtime availability of each model."""
    root = get_project_root()
    cfg_file = config_path or (root / "configs" / "models.yaml")
    raw = load_yaml(cfg_file)
    device, _ = detect_compute_device()

    models: List[ModelInfo] = []
    for entry in raw.get("models", []):
        ckpt_rel = entry["checkpoint_path"]
        ckpt_path = resolve_asset_path(ckpt_rel)
        deps = list(entry.get("dependencies", []))
        missing_deps = [d for d in deps if not is_package_installed(d)]

        expected_sha = entry.get("sha256")
        actual_sha: Optional[str] = None

        if not ckpt_path.is_file():
            status = ModelStatus.MISSING
            reason = f"Checkpoint file not found: {ckpt_rel}"
        elif missing_deps:
            status = ModelStatus.INCOMPATIBLE
            reason = f"Missing required package(s): {', '.join(missing_deps)}"
        else:
            if verify_hashes:
                actual_sha = compute_sha256(ckpt_path)
                if expected_sha and actual_sha != expected_sha:
                    status = ModelStatus.UNVERIFIED
                    reason = "SHA-256 mismatch against models.yaml"
                elif not expected_sha:
                    status = ModelStatus.UNVERIFIED
                    reason = "No expected SHA-256 recorded in models.yaml"
                else:
                    status = ModelStatus.AVAILABLE
                    reason = "Checkpoint SHA-256 and dependencies verified"
            else:
                status = ModelStatus.AVAILABLE if expected_sha else ModelStatus.UNVERIFIED
                reason = "File and dependencies present (hash check skipped)"

        models.append(
            ModelInfo(
                id=entry["id"],
                name=entry["name"],
                stage=entry["stage"],
                architecture=entry["architecture"],
                checkpoint_path=str(ckpt_path),
                checkpoint_key=entry.get("checkpoint_key", "model"),
                encoder_name=entry.get("encoder_name"),
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
                source=entry.get("source", ""),
                image_size=int(entry.get("image_size", 256)),
                preprocess=entry.get("preprocess", ""),
                threshold=float(entry.get("threshold", 0.5)),
                supports_free_mask=bool(entry.get("supports_free_mask", False)),
                requires_reference=bool(entry.get("requires_reference", False)),
                dependencies=deps,
                missing_dependencies=missing_deps,
                status=status,
                status_reason=reason,
                device=device,
                notes=entry.get("notes", ""),
            )
        )

    return models


def get_model_info(model_id: str, config_path: Optional[Path] = None, verify_hashes: bool = True) -> Optional[ModelInfo]:
    """Return a single ModelInfo by id, or None if not registered."""
    for m in list_available_models(config_path=config_path, verify_hashes=verify_hashes):
        if m.id == model_id:
            return m
    return None


def summarize_registry(models: List[ModelInfo]) -> Dict[str, int]:
    """Count models by ModelStatus."""
    counts = {s.value: 0 for s in ModelStatus}
    for m in models:
        counts[m.status.value] += 1
    return counts
