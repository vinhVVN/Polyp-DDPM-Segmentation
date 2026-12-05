"""Utility helpers: paths, SHA-256 hashing, device detection, and dataset loading."""

import hashlib
import importlib.util
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import yaml


def get_project_root() -> Path:
    """Return the workspace root directory."""
    return Path(__file__).resolve().parent.parent


cloud_asset_root: ContextVar[Optional[Path]] = ContextVar("cloud_asset_root", default=None)


def resolve_asset_path(path: str) -> Path:
    """Prefer existing local assets and fall back to the bundle for this app run."""
    local = get_project_root() / path
    cloud = cloud_asset_root.get()
    if cloud is not None and not local.exists():
        return cloud / path
    return local


def ensure_src_on_path() -> Path:
    """Ensure `src/` is on sys.path so `polyp_ddpm` can be imported without editable install."""
    src_dir = get_project_root() / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file safely."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute hex SHA-256 of an in-memory bytes buffer."""
    return hashlib.sha256(data).hexdigest()


def is_package_installed(pkg_name: str) -> bool:
    """Check whether a Python package can be imported without importing heavy weights."""
    return importlib.util.find_spec(pkg_name) is not None


def detect_compute_device() -> Tuple[str, str]:
    """Return (device_str, human_readable_summary) without allocating GPU memory."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return "cuda", f"CUDA ({name})"
        return "cpu", f"CPU (PyTorch {torch.__version__})"
    except Exception as exc:
        return "cpu", f"CPU (torch unavailable: {exc})"


def load_kvasir_split42(app_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load Kvasir-SEG image/mask maps and deterministic 900/100 split (seed=42)."""
    ensure_src_on_path()
    from polyp_ddpm.data.dataset import dataset_maps
    from polyp_ddpm.data.splits import make_split, verify_split

    root = get_project_root()
    if app_cfg is None:
        app_cfg = load_yaml(root / "configs" / "app.yaml")

    ds_cfg = app_cfg.get("dataset", {})
    img_dir = resolve_asset_path(ds_cfg.get("kvasir_images", "dataset/Kvasir-SEG/Kvasir-SEG/images"))
    mask_dir = resolve_asset_path(ds_cfg.get("kvasir_masks", "dataset/Kvasir-SEG/Kvasir-SEG/masks"))
    seed = int(ds_cfg.get("split_seed", 42))

    if not img_dir.is_dir() or not mask_dir.is_dir():
        return {
            "available": False,
            "reason": f"Dataset directories not found: {img_dir} / {mask_dir}",
            "images": {},
            "masks": {},
            "split": None,
        }

    try:
        images, masks = dataset_maps(img_dir, mask_dir)
        split = make_split(images, masks, seed=seed)
        valid = verify_split(split)
        return {
            "available": valid,
            "reason": "Verified 1,000 matched pairs; 900 train / 100 test (seed=42)" if valid else "Split verification failed",
            "images": images,
            "masks": masks,
            "split": split,
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": str(exc),
            "images": {},
            "masks": {},
            "split": None,
        }


def load_external_dataset(name: str, app_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load ETIS (196) or HyperKvasir (1,000) paired image/mask maps."""
    root = get_project_root()
    if app_cfg is None:
        app_cfg = load_yaml(root / "configs" / "app.yaml")
    ds_cfg = app_cfg.get("dataset", {})

    key = name.lower().replace("-", "").replace("_", "")
    if key == "etis":
        img_rel = ds_cfg.get("etis_images", "dataset/ETIS/images")
        mask_rel = ds_cfg.get("etis_masks", "dataset/ETIS/masks")
        expected = int(ds_cfg.get("etis_expected_count", 196))
        display_name = "ETIS-LaribPolypDB"
    elif key == "hyperkvasir":
        img_rel = ds_cfg.get("hyperkvasir_images", "dataset/hyper-kvasir-segmented-images/images")
        mask_rel = ds_cfg.get("hyperkvasir_masks", "dataset/hyper-kvasir-segmented-images/masks")
        expected = int(ds_cfg.get("hyperkvasir_expected_count", 1000))
        display_name = "HyperKvasir"
    else:
        raise ValueError(f"Unsupported external dataset: {name}")

    img_dir = resolve_asset_path(img_rel)
    mask_dir = resolve_asset_path(mask_rel)
    if not img_dir.is_dir() or not mask_dir.is_dir():
        return {
            "available": False,
            "name": display_name,
            "reason": f"Directories not found: {img_dir} / {mask_dir}",
            "images": {},
            "masks": {},
            "ids": [],
        }

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    imgs = {p.stem: str(p) for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts}
    masks = {p.stem: str(p) for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() in exts}
    matched_ids = sorted(set(imgs) & set(masks))

    valid = len(matched_ids) == expected and len(imgs) == expected and len(masks) == expected
    return {
        "available": len(matched_ids) > 0,
        "exact_count_match": valid,
        "name": display_name,
        "reason": (
            f"Verified {len(matched_ids)} matched pairs (expected {expected})"
            if valid
            else f"Found {len(matched_ids)} matched pairs (expected {expected})"
        ),
        "images": {k: imgs[k] for k in matched_ids},
        "masks": {k: masks[k] for k in matched_ids},
        "ids": matched_ids,
    }


def compute_dhash_overlap(images_a: Dict[str, str], images_b: Dict[str, str]) -> int:
    """Count perceptual 8x8 dHash duplicates between two image dictionaries."""
    import numpy as np
    from PIL import Image

    def _dhash(path: str) -> bytes:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
        return (arr[:, 1:] > arr[:, :-1]).tobytes()

    hashes_a = {_dhash(p) for p in images_a.values()}
    hashes_b = {_dhash(p) for p in images_b.values()}
    return len(hashes_a & hashes_b)
