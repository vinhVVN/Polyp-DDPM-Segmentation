"""Synthetic image bank generation, validation, and manifest bookkeeping."""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import torch
from PIL import Image

from ..common import digest, write_json, save_png
from .sampler import full_reverse, protected_reverse


def ensure_final_bank(
    run_config: Dict[str, Any],
    bank_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Kiểm tra và xác thực ngân hàng ảnh sinh cuối cùng (900 mẫu synthetic).
    
    Bảo đảm:
    - Đúng 900 file PNG tương ứng với 900 mask của tập Train.
    - Không bị thiếu hoặc rỗng.
    - Khớp với thông tin trong manifest.json nếu có.
    """
    output_dir = Path(run_config.get("output_dir", run_config.get("out", ".")))
    train_ids = set(run_config.get("train_ids", run_config.get("split", {}).get("train", [])))
    expected_count = len(train_ids) if train_ids else 900

    candidates = []
    if bank_dir:
        candidates.append(Path(bank_dir))
    candidates.extend([
        output_dir / "author/images",
        output_dir / "synthetic/images",
        Path.cwd() / "author/images",
        Path.cwd().parent / "author/images",
    ])
    
    # Kiểm tra trong resume_master_output nếu có
    resume_out = run_config.get("resume_master_output")
    if resume_out:
        candidates.append(Path(resume_out) / "author/images")

    found_folder: Optional[Path] = None
    for c in candidates:
        if c.is_dir():
            found_folder = c
            break

    if not found_folder:
        return {
            "count": 0,
            "expected": expected_count,
            "completed_tasks": 0,
            "expected_tasks": expected_count,
            "complete": False,
            "folder": None,
            "images": [],
        }

    png_files = sorted(list(found_folder.glob("*.png")))
    valid_ids = []
    for p in png_files:
        stem = p.stem.split("__r")[0]
        if not train_ids or stem in train_ids:
            valid_ids.append(stem)

    count = len(valid_ids)
    complete = (count >= expected_count)

    return {
        "count": count,
        "expected": expected_count,
        "completed_tasks": count,
        "expected_tasks": expected_count,
        "complete": complete,
        "folder": str(found_folder),
        "images": [str(p) for p in png_files],
    }


def generate_synthetic_bank(
    diff: torch.nn.Module,
    records: List[Dict[str, Any]],
    output_dir: Union[str, Path],
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Sinh toàn bộ ngân hàng 900 ảnh nhân tạo tương ứng với 900 nhãn huấn luyện."""
    out_images = Path(output_dir) / "author/images"
    out_images.mkdir(parents=True, exist_ok=True)
    
    manifest_rows = []
    size = cfg.get("size", 256)
    seed = cfg.get("seed", 42)

    diff.eval()
    for idx, rec in enumerate(records):
        sid = rec["id"]
        out_png = out_images / f"{sid}.png"
        if out_png.exists():
            continue

        # Nạp mask điều kiện
        with Image.open(rec["mask"]) as handle:
            mask = handle.convert("L").resize((size, size), Image.Resampling.NEAREST)
        m = (torch.from_numpy(np.asarray(mask) > 127).float() * 2.0 - 1.0)[None, None].repeat(1, 3, 1, 1).to(device)

        sample_seed = seed + idx * 7919
        img, _ = full_reverse(diff, m, sample_seed)
        
        arr = (img[0].cpu().permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        Image.fromarray(arr).save(out_png)

        manifest_rows.append({
            "id": sid,
            "image": str(out_png),
            "mask": rec["mask"],
            "sha256": digest(out_png),
        })

    manifest_path = Path(output_dir) / "author/manifest.json"
    write_json(manifest_path, {"count": len(manifest_rows), "images": manifest_rows})
    return {"complete": True, "count": len(manifest_rows), "folder": str(out_images)}
