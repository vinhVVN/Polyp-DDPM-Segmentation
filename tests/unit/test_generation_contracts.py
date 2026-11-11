"""Unit tests for DDPM generation contracts, reference guards, checkpoint load, and ZIP export."""

import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.core.generation import (
    export_generation_zip,
    generate,
    load_diffusion_model,
    prepare_condition_mask,
)
from polypgen.registry import get_model_info
from polypgen.schemas import GenerationRecipe, GenerationResult, ModelStatus, ProvenanceMode


def test_prepare_condition_mask_contracts():
    # Non-square mask with intermediate values
    raw = np.zeros((100, 180), dtype=np.uint8)
    raw[20:80, 40:140] = 200
    binary_u8, cond = prepare_condition_mask(raw, image_size=256)
    assert binary_u8.shape == (256, 256)
    assert set(np.unique(binary_u8).tolist()).issubset({0, 255})
    assert tuple(cond.shape) == (1, 3, 256, 256)
    assert set(cond.unique().tolist()).issubset({-1.0, 1.0})


def test_blank_and_all_one_masks():
    blank = np.zeros((64, 64), dtype=np.uint8)
    b_u8, b_cond = prepare_condition_mask(blank, image_size=256)
    assert b_u8.max() == 0
    assert float(b_cond.max()) == -1.0

    full = np.ones((64, 64), dtype=np.uint8) * 255
    f_u8, f_cond = prepare_condition_mask(full, image_size=256)
    assert f_u8.min() == 255
    assert float(f_cond.min()) == 1.0


def test_protected_reverse_requires_reference_guard():
    mask = np.zeros((256, 256), dtype=np.uint8)
    recipe = GenerationRecipe(model_id="polyp_ddpm_diffusion", mode="protected_reverse", reference_image=None)
    with pytest.raises(ValueError, match="requires a valid reference RGB image"):
        generate(mask, recipe)


def test_diffusion_checkpoint_strict_load():
    info = get_model_info("polyp_ddpm_diffusion", verify_hashes=False)
    assert info is not None and info.status == ModelStatus.AVAILABLE
    diff = load_diffusion_model(info, device="cpu")
    assert diff.num_timesteps == 250


def test_export_generation_zip_in_memory():
    res = GenerationResult(
        image=np.zeros((256, 256, 3), dtype=np.uint8),
        mask=np.zeros((256, 256), dtype=np.uint8),
        seed=42,
        model_id="polyp_ddpm_diffusion",
        checkpoint_sha256="abc123",
        input_sha256="def456",
        latency_ms=123.4,
        device="cpu",
        provenance=ProvenanceMode.TEST_ONLY,
    )
    zbytes, _ = export_generation_zip([res], persist_to_disk=False)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
        assert {"condition_mask.png", "synth_seed_42.png", "manifest.json"}.issubset(names)
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["checkpoint_sha256"] == "abc123"
        assert manifest["samples"][0]["seed"] == 42
