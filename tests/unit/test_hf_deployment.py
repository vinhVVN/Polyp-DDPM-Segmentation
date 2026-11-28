"""Validation tests for Phase 1-6 HF ZeroGPU contract, Space package, and lifecycle CLI."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.providers import (
    CONTRACT_VERSION,
    GenerationRequest,
    HFZeroGPUProvider,
    LocalInferenceProvider,
    validate_generation_request,
)


def test_request_validation_rejects_bad_inputs():
    valid_mask = np.zeros((256, 256), dtype=np.uint8)
    valid_mask[50:100, 50:100] = 255

    # Empty mask rejected
    with pytest.raises(ValueError, match="empty"):
        validate_generation_request(GenerationRequest(mask=np.zeros((256, 256), dtype=np.uint8), seeds=[42]))

    # Arbitrary path-like model_id rejected
    with pytest.raises(ValueError, match="Invalid model_id"):
        validate_generation_request(GenerationRequest(mask=valid_mask, seeds=[42], model_id="../../etc/passwd"))

    # Unsupported recipe rejected
    with pytest.raises(ValueError, match="Unsupported recipe_id"):
        validate_generation_request(GenerationRequest(mask=valid_mask, seeds=[42], recipe_id="arbitrary_exec"))

    # protected_reverse without reference rejected
    with pytest.raises(ValueError, match="requires a reference"):
        validate_generation_request(GenerationRequest(mask=valid_mask, seeds=[42], recipe_id="protected_reverse_120"))


def test_hf_space_readme_yaml_and_manifest_valid():
    space_dir = ROOT / "deploy" / "hf_zerogpu"
    readme_text = (space_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---")
    parts = readme_text.split("---", 2)
    meta = yaml.safe_load(parts[1])
    for key in ["title", "emoji", "colorFrom", "colorTo", "sdk", "sdk_version", "python_version", "app_file"]:
        assert key in meta, f"Missing {key} in Space README.md YAML"
    assert meta["sdk"] == "gradio"
    assert meta["app_file"] == "app.py"
    allowed_colors = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
    assert meta["colorFrom"] in allowed_colors
    assert meta["colorTo"] in allowed_colors
    reqs = (space_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "torch==2.8.0" in reqs

    manifest = yaml.safe_load((space_dir / "checkpoint_manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["contract_version"] == CONTRACT_VERSION
    assert manifest["model"]["id"] == "polyp_ddpm_diffusion"
    assert len(manifest["model"]["sha256"]) == 64


def test_hf_space_package_self_contained_load(monkeypatch):
    space_dir = ROOT / "deploy" / "hf_zerogpu"
    ckpt_path = ROOT / "checkpoints" / "diffusion" / "polyp_ddpm_diffusion.pt"
    monkeypatch.setenv("LOCAL_CHECKPOINT_PATH", str(ckpt_path))

    # Import isolated from parent src/
    import subprocess
    proc = subprocess.run(
        [sys.executable, "-c", "from polyp_ddpm.generation.sampler import full_reverse, protected_reverse; print('OK')"],
        cwd=str(space_dir),
        env={**os.environ, "PYTHONPATH": str(space_dir)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout

    sys.path.insert(0, str(space_dir))
    try:
        import model_loader
        diff, meta = model_loader.load_cpu_diffusion_model(space_dir / "checkpoint_manifest.yaml")
        assert diff.num_timesteps == 250
        assert meta["model_id"] == "polyp_ddpm_diffusion"
        assert meta["checkpoint_sha256"] == "493aa9ebf3318d9803c23ef28fa81f2ff0d5e3fd78216e87d5de8480619254a6"
    finally:
        sys.path.remove(str(space_dir))


def test_hf_provider_serialization_roundtrip_mocked(tmp_path):
    # Create a real temporary PNG to simulate gradio_client downloaded output
    out_png = tmp_path / "synth.png"
    Image.fromarray(np.full((256, 256, 3), 120, dtype=np.uint8)).save(out_png)
    trace_png = tmp_path / "trace0.png"
    Image.fromarray(np.full((256, 256, 3), 80, dtype=np.uint8)).save(trace_png)

    mock_job = MagicMock()
    mock_job.done.return_value = True
    mock_job.result.return_value = (
        str(out_png),
        [(str(trace_png), "Sau bước t=0")],
        {
            "model_id": "polyp_ddpm_diffusion",
            "checkpoint_sha256": "493aa9eb",
            "device_used": "cuda",
            "sampling_ms": 3200.0,
            "serialization_ms": 12.5,
            "total_ms": 3250.0,
        },
    )

    mock_client = MagicMock()
    mock_client.submit.return_value = mock_job

    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[60:180, 60:180] = 255
    req = GenerationRequest(mask=mask, seeds=[42], capture_trace=True)

    with patch("gradio_client.Client", return_value=mock_client):
        prov = HFZeroGPUProvider(space_id="demo/polypgen-zerogpu")
        resp = prov.run(req)

    assert resp.ok is True
    assert len(resp.results) == 1
    assert resp.results[0].image.shape == (256, 256, 3)
    assert len(resp.results[0].trace_frames) == 1
    assert resp.stage_timings_ms["remote_sampling_ms"] == 3200.0


def test_local_cuda_unavailable_does_not_crash():
    prov = LocalInferenceProvider("cuda")
    st = prov.check_availability()
    assert isinstance(st.available, bool)
