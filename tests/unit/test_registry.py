"""Unit tests for PolypGen model registry and status evaluation."""

import sys
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.registry import get_model_info, list_available_models, summarize_registry
from polypgen.schemas import ModelStatus
from polypgen.utils import is_package_installed


def test_registry_loads_and_verifies_diffusion():
    models = list_available_models(verify_hashes=False)
    assert len(models) == 6
    ddpm = get_model_info("polyp_ddpm_diffusion", verify_hashes=False)
    assert ddpm is not None
    assert ddpm.status == ModelStatus.AVAILABLE
    assert ddpm.supports_free_mask is True
    assert ddpm.requires_reference is False


def test_registry_marks_missing_architectures(tmp_path):
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    for model in models["models"]:
        model["checkpoint_path"] = str(tmp_path / Path(model["checkpoint_path"]).name)
    config = tmp_path / "models.yaml"
    config.write_text(yaml.safe_dump(models), encoding="utf-8")

    fpn = get_model_info("fpn_real_s42", config_path=config, verify_hashes=False)
    dlv3 = get_model_info("deeplabv3plus_real_s42", config_path=config, verify_hashes=False)
    assert fpn is not None and fpn.status == ModelStatus.MISSING
    assert dlv3 is not None and dlv3.status == ModelStatus.MISSING


def test_registry_checks_smp_dependency():
    unetpp = get_model_info("unetpp_real_s42", verify_hashes=False)
    assert unetpp is not None
    if is_package_installed("segmentation_models_pytorch"):
        assert unetpp.status == ModelStatus.AVAILABLE
    else:
        assert unetpp.status == ModelStatus.INCOMPATIBLE
        assert "segmentation_models_pytorch" in unetpp.missing_dependencies


def test_summarize_registry_counts_match_total():
    models = list_available_models(verify_hashes=False)
    counts = summarize_registry(models)
    assert sum(counts.values()) == len(models)
