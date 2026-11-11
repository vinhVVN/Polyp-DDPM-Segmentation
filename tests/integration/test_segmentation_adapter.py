"""Integration test for live UNet++ segmentation adapter on Kvasir-SEG Test100."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.core.evaluation import evaluate_segmentation, preprocess_gt_mask
from polypgen.core.segmentation import segment
from polypgen.registry import get_model_info
from polypgen.schemas import ModelStatus, SegmentRecipe
from polypgen.utils import load_kvasir_split42


def test_live_unetpp_real_on_kvasir_test_sample():
    info = get_model_info("unetpp_real_s42", verify_hashes=False)
    if info is None or info.status != ModelStatus.AVAILABLE:
        pytest.skip(f"unetpp_real_s42 unavailable: {info.status_reason if info else 'missing'}")

    split_info = load_kvasir_split42()
    assert split_info["available"] is True
    sample_id = split_info["split"]["test"][0]

    with Image.open(split_info["images"][sample_id]) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(split_info["masks"][sample_id]) as ma:
        gt = preprocess_gt_mask(np.asarray(ma), image_size=256)

    res = segment(rgb, SegmentRecipe(model_id="unetpp_real_s42", threshold=0.5, image_size=256), model_info=info)
    assert res.prob_map.shape == (256, 256)
    assert 0.0 <= float(res.prob_map.min()) <= float(res.prob_map.max()) <= 1.0
    metrics = evaluate_segmentation(res.prob_map, gt, threshold=0.5)
    assert 0.0 <= metrics["iou"] <= 1.0
    assert res.latency_ms > 0.0
