"""Unit tests for segmentation metrics, edge cases, and error maps."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.core.evaluation import build_error_map, evaluate_segmentation, preprocess_gt_mask


def test_handcrafted_tp_fp_fn_tn():
    gt = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    prob = np.array(
        [
            [0.9, 0.9, 0.8, 0.1],
            [0.2, 0.9, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    m = evaluate_segmentation(prob, gt, threshold=0.5)
    assert m["tp"] == 3
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 11
    assert abs(m["iou"] - 3 / 5) < 1e-5
    assert abs(m["dice"] - 6 / 8) < 1e-5


def test_empty_and_all_one_masks():
    empty = np.zeros((16, 16), dtype=np.uint8)
    prob_zero = np.zeros((16, 16), dtype=np.float32)
    m_empty = evaluate_segmentation(prob_zero, empty, threshold=0.5)
    assert m_empty["boundary_f1"] == 1.0
    assert m_empty["tp"] == 0 and m_empty["fp"] == 0 and m_empty["fn"] == 0

    ones = np.ones((16, 16), dtype=np.uint8)
    prob_one = np.ones((16, 16), dtype=np.float32)
    m_one = evaluate_segmentation(prob_one, ones, threshold=0.5)
    assert abs(m_one["iou"] - 1.0) < 1e-6


def test_non_square_mask_binarization_and_error_map():
    raw_mask = np.zeros((120, 200, 3), dtype=np.uint8)
    raw_mask[30:90, 50:150, :] = 255
    gt = preprocess_gt_mask(raw_mask, image_size=256)
    assert gt.shape == (256, 256)
    assert set(np.unique(gt).tolist()).issubset({0, 1})

    err = build_error_map(gt, gt)
    assert err.shape == (256, 256, 3)
