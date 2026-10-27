"""Smoke tests for kernel MMD and binary segmentation metrics."""

import sys
from pathlib import Path
import numpy as np

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from polyp_ddpm.evaluation.quality import kernel_mmd, load_quality_table, load_quality_pivot, load_ablation_table
from polyp_ddpm.evaluation.downstream import binary_metrics, load_downstream_results, load_paper_table_ii, load_mixed_comparison


def test_kernel_mmd():
    np.random.seed(42)
    a = np.random.randn(50, 16)
    b = np.random.randn(50, 16)
    mmd_diff = kernel_mmd(a, b)
    mmd_same = kernel_mmd(a, a)
    assert mmd_diff >= 0.0
    assert abs(mmd_same) < 1e-6, f"MMD cùng phân phối phải xấp xỉ 0, nhận được: {mmd_same}"
    print("test_kernel_mmd PASSED!")


def test_binary_metrics():
    # Tạo nhãn giả lập
    gt = np.zeros((100, 100), dtype=np.uint8)
    gt[30:70, 30:70] = 1

    # Dự đoán trùng khớp hoàn toàn
    prob_perfect = gt.astype(float)
    metrics_perfect = binary_metrics(prob_perfect, gt)
    assert abs(metrics_perfect["iou"] - 1.0) < 1e-4
    assert abs(metrics_perfect["dice"] - 1.0) < 1e-4

    # Dự đoán ngẫu nhiên một phần
    prob_noisy = gt.copy().astype(float)
    prob_noisy[60:80, 60:80] = 0.8
    metrics_noisy = binary_metrics(prob_noisy, gt)
    assert 0.0 < metrics_noisy["iou"] < 1.0
    print("test_binary_metrics PASSED!")


def test_downstream_and_quality_tables():
    df = load_downstream_results()
    assert len(df) == 54
    assert set(df["architecture"].unique()) == {"unetpp", "fpn", "deeplabv3plus"}
    assert set(df["dataset"].unique()) == {"Kvasir_Test100", "HyperKvasir", "ETIS"}

    t2 = load_paper_table_ii(df)
    assert not t2.empty

    paired, deltas = load_mixed_comparison(df)
    assert not paired.empty
    assert len(deltas) == 144

    q = load_quality_table()
    assert len(q) == 8
    qp = load_quality_pivot(q)
    assert not qp.empty

    ab = load_ablation_table()
    assert len(ab) == 7
    print("test_downstream_and_quality_tables PASSED!")


if __name__ == "__main__":
    test_kernel_mmd()
    test_binary_metrics()
    test_downstream_and_quality_tables()
