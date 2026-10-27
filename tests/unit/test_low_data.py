"""Unit tests for low-data downstream benchmark (R100/R300 evaluation)."""

import sys
from pathlib import Path
import pytest

src_dir = Path(__file__).resolve().parent.parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from polyp_ddpm.evaluation.low_data import (
    load_low_data_results,
    get_representative_seed_table,
    compute_deltas_table,
    compute_3seed_summary_table,
    get_budget_comparison_table,
)


def test_load_low_data_results():
    res = load_low_data_results()
    assert "actual" in res
    assert "training" in res
    assert "validation" in res
    assert res["representative_seed"] == 42

    actual = res["actual"]
    assert len(actual) == 54
    assert set(actual["r"].unique()) == {100, 300}
    assert set(actual["seed"].unique()) == {42, 43, 44}
    assert set(actual["arm"].unique()) == {"real_epoch", "mixed", "real_matched"}
    assert set(actual["dataset"].unique()) == {"Kvasir_Test100", "HyperKvasir", "ETIS"}


def test_r300_tables():
    res = load_low_data_results()
    actual = res["actual"]

    rep_table = get_representative_seed_table(actual, budget=300, seed=42)
    assert len(rep_table) == 9  # 3 datasets x 3 arms
    assert "dataset_iou" in rep_table.columns
    assert "boundary_f1" in rep_table.columns

    deltas_table = compute_deltas_table(actual, budget=300, seed=42)
    assert len(deltas_table) == 6  # 3 datasets x 2 contrasts
    assert "dataset_iou_pp" in deltas_table.columns
    assert "dataset_iou_rel_%" in deltas_table.columns

    arms_summary, deltas_summary = compute_3seed_summary_table(actual, budget=300)
    assert len(arms_summary) == 9
    assert len(deltas_summary) == 30  # 3 datasets x 2 contrasts x 5 metrics
    assert "seeds_improved" in deltas_summary.columns


def test_r100_tables():
    res = load_low_data_results()
    actual = res["actual"]

    rep_table = get_representative_seed_table(actual, budget=100, seed=42)
    assert len(rep_table) == 9

    deltas_table = compute_deltas_table(actual, budget=100, seed=42)
    assert len(deltas_table) == 6

    arms_summary, deltas_summary = compute_3seed_summary_table(actual, budget=100)
    assert len(arms_summary) == 9
    assert len(deltas_summary) == 30


def test_budget_comparison():
    res = load_low_data_results()
    actual = res["actual"]

    cmp_table = get_budget_comparison_table(actual)
    assert len(cmp_table) == 6  # R100 and R300 x 3 datasets
    assert "Ngân sách (R)" in cmp_table.columns
