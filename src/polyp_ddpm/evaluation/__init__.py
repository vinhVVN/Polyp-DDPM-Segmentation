"""Evaluation modules: image synthesis quality (FID/KID/IS/MMD) and downstream segmentation benchmarks."""

from .quality import kernel_mmd, compute_feature_mmd, load_quality_table
from .downstream import (
    binary_metrics,
    create_segmentation_model,
    load_downstream_results,
    summarize_benchmark_tables,
)

__all__ = [
    "kernel_mmd",
    "compute_feature_mmd",
    "load_quality_table",
    "binary_metrics",
    "create_segmentation_model",
    "load_downstream_results",
    "summarize_benchmark_tables",
]
