"""Polyp-DDPM: Generative Diffusion Models with Refinement for Polyp Segmentation.

Dự án nghiên cứu và tái hiện mô hình khuếch tán điều kiện (Conditional DDPM)
kết hợp hiệu chỉnh màu sắc, texture và phục hồi biên/nền cho bài toán
phân đoạn polyp nội soi đại tràng (Kvasir-SEG, HyperKvasir, ETIS).
"""

__version__ = "1.0.0"

from .config import MasterConfig, EvaluationConfig
from .checkpointing import CheckpointManager

__all__ = [
    "MasterConfig",
    "EvaluationConfig",
    "CheckpointManager",
    "__version__",
]
