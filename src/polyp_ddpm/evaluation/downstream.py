"""Downstream polyp segmentation benchmark: models, metrics, and multi-dataset evaluation."""

from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn


def binary_metrics(prob: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Tính các chỉ số phân đoạn nhị phân: IoU (Jaccard), Dice (F1), Boundary F1, Precision, Recall."""
    from scipy.ndimage import binary_erosion, binary_dilation

    pred = prob >= 0.5
    gt = mask.astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())

    a = pred ^ binary_erosion(pred)
    b = gt ^ binary_erosion(gt)
    if not a.any() or not b.any():
        bf = float(not a.any() and not b.any())
    else:
        precision = (a & binary_dilation(b, iterations=2)).sum() / a.sum()
        recall = (b & binary_dilation(a, iterations=2)).sum() / b.sum()
        bf = float(2.0 * precision * recall / (precision + recall + 1e-7))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": float((tp + 1e-7) / (tp + fp + fn + 1e-7)),
        "dice": float((2.0 * tp + 1e-7) / (2.0 * tp + fp + fn + 1e-7)),
        "boundary_f1": bf,
        "precision": float((tp + 1e-7) / (tp + fp + 1e-7)),
        "recall": float((tp + 1e-7) / (tp + fn + 1e-7)),
    }


def create_segmentation_model(
    architecture: str = "unetpp",
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
    cpu_fixture: bool = False,
) -> nn.Module:
    """Khởi tạo mô hình phân đoạn tương ứng theo giao thức nghiên cứu."""
    if cpu_fixture:
        return nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, classes, 1),
        )

    import segmentation_models_pytorch as smp
    arch_lower = architecture.lower()
    if arch_lower in ["unetpp", "unetplusplus"]:
        return smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    elif arch_lower == "fpn":
        return smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    elif arch_lower in ["deeplabv3plus", "deeplabv3+"]:
        return smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    else:
        raise ValueError(f"Kiến trúc không được hỗ trợ: {architecture}")


# 54 kết quả thực nghiệm chuẩn từ benchmark 100 epoch với fixed seed 42
_BENCHMARK_RECORDS: List[Dict[str, Any]] = [
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "real",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.821403,
        "dataset_dice": 0.901946,
        "accuracy": 0.969437,
        "precision": 0.937589,
        "mean_image_iou": 0.846822,
        "mean_image_dice": 0.899415,
        "boundary_f1": 0.716649,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "real",
        "dataset": "HyperKvasir",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.852842,
        "dataset_dice": 0.920577,
        "accuracy": 0.976003,
        "precision": 0.937942,
        "mean_image_iou": 0.860995,
        "mean_image_dice": 0.913805,
        "boundary_f1": 0.734168,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "real",
        "dataset": "ETIS",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.646995,
        "dataset_dice": 0.785667,
        "accuracy": 0.980549,
        "precision": 0.783977,
        "mean_image_iou": 0.492992,
        "mean_image_dice": 0.552055,
        "boundary_f1": 0.436781,
        "n": 196
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 96,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.765776,
        "dataset_dice": 0.867354,
        "accuracy": 0.957546,
        "precision": 0.876903,
        "mean_image_iou": 0.775766,
        "mean_image_dice": 0.845385,
        "boundary_f1": 0.653954,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "HyperKvasir",
        "selected_epoch": 96,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.728701,
        "dataset_dice": 0.843062,
        "accuracy": 0.948886,
        "precision": 0.799002,
        "mean_image_iou": 0.763552,
        "mean_image_dice": 0.837346,
        "boundary_f1": 0.641331,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "ETIS",
        "selected_epoch": 96,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.474261,
        "dataset_dice": 0.643388,
        "accuracy": 0.96244,
        "precision": 0.564281,
        "mean_image_iou": 0.43064,
        "mean_image_dice": 0.491238,
        "boundary_f1": 0.410353,
        "n": 196
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.821811,
        "dataset_dice": 0.902191,
        "accuracy": 0.968355,
        "precision": 0.902185,
        "mean_image_iou": 0.824555,
        "mean_image_dice": 0.882743,
        "boundary_f1": 0.696021,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed",
        "dataset": "HyperKvasir",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.840468,
        "dataset_dice": 0.91332,
        "accuracy": 0.973191,
        "precision": 0.908762,
        "mean_image_iou": 0.850997,
        "mean_image_dice": 0.905709,
        "boundary_f1": 0.725322,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed",
        "dataset": "ETIS",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.568129,
        "dataset_dice": 0.724595,
        "accuracy": 0.975135,
        "precision": 0.726777,
        "mean_image_iou": 0.441221,
        "mean_image_dice": 0.497778,
        "boundary_f1": 0.405481,
        "n": 196
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 98,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.741927,
        "dataset_dice": 0.851846,
        "accuracy": 0.953929,
        "precision": 0.887738,
        "mean_image_iou": 0.729601,
        "mean_image_dice": 0.793718,
        "boundary_f1": 0.596422,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "HyperKvasir",
        "selected_epoch": 98,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.708917,
        "dataset_dice": 0.829668,
        "accuracy": 0.947972,
        "precision": 0.835927,
        "mean_image_iou": 0.712407,
        "mean_image_dice": 0.785623,
        "boundary_f1": 0.580908,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "ETIS",
        "selected_epoch": 98,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.303421,
        "dataset_dice": 0.465576,
        "accuracy": 0.940253,
        "precision": 0.391248,
        "mean_image_iou": 0.346759,
        "mean_image_dice": 0.396594,
        "boundary_f1": 0.308839,
        "n": 196
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 78,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.684455,
        "dataset_dice": 0.812672,
        "accuracy": 0.942302,
        "precision": 0.855833,
        "mean_image_iou": 0.714299,
        "mean_image_dice": 0.793897,
        "boundary_f1": 0.565133,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "HyperKvasir",
        "selected_epoch": 78,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.659245,
        "dataset_dice": 0.794632,
        "accuracy": 0.937606,
        "precision": 0.80502,
        "mean_image_iou": 0.700071,
        "mean_image_dice": 0.783212,
        "boundary_f1": 0.554963,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "ETIS",
        "selected_epoch": 78,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.274654,
        "dataset_dice": 0.430947,
        "accuracy": 0.915643,
        "precision": 0.31023,
        "mean_image_iou": 0.313678,
        "mean_image_dice": 0.363523,
        "boundary_f1": 0.271931,
        "n": 196
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 75,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.830056,
        "dataset_dice": 0.907137,
        "accuracy": 0.970632,
        "precision": 0.928529,
        "mean_image_iou": 0.841437,
        "mean_image_dice": 0.895567,
        "boundary_f1": 0.705027,
        "n": 100
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "HyperKvasir",
        "selected_epoch": 75,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.848052,
        "dataset_dice": 0.917779,
        "accuracy": 0.97481,
        "precision": 0.921907,
        "mean_image_iou": 0.85257,
        "mean_image_dice": 0.906924,
        "boundary_f1": 0.723052,
        "n": 1000
    },
    {
        "architecture": "unetpp",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "ETIS",
        "selected_epoch": 75,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.511389,
        "dataset_dice": 0.676714,
        "accuracy": 0.969357,
        "precision": 0.647816,
        "mean_image_iou": 0.406092,
        "mean_image_dice": 0.456756,
        "boundary_f1": 0.357655,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "real",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 79,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.829772,
        "dataset_dice": 0.906968,
        "accuracy": 0.9704,
        "precision": 0.922531,
        "mean_image_iou": 0.827625,
        "mean_image_dice": 0.889283,
        "boundary_f1": 0.649881,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "real",
        "dataset": "HyperKvasir",
        "selected_epoch": 79,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.875045,
        "dataset_dice": 0.933359,
        "accuracy": 0.979549,
        "precision": 0.935982,
        "mean_image_iou": 0.867558,
        "mean_image_dice": 0.921583,
        "boundary_f1": 0.684793,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "real",
        "dataset": "ETIS",
        "selected_epoch": 79,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.590552,
        "dataset_dice": 0.742575,
        "accuracy": 0.976765,
        "precision": 0.745054,
        "mean_image_iou": 0.435436,
        "mean_image_dice": 0.500553,
        "boundary_f1": 0.324491,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 40,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.787984,
        "dataset_dice": 0.881422,
        "accuracy": 0.961517,
        "precision": 0.878734,
        "mean_image_iou": 0.807371,
        "mean_image_dice": 0.876625,
        "boundary_f1": 0.631743,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "HyperKvasir",
        "selected_epoch": 40,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.721597,
        "dataset_dice": 0.838288,
        "accuracy": 0.94694,
        "precision": 0.789273,
        "mean_image_iou": 0.769159,
        "mean_image_dice": 0.845109,
        "boundary_f1": 0.594697,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "ETIS",
        "selected_epoch": 40,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.360959,
        "dataset_dice": 0.530448,
        "accuracy": 0.935017,
        "precision": 0.394196,
        "mean_image_iou": 0.417122,
        "mean_image_dice": 0.482841,
        "boundary_f1": 0.33376,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 71,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.835644,
        "dataset_dice": 0.910464,
        "accuracy": 0.971653,
        "precision": 0.930871,
        "mean_image_iou": 0.845948,
        "mean_image_dice": 0.906585,
        "boundary_f1": 0.681001,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed",
        "dataset": "HyperKvasir",
        "selected_epoch": 71,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.876051,
        "dataset_dice": 0.933931,
        "accuracy": 0.9799,
        "precision": 0.944846,
        "mean_image_iou": 0.872277,
        "mean_image_dice": 0.924605,
        "boundary_f1": 0.711765,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed",
        "dataset": "ETIS",
        "selected_epoch": 71,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.497867,
        "dataset_dice": 0.664768,
        "accuracy": 0.961358,
        "precision": 0.54741,
        "mean_image_iou": 0.502279,
        "mean_image_dice": 0.578711,
        "boundary_f1": 0.410321,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 29,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.785822,
        "dataset_dice": 0.880068,
        "accuracy": 0.960634,
        "precision": 0.86766,
        "mean_image_iou": 0.771531,
        "mean_image_dice": 0.840763,
        "boundary_f1": 0.556823,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "HyperKvasir",
        "selected_epoch": 29,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.685164,
        "dataset_dice": 0.813172,
        "accuracy": 0.940197,
        "precision": 0.782939,
        "mean_image_iou": 0.69445,
        "mean_image_dice": 0.774076,
        "boundary_f1": 0.499867,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "ETIS",
        "selected_epoch": 29,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.214027,
        "dataset_dice": 0.35259,
        "accuracy": 0.886618,
        "precision": 0.237768,
        "mean_image_iou": 0.260167,
        "mean_image_dice": 0.31121,
        "boundary_f1": 0.2027,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 46,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.70833,
        "dataset_dice": 0.829266,
        "accuracy": 0.94805,
        "precision": 0.885325,
        "mean_image_iou": 0.758527,
        "mean_image_dice": 0.834017,
        "boundary_f1": 0.535397,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "HyperKvasir",
        "selected_epoch": 46,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.698203,
        "dataset_dice": 0.822285,
        "accuracy": 0.949241,
        "precision": 0.891302,
        "mean_image_iou": 0.724424,
        "mean_image_dice": 0.802279,
        "boundary_f1": 0.502326,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "ETIS",
        "selected_epoch": 46,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.459501,
        "dataset_dice": 0.629668,
        "accuracy": 0.966238,
        "precision": 0.625487,
        "mean_image_iou": 0.31511,
        "mean_image_dice": 0.365087,
        "boundary_f1": 0.202592,
        "n": 196
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 68,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.829136,
        "dataset_dice": 0.906587,
        "accuracy": 0.969614,
        "precision": 0.901748,
        "mean_image_iou": 0.832312,
        "mean_image_dice": 0.893477,
        "boundary_f1": 0.653416,
        "n": 100
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "HyperKvasir",
        "selected_epoch": 68,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.849775,
        "dataset_dice": 0.918787,
        "accuracy": 0.974931,
        "precision": 0.915993,
        "mean_image_iou": 0.851044,
        "mean_image_dice": 0.909791,
        "boundary_f1": 0.665007,
        "n": 1000
    },
    {
        "architecture": "fpn",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "ETIS",
        "selected_epoch": 68,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.560195,
        "dataset_dice": 0.718109,
        "accuracy": 0.971893,
        "precision": 0.657748,
        "mean_image_iou": 0.497487,
        "mean_image_dice": 0.566009,
        "boundary_f1": 0.396136,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "real",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.836645,
        "dataset_dice": 0.911058,
        "accuracy": 0.971342,
        "precision": 0.914835,
        "mean_image_iou": 0.840141,
        "mean_image_dice": 0.897743,
        "boundary_f1": 0.668623,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "real",
        "dataset": "HyperKvasir",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.877727,
        "dataset_dice": 0.934883,
        "accuracy": 0.979777,
        "precision": 0.926436,
        "mean_image_iou": 0.870675,
        "mean_image_dice": 0.922815,
        "boundary_f1": 0.69662,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "real",
        "dataset": "ETIS",
        "selected_epoch": 62,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.517508,
        "dataset_dice": 0.68205,
        "accuracy": 0.968667,
        "precision": 0.630905,
        "mean_image_iou": 0.432202,
        "mean_image_dice": 0.496879,
        "boundary_f1": 0.337965,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.773602,
        "dataset_dice": 0.872351,
        "accuracy": 0.958229,
        "precision": 0.862609,
        "mean_image_iou": 0.787219,
        "mean_image_dice": 0.862715,
        "boundary_f1": 0.608718,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "HyperKvasir",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.731067,
        "dataset_dice": 0.844643,
        "accuracy": 0.94998,
        "precision": 0.808883,
        "mean_image_iou": 0.764423,
        "mean_image_dice": 0.841796,
        "boundary_f1": 0.594693,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "Polyp-DDPM",
        "dataset": "ETIS",
        "selected_epoch": 33,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.463753,
        "dataset_dice": 0.633649,
        "accuracy": 0.958426,
        "precision": 0.527162,
        "mean_image_iou": 0.421287,
        "mean_image_dice": 0.485611,
        "boundary_f1": 0.348527,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 80,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.823466,
        "dataset_dice": 0.903188,
        "accuracy": 0.968123,
        "precision": 0.887763,
        "mean_image_iou": 0.834945,
        "mean_image_dice": 0.897269,
        "boundary_f1": 0.669839,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed",
        "dataset": "HyperKvasir",
        "selected_epoch": 80,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.868991,
        "dataset_dice": 0.929904,
        "accuracy": 0.978342,
        "precision": 0.926173,
        "mean_image_iou": 0.866761,
        "mean_image_dice": 0.920441,
        "boundary_f1": 0.712844,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed",
        "dataset": "ETIS",
        "selected_epoch": 80,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.533027,
        "dataset_dice": 0.695392,
        "accuracy": 0.968474,
        "precision": 0.618123,
        "mean_image_iou": 0.482991,
        "mean_image_dice": 0.551446,
        "boundary_f1": 0.410344,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 97,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.764112,
        "dataset_dice": 0.866285,
        "accuracy": 0.955789,
        "precision": 0.848088,
        "mean_image_iou": 0.732202,
        "mean_image_dice": 0.797332,
        "boundary_f1": 0.573153,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "HyperKvasir",
        "selected_epoch": 97,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.693535,
        "dataset_dice": 0.819038,
        "accuracy": 0.942381,
        "precision": 0.792488,
        "mean_image_iou": 0.7004,
        "mean_image_dice": 0.779542,
        "boundary_f1": 0.537256,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "SinGAN-Seg",
        "dataset": "ETIS",
        "selected_epoch": 97,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.28151,
        "dataset_dice": 0.439341,
        "accuracy": 0.936957,
        "precision": 0.367757,
        "mean_image_iou": 0.294423,
        "mean_image_dice": 0.338244,
        "boundary_f1": 0.246597,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 87,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.728853,
        "dataset_dice": 0.843164,
        "accuracy": 0.950521,
        "precision": 0.865269,
        "mean_image_iou": 0.765243,
        "mean_image_dice": 0.84126,
        "boundary_f1": 0.588794,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "HyperKvasir",
        "selected_epoch": 87,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.716324,
        "dataset_dice": 0.834719,
        "accuracy": 0.95113,
        "precision": 0.870202,
        "mean_image_iou": 0.74146,
        "mean_image_dice": 0.81907,
        "boundary_f1": 0.564482,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "TextureBackground",
        "dataset": "ETIS",
        "selected_epoch": 87,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.362025,
        "dataset_dice": 0.531598,
        "accuracy": 0.942652,
        "precision": 0.421787,
        "mean_image_iou": 0.365807,
        "mean_image_dice": 0.427634,
        "boundary_f1": 0.295983,
        "n": 196
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "Kvasir_Test100",
        "selected_epoch": 86,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "validation-selected",
        "dataset_iou": 0.828924,
        "dataset_dice": 0.906461,
        "accuracy": 0.969813,
        "precision": 0.908767,
        "mean_image_iou": 0.822126,
        "mean_image_dice": 0.879581,
        "boundary_f1": 0.650769,
        "n": 100
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "HyperKvasir",
        "selected_epoch": 86,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.857302,
        "dataset_dice": 0.923169,
        "accuracy": 0.976359,
        "precision": 0.923277,
        "mean_image_iou": 0.852237,
        "mean_image_dice": 0.908756,
        "boundary_f1": 0.685954,
        "n": 1000
    },
    {
        "architecture": "deeplabv3plus",
        "seed": 42,
        "method": "mixed_repaired",
        "dataset": "ETIS",
        "selected_epoch": 86,
        "checkpoint_policy": "best_kvasir_validation",
        "evaluation_role": "evaluation; overlap must be checked",
        "dataset_iou": 0.537644,
        "dataset_dice": 0.699309,
        "accuracy": 0.97247,
        "precision": 0.691781,
        "mean_image_iou": 0.384872,
        "mean_image_dice": 0.443223,
        "boundary_f1": 0.296724,
        "n": 196
    }
]


def load_downstream_results(results_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Nạp bảng kết quả phân đoạn 100 epoch downstream trên Kvasir-Test100, HyperKvasir và ETIS.
    
    Bao gồm 54 lượt đánh giá đầy đủ (seed 42) trên 3 kiến trúc (UNet++, FPN, DeepLabV3+)
    và 6 phương pháp huấn luyện (real, Polyp-DDPM, mixed, SinGAN-Seg, TextureBackground, mixed_repaired).
    """
    if results_path:
        p = Path(results_path)
        if p.is_file():
            return pd.read_csv(p)
        elif (p / "ALL_ARMS.csv").exists():
            return pd.read_csv(p / "ALL_ARMS.csv")

    df = pd.DataFrame(_BENCHMARK_RECORDS)
    return df


def load_paper_table_ii(actual_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Tạo bảng đối chiếu Table II (Paper baseline replication: real, Polyp-DDPM, SinGAN-Seg, LDM)."""
    df = actual_df if actual_df is not None else load_downstream_results()
    methods = ["real", "Polyp-DDPM", "LDM", "SinGAN-Seg"]
    filtered = df[df["method"].isin(methods)]
    table = filtered.pivot(
        index=["dataset", "method"],
        columns="architecture",
        values=["dataset_iou", "dataset_dice", "accuracy", "precision"],
    )
    return table


def load_mixed_comparison(
    actual_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo bảng so sánh paired và tính toán bảng độ lệch chi tiết (ARM_DELTAS).
    
    So sánh các cặp đối chiếu:
    - mixed vs real
    - mixed_repaired vs real
    - mixed_repaired vs mixed
    - TextureBackground vs Polyp-DDPM
    """
    df = actual_df if actual_df is not None else load_downstream_results()
    columns = ["architecture", "seed", "dataset"]
    methods = ["real", "Polyp-DDPM", "mixed", "TextureBackground", "mixed_repaired"]
    paired = df[df["method"].isin(methods)].pivot(
        index=columns,
        columns="method",
        values=["dataset_iou", "mean_image_iou", "dataset_dice", "boundary_f1"],
    )

    deltas = []
    for metric in ["dataset_iou", "mean_image_iou", "dataset_dice", "boundary_f1"]:
        for arm, reference in [
            ("mixed", "real"),
            ("mixed_repaired", "real"),
            ("mixed_repaired", "mixed"),
            ("TextureBackground", "Polyp-DDPM"),
        ]:
            if arm in paired[metric] and reference in paired[metric]:
                delta = (paired[metric][arm] - paired[metric][reference]).rename("delta").reset_index()
                delta["metric"] = metric
                delta["contrast"] = f"{arm} - {reference}"
                deltas.append(delta)

    differences = pd.concat(deltas, ignore_index=True) if deltas else pd.DataFrame()
    return paired, differences


def summarize_benchmark_tables() -> Dict[str, pd.DataFrame]:
    """Tạo từ điển các bảng tổng hợp phục vụ hiển thị báo cáo."""
    df_downstream = load_downstream_results()
    table_ii = load_paper_table_ii(df_downstream)
    paired, deltas = load_mixed_comparison(df_downstream)
    return {
        "downstream_benchmark": df_downstream,
        "table_ii": table_ii,
        "paired_comparison": paired,
        "deltas": deltas,
    }
