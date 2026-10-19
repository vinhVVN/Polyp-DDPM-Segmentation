"""Visualization tools: inline plotting, galleries, overlay comparisons, and formatted tables."""

from .plotting import (
    show_inline,
    plot_loss_curve,
    show_image_mask_pairs,
    plot_diffusion_trace,
    show_gallery,
    show_cropped_comparison,
)
from .tables import (
    format_dataframe_html,
    display_stage_status,
    display_milestone_inventory,
)

__all__ = [
    "show_inline",
    "plot_loss_curve",
    "show_image_mask_pairs",
    "plot_diffusion_trace",
    "show_gallery",
    "show_cropped_comparison",
    "format_dataframe_html",
    "display_stage_status",
    "display_milestone_inventory",
]
