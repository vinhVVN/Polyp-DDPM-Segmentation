"""HTML and formatted DataFrame table visualizers for presentation notebooks."""

from typing import Dict, Any, List, Optional
import pandas as pd
from IPython.display import display, HTML


def format_dataframe_html(df: pd.DataFrame, max_height: int = 440) -> HTML:
    """Định dạng DataFrame thành HTML có khung cuộn thanh lịch, chống tràn màn hình."""
    html_table = df.to_html(index=False, classes="dataframe", border=1)
    styled_html = f'<div style="max-height:{max_height}px;overflow:auto">{html_table}</div>'
    return HTML(styled_html)


def display_stage_status(status_df: pd.DataFrame) -> None:
    """Hiển thị trạng thái các giai đoạn nghiên cứu."""
    display(format_dataframe_html(status_df))


def display_milestone_inventory(milestones_df: pd.DataFrame) -> None:
    """Hiển thị bảng kiểm tra các mốc checkpoint của refiner."""
    display(format_dataframe_html(milestones_df))
