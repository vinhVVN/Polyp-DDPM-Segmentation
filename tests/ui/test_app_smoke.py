"""Streamlit AppTest smoke tests for all 6 pages on CPU."""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAGES = [
    "pages/overview.py",
    "pages/segmentation_lab.py",
    "pages/generative_studio.py",
    "pages/research_evidence.py",
    "pages/dataset_factory.py",
    "pages/model_explorer.py",
]


@pytest.mark.parametrize("page_path", PAGES)
def test_page_renders_without_exception(page_path: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / page_path), default_timeout=25)
    at.run()
    assert not at.exception, f"{page_path} raised exception: {at.exception}"
