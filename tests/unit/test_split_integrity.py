"""Unit tests for Kvasir-SEG split42 integrity and Streamlit AppTest boot."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.utils import load_external_dataset, load_kvasir_split42


def test_kvasir_split42_integrity():
    info = load_kvasir_split42()
    assert info["available"] is True, info["reason"]
    split = info["split"]
    assert len(split["train"]) == 900
    assert len(split["test"]) == 100
    assert len(set(split["train"]) & set(split["test"])) == 0


def test_external_datasets_etis_and_hyperkvasir():
    etis = load_external_dataset("ETIS")
    assert etis["available"] is True
    assert len(etis["ids"]) == 196

    hk = load_external_dataset("HyperKvasir")
    assert hk["available"] is True
    assert len(hk["ids"]) == 1000


def test_streamlit_app_boots_on_cpu():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
