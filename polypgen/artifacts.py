"""Artifact provenance bookkeeping and experiment table loaders."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import uuid
import pandas as pd

from .utils import ensure_src_on_path, get_project_root


def create_run_dir(prefix: str = "run") -> tuple[str, Path]:
    """Create a unique gitignored artifact directory under `artifacts/runs/`."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}_{ts}_{uuid.uuid4().hex[:8]}"
    run_dir = get_project_root() / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def save_run_manifest(run_dir: Path, payload: Dict[str, Any]) -> Path:
    """Write `manifest.json` with full provenance metadata."""
    manifest_path = run_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return manifest_path


def load_experiment_table(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the 54-row downstream benchmark table with explicit provenance."""
    ensure_src_on_path()
    from polyp_ddpm.evaluation.downstream import load_downstream_results

    df = load_downstream_results(csv_path)
    if "provenance" not in df.columns:
        df = df.copy()
        df["provenance"] = "PRECOMPUTED (Team Eval, seed=42)"
    return df


def load_generative_quality_table() -> pd.DataFrame:
    """Load precomputed dataset-level FID/KID/IS records."""
    ensure_src_on_path()
    from polyp_ddpm.evaluation.quality import _QUALITY_RECORDS

    df = pd.DataFrame(_QUALITY_RECORDS)
    df["provenance"] = "PRECOMPUTED (Dataset-level N=1000)"
    return df
