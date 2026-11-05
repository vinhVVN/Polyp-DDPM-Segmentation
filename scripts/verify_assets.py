"""CLI verification script for dataset integrity, split42, and model registry."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polypgen.registry import list_available_models, summarize_registry
from polypgen.utils import detect_compute_device, load_external_dataset, load_kvasir_split42


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PolypGen Research Studio assets.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 verification for faster check.")
    args = parser.parse_args()

    device, device_desc = detect_compute_device()
    print(f"[Compute] {device_desc} (device={device})")

    split_info = load_kvasir_split42()
    print(f"[Kvasir-SEG] available={split_info['available']} | {split_info['reason']}")
    for ext_name in ("ETIS", "HyperKvasir"):
        ext = load_external_dataset(ext_name)
        print(f"[{ext['name']}] available={ext['available']} | {ext['reason']}")

    models = list_available_models(config_path=args.config, verify_hashes=not args.skip_hash)
    counts = summarize_registry(models)
    print(f"[Models] {counts}")
    for m in models:
        print(f"  - {m.id:24s} | {m.stage:12s} | {m.status.value:12s} | {m.status_reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
