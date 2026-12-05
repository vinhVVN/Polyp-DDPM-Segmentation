"""Package configured image/mask pairs and registered checkpoints for Streamlit Cloud."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from polypgen.cloud_assets import BUNDLE_NAME, IMAGE_EXTENSIONS, bundle_layout
from polypgen.utils import compute_sha256, load_external_dataset, load_kvasir_split42


def main() -> None:
    datasets = (load_kvasir_split42(), load_external_dataset("ETIS"), load_external_dataset("HyperKvasir"))
    for dataset in datasets:
        if not dataset["available"] or not dataset.get("exact_count_match", True):
            raise SystemExit(dataset["reason"])

    directories, hashes = bundle_layout(ROOT)
    for name, expected in hashes.items():
        if not (ROOT / name).is_file() or compute_sha256(ROOT / name) != expected:
            raise SystemExit(f"Missing checkpoint or SHA-256 mismatch: {name}")

    output = ROOT / "artifacts" / BUNDLE_NAME
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / BUNDLE_NAME
        with ZipFile(staging, "w") as bundle:
            for directory in sorted(directories):
                for path in sorted((ROOT / directory).iterdir()):
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                        bundle.write(path, path.relative_to(ROOT).as_posix())
            for name in hashes:
                bundle.write(ROOT / name, name)
        staging.replace(output)
    print(f"{output} ({output.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
