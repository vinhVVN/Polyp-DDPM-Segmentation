"""Build and load the optional Hugging Face bundle used by Streamlit Cloud."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .utils import compute_sha256, get_project_root, load_yaml


BUNDLE_NAME = "polypgen-assets.zip"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def bundle_layout(root: Path):
    config = load_yaml(root / "configs" / "app.yaml")["dataset"]
    directories = {
        config[f"{dataset}_{kind}"]
        for dataset in ("kvasir", "etis", "hyperkvasir")
        for kind in ("images", "masks")
    }
    models = load_yaml(root / "configs" / "models.yaml")["models"]
    hashes = {model["checkpoint_path"]: model["sha256"] for model in models if model["sha256"]}
    return directories, hashes


def load_cloud_assets(repo_id: str, token: str, revision: str = "main") -> Path:
    """Download once and expose only verified files from a completed extraction."""
    from huggingface_hub import hf_hub_download

    project_root = get_project_root()
    archive = Path(hf_hub_download(
        repo_id=repo_id, repo_type="dataset", filename=BUNDLE_NAME, revision=revision, token=token,
    ))
    cache_dir = project_root / "artifacts" / "cloud-assets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_digest = compute_sha256(project_root / "configs" / "models.yaml")
    archive_digest = compute_sha256(archive)
    cache_key = sha256(f"{archive_digest}:{models_digest}".encode()).hexdigest()[:24]
    target = cache_dir / cache_key
    if target.is_dir():
        return target

    directories, expected_hashes = bundle_layout(project_root)
    with TemporaryDirectory(dir=cache_dir) as temporary:
        staging = Path(temporary) / "assets"
        staging.mkdir()
        with ZipFile(archive) as bundle:
            names = bundle.namelist()
            if len(names) != len(set(names)):
                raise ValueError("The asset bundle contains duplicate paths.")
            for name in names:
                path = PurePosixPath(name)
                is_image = path.parent.as_posix() in directories and path.suffix.lower() in IMAGE_EXTENSIONS
                if name != path.as_posix() or chr(92) in name or ":" in name or not (name in expected_hashes or is_image):
                    raise ValueError(f"Unexpected asset path: {name}")
            if not expected_hashes.keys() <= set(names):
                raise ValueError("The asset bundle is missing registered checkpoints.")
            if not directories <= {PurePosixPath(name).parent.as_posix() for name in names}:
                raise ValueError("The asset bundle is missing dataset images or masks.")
            bundle.extractall(staging)
        for name, expected in expected_hashes.items():
            if compute_sha256(staging / name) != expected:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
        staging.replace(target)
    return target
