"""Content fingerprints used when a run is resumed or evaluated."""

import subprocess
from pathlib import Path

from .manifest import digest
from .settings import WORKSPACE_ROOT
from .training import sha256


def revision():
    def head(path):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()

    pins = {}
    for repo in ("bpcnet", "wbtsn", "basicsr", "basicvsrpp"):
        path = WORKSPACE_ROOT / "third_party" / repo
        if not (path / ".git").exists():
            raise FileNotFoundError(f"Uninitialized submodule: {path}")
        pins[repo] = head(path)
    files = [
        WORKSPACE_ROOT / "main.py",
        WORKSPACE_ROOT / "stage3.cfg",
        WORKSPACE_ROOT / "ipt_experiments/config/table_matrix.toml",
    ]
    for name in ("ipt_experiments", "common", "models", "training", "inference", "evaluation", "diagnostics"):
        files.extend((WORKSPACE_ROOT / name).rglob("*.py"))
    for repo in pins:
        files.extend((WORKSPACE_ROOT / "third_party" / repo).rglob("*.py"))
    source = {str(path.relative_to(WORKSPACE_ROOT)): sha256(path) for path in files}
    return dict(head=head(WORKSPACE_ROOT), submodules=pins, code_sha256=digest(source))


def training_manifests(root: Path):
    result = {}
    for split in ("train", "val"):
        files = {}
        for name in ("blur", "sharp", "mask"):
            base = root / f"{split}_{name}"
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix.lower() in {
                    ".png",
                    ".csv",
                    ".bmp",
                    ".jpg",
                    ".jpeg",
                    ".tif",
                    ".tiff",
                }:
                    files[path.relative_to(root).as_posix()] = sha256(path)
        result[split] = files
    return result
