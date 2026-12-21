from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
PATHS_CONFIG = PACKAGE_ROOT / "config" / "paths.toml"
EXPERIMENTS_CONFIG = PACKAGE_ROOT / "config" / "experiments.toml"
TABLE_MATRIX_CONFIG = PACKAGE_ROOT / "config" / "table_matrix.toml"

_PATH_ENV = {
    "project_root": "MTRC_IPT_PROJECT_ROOT",
    "formal_root": "MTRC_IPT_FORMAL_ROOT",
    "archive_root": "MTRC_IPT_ARCHIVE_ROOT",
    "results_root": "MTRC_IPT_RESULTS_ROOT",
    "dataset_root": "MTRC_IPT_DATASET_ROOT",
    "stage1_checkpoint": "MTRC_IPT_STAGE1_CHECKPOINT",
    "trcm_init_checkpoint": "MTRC_IPT_TRCM_INIT_CHECKPOINT",
    "stage2_checkpoint": "MTRC_IPT_STAGE2_CHECKPOINT",
}


@dataclass(frozen=True)
class Paths:
    profile: str
    project_root: Path
    formal_root: Path
    archive_root: Path | None
    results_root: Path
    dataset_root: Path
    stage1_checkpoint: Path
    trcm_init_checkpoint: Path
    stage2_checkpoint: Path

    def resolve(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def load_paths(profile: str | None = None) -> Paths:
    config = load_toml(PATHS_CONFIG)
    selected = os.environ.get("MTRC_IPT_PROFILE", profile or config["active_profile"])
    profiles = config["profiles"]
    if selected not in profiles:
        raise ValueError(f"Unknown MTRC_IPT_PROFILE {selected!r}; choose from {sorted(profiles)}")

    values = dict(profiles[selected])
    for key, env_name in _PATH_ENV.items():
        if os.environ.get(env_name):
            values[key] = os.environ[env_name]

    required = set(_PATH_ENV)
    missing = required - values.keys()
    if missing:
        raise ValueError(f"Missing path settings for profile {selected!r}: {sorted(missing)}")

    resolved = {
        key: Path(value).expanduser() if value else None
        for key, value in values.items()
    }
    return Paths(profile=selected, **resolved)


def load_experiment_config() -> dict[str, Any]:
    return load_toml(EXPERIMENTS_CONFIG)
