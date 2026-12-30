"""Path and protocol constants for the public MTRC-Net AUX-Q v2.0.0 release.

All defaults are relative to the repository root and can be overridden with
environment variables.  No author-side absolute paths are stored here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import tomllib

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
PATHS_CONFIG = PACKAGE_ROOT / "config" / "paths.toml"

FULL = "exp07_trcm_full"
STAGE3_SHA256 = "1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28"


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

    general_root: Path | None = None
    block_v1_root: Path | None = None
    severity_root: Path | None = None
    checkpoint_root: Path | None = None
    real_ir_root: Path | None = None
    real_evaluator: Path | None = None
    motion_manifest: Path | None = None
    motion_reference_root: Path | None = None
    training_dataset: str = "block_v1"
    run_id: str = "default"

    def bind(self, dataset: str, run_id: str):
        if dataset not in ("general", "block_v1") or not run_id:
            raise ValueError(f"Invalid dataset/run_id: {dataset}/{run_id}")
        root = self.general_root if dataset == "general" else self.block_v1_root
        if root is None:
            raise ValueError(f"Missing {dataset}_root")
        return replace(self, dataset_root=root, training_dataset=dataset, run_id=run_id)

    def resolve(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path


def load_toml(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (WORKSPACE_ROOT / path).resolve()


def load_paths(profile: str | None = None) -> Paths:
    config = load_toml(PATHS_CONFIG)
    selected = profile or os.environ.get("MTRC_IPT_PROFILE", config["active_profile"])
    profiles = config["profiles"]
    if selected not in profiles:
        raise ValueError(f"Unknown MTRC_IPT_PROFILE {selected!r}; choose from {sorted(profiles)}")
    values = dict(profiles[selected])
    for key in list(values):
        values[key] = os.getenv("MTRC_IPT_" + key.upper(), values[key])
    if os.getenv("MTRC_IPT_DATASET_ROOT") and not os.getenv("MTRC_IPT_BLOCK_V1_ROOT"):
        values["block_v1_root"] = os.environ["MTRC_IPT_DATASET_ROOT"]
    if os.getenv("MTRC_IPT_BLOCK_V1_ROOT") or os.getenv("MTRC_IPT_DATASET_ROOT"):
        values["severity_root"] = os.getenv(
            "MTRC_IPT_SEVERITY_ROOT", str(Path(values["block_v1_root"]) / "test_severity")
        )
    if os.getenv("MTRC_IPT_CHECKPOINT_ROOT"):
        for key in ("stage1_checkpoint", "trcm_init_checkpoint", "stage2_checkpoint"):
            values[key] = os.getenv(
                "MTRC_IPT_" + key.upper(),
                str(Path(values["checkpoint_root"]) / Path(values[key]).name),
            )
    values["dataset_root"] = values["block_v1_root"]
    return Paths(
        profile=selected,
        **{key: _resolve_path(value) if value else None for key, value in values.items()},
    )
