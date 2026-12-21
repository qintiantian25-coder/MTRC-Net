from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import tomllib

PACKAGE_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PACKAGE_ROOT.parent
PATHS_CONFIG = PACKAGE_ROOT / "config" / "paths.toml"
EXPERIMENTS_CONFIG = PACKAGE_ROOT / "config" / "experiments.toml"
TABLE_MATRIX_CONFIG = PACKAGE_ROOT / "config" / "table_matrix.toml"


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
        if dataset not in ("general", "block_v1") or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
            raise ValueError(f"Invalid dataset/run_id: {dataset}/{run_id}")
        root = self.general_root if dataset == "general" else self.block_v1_root
        if root is None:
            raise ValueError(f"Missing {dataset}_root")
        return replace(self, dataset_root=root, training_dataset=dataset, run_id=run_id)

    def run(self, experiment: dict) -> Path:
        return (
            self.results_root
            / "runs"
            / experiment["model"]
            / self.training_dataset
            / experiment.get("variant", "default")
            / self.run_id
        )

    def resolve(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.project_root / path


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def load_paths(profile: str | None = None) -> Paths:
    config = load_toml(PATHS_CONFIG)
    selected = profile or os.environ.get("MTRC_IPT_PROFILE", config["active_profile"])
    profiles = config["profiles"]
    if selected not in profiles:
        raise ValueError(f"Unknown MTRC_IPT_PROFILE {selected!r}; choose from {sorted(profiles)}")

    values = dict(profiles[selected])
    for key in values:
        values[key] = os.getenv("MTRC_IPT_" + key.upper(), values[key])
    if os.getenv("MTRC_IPT_DATASET_ROOT") and not os.getenv("MTRC_IPT_BLOCK_V1_ROOT"):
        values["block_v1_root"] = os.environ["MTRC_IPT_DATASET_ROOT"]
    values["dataset_root"] = values["block_v1_root"]
    if os.getenv("MTRC_IPT_BLOCK_V1_ROOT") or os.getenv("MTRC_IPT_DATASET_ROOT"):
        values["severity_root"] = os.getenv(
            "MTRC_IPT_SEVERITY_ROOT", str(Path(values["block_v1_root"]) / "test_severity")
        )
    if os.getenv("MTRC_IPT_CHECKPOINT_ROOT"):
        for key in ("stage1_checkpoint", "trcm_init_checkpoint", "stage2_checkpoint"):
            values[key] = os.getenv(
                "MTRC_IPT_" + key.upper(), str(Path(values["checkpoint_root"]) / Path(values[key]).name)
            )
    return Paths(
        profile=selected,
        **{key: Path(value).expanduser().absolute() if value else None for key, value in values.items()},
    )


def load_experiment_config() -> dict[str, Any]:
    config = load_toml(Path(os.getenv("MTRC_IPT_CONFIG", EXPERIMENTS_CONFIG)))
    if config["frame_count"] != 5:
        raise ValueError("IPT requires five frames")
    if config["runtime"]["real_training_dataset"] not in ("general", "block_v1"):
        raise ValueError("Unknown real_training_dataset")
    for entry in config["experiments"].values():
        if entry["model"] == "trcm" and entry["variant"] not in (
            "point_sampling",
            "without_explicit_differences",
        ):
            raise ValueError("Unknown TRCM ablation")
        if entry["model"] == "trcm" and not config.get("verification_only"):
            if (entry["epochs"], entry["batch_size"], entry["patch_size"], entry["learning_rate"]) != (
                10,
                4,
                224,
                5e-5,
            ):
                raise ValueError("Stage-3 budget differs from stage3.cfg")
        if entry["model"] in ("edvr", "basicvsrpp"):
            capacity = os.getenv("MTRC_IPT_CAPACITY", entry["variant"])
            if capacity not in ("light", "standard"):
                raise ValueError(capacity)
            entry["variant"] = capacity
            if capacity == "standard":
                entry.update(config["standard"][entry["model"]])
        if entry["model"] == "basicvsrpp":
            if entry["patch_size"] < 256:
                raise ValueError("BasicVSR++ requires patch_size >= 256")
            entry["spynet_pretrained"] = os.getenv("MTRC_IPT_SPYNET", entry.get("spynet_pretrained", ""))
        for key, value in entry.items():
            if key.startswith(("epochs", "batch_size", "learning_rate", "patch_size")) and value <= 0:
                raise ValueError(f"Invalid {key}: {value}")
    return config


def interpreter(model):
    return os.getenv(f"MTRC_IPT_{model.upper()}_PYTHON", sys.executable)


def jobs(paths, ids=None, datasets=None):
    config = load_experiment_config()
    if (
        paths.general_root
        and paths.block_v1_root
        and paths.general_root.resolve() == paths.block_v1_root.resolve()
    ):
        raise ValueError("General and Block-v1 must have distinct roots")
    for key in dict.fromkeys(ids or config["experiments"]):
        exp = config["experiments"][key]
        if not exp["enabled"]:
            if ids:
                raise ValueError(f"Disabled experiment: {key}")
            continue
        for dataset in dict.fromkeys(datasets or ("general", "block_v1")):
            if dataset == "general" and exp["model"] == "trcm":
                continue
            yield key, exp, paths.bind(dataset, paths.run_id)


def targets(paths, exp):
    if exp["model"] == "trcm":
        return ["Q30"]
    result = ["general"] if paths.training_dataset == "general" else ["Q06", "Q12", "Q18", "Q30"]
    if (
        paths.real_ir_root
        and paths.training_dataset == load_experiment_config()["runtime"]["real_training_dataset"]
    ):
        result.append("real_ir")
    return result
