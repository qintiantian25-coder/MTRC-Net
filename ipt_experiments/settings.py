from __future__ import annotations

import math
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
            / experiment.get("phase3_id", experiment.get("phase2_id", ""))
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


FULL = "exp07_trcm_full"
PHASE2 = load_toml(PACKAGE_ROOT / "config/phase2.toml")["experiments"]
STAGE3_SHA256 = "1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28"


def _phase2(config):
    entries = config["experiments"]
    for key, spec in PHASE2.items():
        if key not in entries:
            continue
        parent = entries[spec["inherits"]]
        if key != FULL:
            normal = entries[key].get("lambda_normal", 1.0)
            diagnostics = entries[key].get("diagnostics", True)
            if (
                type(normal) not in (float, int)
                or not math.isfinite(normal)
                or normal < 0
                or type(diagnostics) is not bool
            ):
                raise ValueError(f"Invalid region loss or diagnostic option: {key}")
            spec = dict(spec, lambda_normal=normal, diagnostics=diagnostics)
        if entries[key] != spec or config["gpu_min_free_mib"].get("full") != 73728:
            raise ValueError(f"Invalid second-phase configuration: {key}")
        entry = dict(parent, **spec, phase2_id=key, enabled=True)
        if key == FULL:
            if entry["model"] != "trcm" or entry["formal_config"] != "stage3.cfg":
                raise ValueError("Expected official Stage-3")
        else:
            edvr = key == "exp08_edvr_balanced"
            expected = dict(
                model="edvr" if edvr else "basicvsrpp",
                variant="standard",
                num_features=64,
                learning_rate=1e-4,
                min_epochs=40,
            )
            if edvr:
                expected.update(deformable_groups=8, num_extract_blocks=5, num_reconstruct_blocks=10)
            else:
                expected.update(num_blocks=7)
                if not entry["spynet_pretrained"]:
                    raise ValueError("Exp09 requires official SPyNet initialization")
            if not config.get("verification_only"):
                expected.update(epochs=100, batch_size=1, patch_size=128 if edvr else 256)
            policy = dict(monitor="val_blind_psnr", mode="max", patience=15, min_delta=0.01)
            if (
                not expected.items() <= entry.items()
                or not policy.items() <= entry["early_stopping"].items()
                or config["selection"]["general"] != "val_blind_psnr"
                or entry.get("init_dir")
            ):
                raise ValueError(f"Incompatible calibrated protocol for {key}")
        entries[key] = entry


SELECTION_METRICS = ("val_full_mae", "val_full_psnr", "val_blind_psnr")


def load_experiment_config(env=None) -> dict[str, Any]:
    env = os.environ if env is None else env
    config = load_toml(Path(env.get("MTRC_IPT_CONFIG", EXPERIMENTS_CONFIG)))
    mode = config.get("verification_mode")
    if mode and (not config.get("verification_only") or mode not in ("quick", "production-smoke")):
        raise ValueError("Invalid verification mode")
    if mode:
        config["runtime"]["poll_seconds"] = 1
        if mode == "quick":
            config["runtime"]["workers"] = 0
    for dataset in ("general", "block_v1"):
        if config["selection"][dataset] not in SELECTION_METRICS:
            raise ValueError(f"Invalid validation metric for {dataset}")
    for value in config["gpu_min_free_mib"].values():
        if not isinstance(value, int) or value < 1:
            raise ValueError("Invalid GPU threshold")
    if config["frame_count"] != 5:
        raise ValueError("IPT requires five frames")
    stop = config["early_stopping"]
    if (
        stop["monitor"] not in SELECTION_METRICS
        or stop["mode"] != ("min" if stop["monitor"] == "val_full_mae" else "max")
        or any(type(stop[k]) is not int or stop[k] < 1 for k in ("patience", "recent_epochs"))
        or not math.isfinite(stop["min_delta"])
        or stop["min_delta"] < 0
    ):
        raise ValueError("Invalid early stopping parameters")
    for key_id, entry in config["experiments"].items():
        if key_id in PHASE2:
            continue
        trcm = entry["model"] == "trcm"
        if entry["training_dataset"] != ("block_v1" if trcm else "general"):
            raise ValueError("Phase one only trains external models on General and Stage-3 on Block-v1")
        if not trcm:
            entry["early_stopping"] = stop.copy()
            for suffix in ("_stage1", "_stage2") if entry["model"] == "wbtsn" else ("",):
                minimum, maximum = entry["min_epochs" + suffix], entry["epochs" + suffix]
                floor, cap = (20, 60) if suffix == "_stage2" else (40, 100)
                if type(minimum) is not int or minimum < 1 or type(maximum) is not int or maximum > cap:
                    raise ValueError("Invalid external model epoch limits")
                if not config.get("verification_only") and not floor <= minimum <= maximum:
                    raise ValueError("Invalid minimum epochs for phase one")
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
            capacity = env.get("MTRC_IPT_CAPACITY", entry.get("variant", "standard"))
            if capacity not in ("light", "standard"):
                raise ValueError(capacity)
            entry["variant"] = capacity
            entry.update(config[capacity][entry["model"]])
        if entry["model"] == "basicvsrpp":
            if entry["patch_size"] < 256:
                raise ValueError("BasicVSR++ requires patch_size >= 256")
            source = env.get("MTRC_IPT_SPYNET", entry["spynet_pretrained"])
            if not source:
                raise ValueError("Empty SPyNet path. Use 'random' explicitly for random initialization")
            entry["spynet_pretrained"] = (
                None if source == "random" else str(Path(source).expanduser().absolute())
            )
        for key, value in entry.items():
            if key.startswith(("epochs", "batch_size", "learning_rate", "patch_size")) and value <= 0:
                raise ValueError(f"Invalid {key}: {value}")
            if mode and key.startswith("epochs"):
                entry[key] = 2
            if mode == "quick":
                if key.startswith("batch_size"):
                    entry[key] = config.get("stage3_subset", 1)
                if key == "patch_size" and entry["model"] != "basicvsrpp" and not config.get("stage3_subset"):
                    entry[key] = 64
    _phase2(config)
    if env.get("MTRC_IPT_PHASE3") == "1":
        from .phase3 import register

        register(config)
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
        if not ids and (key in PHASE2 or exp.get("phase3_id")):
            continue
        if not exp["enabled"]:
            if ids:
                raise ValueError(f"Disabled experiment: {key}")
            continue
        dataset = exp["training_dataset"]
        if not datasets or dataset in datasets:
            yield key, exp, paths.bind(dataset, paths.run_id)


def targets(paths, exp):
    if exp["model"] == "trcm":
        return ["Q06", "Q12", "Q18", "Q30"] if exp["variant"] == "full" else ["Q30"]
    result = ["Q06", "Q12", "Q18", "Q30"]
    if paths.training_dataset == "general":
        result.insert(0, "general")
        if (
            not exp.get("phase2_id")
            and paths.real_ir_root
            and paths.real_evaluator
            and paths.real_evaluator.is_file()
        ):
            result.append("real_ir")
    return result
