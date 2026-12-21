from __future__ import annotations

import configparser
import os
import subprocess
import sys
import traceback
from pathlib import Path

from .settings import Paths, WORKSPACE_ROOT, load_experiment_config
from .training import _set_status, run_baseline


def _trcm_config(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    resume: bool,
    gpu: str,
) -> Path:
    config = configparser.ConfigParser()
    formal_config = paths.formal_root / str(experiment.get("formal_config", "stage3.cfg"))
    if not formal_config.is_file():
        raise FileNotFoundError(f"Formal MTRC config is missing: {formal_config}")
    with formal_config.open(encoding="utf-8") as stream:
        config.read_file(stream)

    run_dir = paths.results_root / experiment_id
    stage2_dir = run_dir / "model_stage2"
    latest = stage2_dir / "latest.pt"
    initial_checkpoint_key = str(experiment.get("initial_checkpoint_key", "trcm_init_checkpoint"))
    initial = paths.resolve(getattr(paths, initial_checkpoint_key))
    stage1_checkpoint_key = str(experiment.get("stage1_checkpoint_key", "stage1_checkpoint"))
    stage1_checkpoint = paths.resolve(getattr(paths, stage1_checkpoint_key))
    resume_latest = resume and latest.is_file()
    if resume_latest:
        resume_from = latest
    else:
        resume_from = initial

    training = config["training"]
    training["dataset_path"] = str(paths.resolve(paths.dataset_root))
    training["save_dir"] = str(run_dir)
    training["stage1_pretrained_checkpoint"] = str(stage1_checkpoint)
    training["stage1_pretrained_dir"] = str(stage1_checkpoint.parent)
    training["resume_from"] = str(resume_from)
    training["resume_mode"] = "resume" if resume_latest else "finetune"
    training["finetuning"] = "True"
    training["lr"] = str(experiment["learning_rate"])
    training["num_epochs"] = str(experiment["epochs"])
    training["batch_size"] = str(experiment["batch_size"])
    training["patch_size"] = str(experiment["patch_size"])
    training["gpu"] = gpu.removeprefix("cuda:")
    training["trcm_sampling_mode"] = "point_sampling" if experiment["variant"] == "point_sampling" else "dense"
    training["trcm_explicit_differences"] = str(
        experiment["variant"] != "without_explicit_differences"
    )
    training["ablation_mode"] = str(experiment["variant"])
    runtime = load_experiment_config()["runtime"]
    training["nThreads"] = str(runtime["workers"])

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "training.cfg"
    with path.open("w", encoding="utf-8") as stream:
        config.write(stream)
    return path


def run_trcm(experiment_id: str, experiment: dict, paths: Paths, gpu: str) -> Path:
    run_dir = paths.results_root / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training.log"
    config_path = run_dir / "training.cfg"
    command = []
    _set_status(
        run_dir / "status.json",
        experiment_id=experiment_id,
        name=experiment["name"],
        state="running",
        stage="training",
        device=gpu,
        command=None,
        log=str(log_path),
        config=None,
        error=None,
    )
    try:
        config_path = _trcm_config(
            experiment_id,
            experiment,
            paths,
            resume=bool(load_experiment_config()["runtime"]["resume"]),
            gpu=gpu,
        )
        env = os.environ.copy()
        env["MTRC_IPT_PROFILE"] = paths.profile
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(WORKSPACE_ROOT), env.get("PYTHONPATH", "")))
        )
        command = [
            sys.executable,
            "-m",
            "training.main_semantic_stage2_mgtrc",
            "--config_path",
            str(config_path),
        ]
        _set_status(
            run_dir / "status.json",
            command=command,
            config=str(config_path),
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n=== Launch ===\n")
            log.write(" ".join(command) + "\n")
            log.flush()
            completed = subprocess.run(
                command,
                cwd=WORKSPACE_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode:
            excerpt = _last_log_lines(log_path)
            raise RuntimeError(
                f"TRCM command exited with code {completed.returncode}. "
                f"Reproduce: {' '.join(command)}\nLast log lines:\n{excerpt}"
            )
    except BaseException as exc:
        _set_status(
            run_dir / "status.json",
            experiment_id=experiment_id,
            name=experiment["name"],
            state="failed",
            stage="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            log=str(log_path),
            config=str(config_path),
        )
        raise
    _set_status(
        run_dir / "status.json",
        experiment_id=experiment_id,
        name=experiment["name"],
        state="completed",
        stage="complete",
        log=str(log_path),
        config=str(config_path),
    )
    return run_dir / "model_stage2" / "model_best_blockv1_trc.pt"


def run_experiment(experiment_id: str, paths: Paths, gpu: str):
    experiments = load_experiment_config()["experiments"]
    try:
        experiment = experiments[experiment_id]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment {experiment_id!r}; choose from {sorted(experiments)}") from exc
    if not experiment.get("enabled", False):
        raise ValueError(f"Experiment is disabled: {experiment_id}")
    if experiment["model"] == "trcm":
        return run_trcm(experiment_id, experiment, paths, gpu)
    return run_baseline(experiment_id, experiment, paths, gpu)


def _last_log_lines(path: Path, count: int = 30) -> str:
    if not path.is_file():
        return "(log not created)"
    with path.open(encoding="utf-8", errors="replace") as stream:
        lines = stream.readlines()
    return "".join(lines[-count:])
