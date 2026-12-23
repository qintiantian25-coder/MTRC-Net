from __future__ import annotations

import configparser
import contextlib
import fcntl
import json
import os
import platform
import subprocess
import sys
import traceback
from collections import deque
from pathlib import Path

import torch

from . import gpu as hardware, selection, provenance, manifest
from .stage3 import MODES, check_files
from .settings import FULL, STAGE3_SHA256, WORKSPACE_ROOT, Paths, load_experiment_config
from .training import _atomic_json, _load_checkpoint, _set_status, run_baseline, sha256


def _trcm_config(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    resume: bool,
    gpu: str,
) -> Path:
    config = configparser.ConfigParser()
    formal_config = WORKSPACE_ROOT / str(experiment.get("formal_config", "stage3.cfg"))
    if not formal_config.is_file():
        raise FileNotFoundError(f"Formal MTRC config is missing: {formal_config}")
    with formal_config.open(encoding="utf-8") as stream:
        config.read_file(stream)

    run_dir = paths.run(experiment)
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
    training["gpu"] = "0"
    sampling, explicit = MODES[experiment["variant"]]
    training["trcm_sampling_mode"] = sampling
    training["trcm_explicit_differences"] = str(explicit)
    if experiment_id == FULL:
        training["ipt_experiment_id"] = FULL
    training["ablation_mode"] = str(experiment["variant"])
    settings = load_experiment_config()
    if settings.get("verification_only") and settings.get("verification_mode") != "production-smoke":
        training["nThreads"] = str(settings["runtime"]["workers"])
    if int(training["nThreads"]) == 0:
        training["persistent_workers"] = "False"

    run_dir.mkdir(parents=True, exist_ok=True)
    config["inference"]["precision_mode"] = "original_fp32"
    config["evaluation"]["checkpoint"] = str(stage2_dir / "model_best_blockv1_trc.pt")
    config["inference"]["checkpoint"] = config["evaluation"]["checkpoint"]
    path = run_dir / "training.cfg"
    with path.open("w", encoding="utf-8") as stream:
        config.write(stream)
    training["resume_from"] = str(initial)
    training["resume_mode"] = "finetune"
    with (run_dir / "inference.cfg").open("w", encoding="utf-8") as stream:
        config.write(stream)
    return path


def run_trcm(experiment_id: str, experiment: dict, paths: Paths, gpu: str) -> Path:
    run_dir = paths.run(experiment)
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
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(WORKSPACE_ROOT), env.get("PYTHONPATH", ""))))
        if not gpu.startswith("cuda:"):
            raise ValueError("Formal Stage-3 trainer requires CUDA")
        physical = int(gpu.split(":")[1])
        env["CUDA_VISIBLE_DEVICES"] = hardware.devices()[physical]["uuid"]
        env["MTRC_IPT_PHYSICAL_GPU"] = str(physical)
        env["MKL_THREADING_LAYER"] = "GNU"  # torch uses libgomp in the Stage-3 subprocess
        command = [
            sys.executable,
            "-u",
            "main.py",
            "--train",
            "--config_path",
            str(config_path),
        ]
        _set_status(
            run_dir / "status.json",
            command=command,
            config=str(config_path),
        )
        with log_path.open("a", encoding="utf-8") as log:
            offset = log.tell()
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
            excerpt = _last_log_lines(log_path, offset=offset)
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
    return run_dir / "model_stage2" / "model_best_blockv1_trc.pt"


def weights(paths, exp):
    root = paths.run(exp)
    if exp["model"] == "trcm":
        return [
            paths.stage1_checkpoint,
            paths.trcm_init_checkpoint,
            root / "model_stage2/model_best_blockv1_trc.pt",
        ], root / "model_stage2/latest.pt"
    if exp["model"] == "wbtsn":
        return [
            root / "stage1/best.pt",
            root / "stage2/best.pt",
        ], root / "stage2/last.pt"
    return [root / "best.pt"], root / "last.pt"


def require_complete(paths, exp):
    files, last = weights(paths, exp)
    for path in [*files, last]:
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint missing: {path}")
    if exp["model"] != "trcm":
        reports, hashes = selection.report(paths.run(exp), exp)
        for stage, info in reports.items():
            policy = selection.stage_policy(exp, stage)
            if not selection.finished(info, policy["max_epochs"], policy):
                raise RuntimeError(f"Incomplete training: {stage}")
    if exp["model"] == "wbtsn":
        stage1_last = files[0].with_name("last.pt")
        primary = _load_checkpoint(stage1_last, torch.device("cpu"))
        if (
            primary["epoch"] + 1 != reports["stage1"]["last"]["epoch"]
            or primary["early_stopping"] != reports["stage1"]["early_stopping"]
            or primary["experiment_config"] != exp
            or primary["config_sha256"] != reports["stage1"]["config_sha256"]
            or not primary["optimizer_state_dict"]["state"]
        ):
            raise RuntimeError(f"Stage I incomplete: {stage1_last}")
        del primary
    full = exp.get("phase2_id") == FULL
    if full:
        check_files(paths.run(exp))
    for path in (last, files[-1]):
        state = (
            torch.load(path, map_location="cpu", weights_only=True)
            if full
            else _load_checkpoint(path, torch.device("cpu"))
        )
        limit = exp.get("epochs", exp.get("epochs_stage2"))
        if exp["model"] != "trcm":
            info = reports["stage2" if exp["model"] == "wbtsn" else "training"]
            limit = info["last"]["epoch"]
            if path == last and state["early_stopping"] != info["early_stopping"]:
                raise RuntimeError("Early stopping record mismatch")
        if (
            state["global_step"] < 1
            or not 0 <= state["epoch"] < limit
            or (path == last and state["epoch"] + 1 != limit)
        ):
            raise RuntimeError(f"Training incomplete: {path}")
        if exp["model"] == "trcm":
            if state["variant"] != exp["variant"] or not state["optimizer_R_state_dict"]["state"]:
                raise RuntimeError(f"Bad TRCM checkpoint: {path}")
            if path == last:
                best_epoch = state["best_blockv1_trc_epoch"]
            elif state["epoch"] != best_epoch:
                raise RuntimeError("Best TRCM epoch differs from latest record")
        elif state["experiment_config"] != exp:
            raise RuntimeError(f"Checkpoint config mismatch: {path}")
        if exp["model"] != "trcm":
            if (
                state["config_sha256"] != info["config_sha256"]
                or state["selection_metric"] != info["metric"]
                or (path != last and state["epoch"] + 1 != info["selected"]["epoch"])
            ):
                raise ValueError(f"Invalid formal validation checkpoint: {path}")
            optimizers = (
                ("g_optimizer_state_dict", "d_optimizer_state_dict")
                if exp["model"] == "wbtsn"
                else ("optimizer_state_dict",)
            )
            if any(not state[k]["state"] for k in optimizers):
                raise RuntimeError(f"Incomplete optimizer: {path}")
        if exp["model"] == "wbtsn" and state["stage1_sha256"] != sha256(files[0]):
            raise RuntimeError("WBTSN Stage I and II mismatch")
        del state
    if exp["model"] != "trcm":
        return hashes
    return {str(path): sha256(path) for path in [*files, last]}


def prepare(key, paths, finetune=None, *, evaluation=False):
    config = load_experiment_config()
    exp = config["experiments"][key].copy()
    if not exp["enabled"]:
        raise ValueError(f"Disabled experiment: {key}")
    if exp.get("phase3_id"):
        from .phase3 import source_dir

        if (
            paths.training_dataset != "block_v1"
            or finetune is not None
            or paths.run_id in ("default", exp["source_run"])
            or (paths.run_id == "smoke" and not config.get("verification_only"))
        ):
            raise ValueError("Phase 3 requires an independent --run-id and the fixed Block-v1 recipe")
        exp["init_dir"] = str(source_dir(paths, exp, config))
        return exp
    if exp["model"] != "trcm":
        exp["selection_metric"] = config["selection"][paths.training_dataset]
    if paths.training_dataset == exp["training_dataset"] and finetune is None:
        return exp
    if exp.get("phase2_id") or exp["model"] == "trcm" or paths.training_dataset != "block_v1":
        raise ValueError(f"Invalid experiment/dataset: {key}/{paths.training_dataset}")
    if evaluation:
        saved = json.loads((paths.run(exp) / "config_snapshot.json").read_text())["experiment"]
        finetune = saved.get("finetune")
    if not finetune:
        raise ValueError("External Block-v1 training requires the separate finetune command")
    general = paths.bind("general", finetune["from_general_run"])
    if general.run_id == paths.run_id:
        raise ValueError("Use a new --run-id for Block-v1 fine-tuning")
    if finetune["epochs"] < 1:
        raise ValueError("Fine-tuning requires a positive epoch budget")
    if exp["model"] == "wbtsn":
        if not finetune.get("epochs_stage2") or finetune["epochs_stage2"] < 1:
            raise ValueError("WBTSN requires --epochs-stage2")
        exp.update(epochs_stage1=finetune["epochs"], epochs_stage2=finetune["epochs_stage2"])
    else:
        if finetune.get("epochs_stage2") is not None:
            raise ValueError("--epochs-stage2 is only for WBTSN")
        exp["epochs"] = finetune["epochs"]
    for name, value in config["finetune"].get(exp["model"], {}).items():
        if not name.startswith("learning_rate") or name not in exp or value <= 0:
            raise ValueError(f"Invalid fine-tuning override: {name}")
        exp[name] = value
    exp.update(training_dataset="block_v1", finetune=finetune, init_dir=str(general.run(exp)))
    return exp


def _general_initialization(paths, key, exp, verification):
    general = paths.bind("general", exp["finetune"]["from_general_run"])
    root = general.run(exp)
    snapshot = json.loads((root / "config_snapshot.json").read_text())
    source = snapshot["experiment"]
    # The target may have a shorter schedule, but must use the same architecture.
    architecture = (
        "model",
        "variant",
        "generator_base_channels",
        "generator_residual_blocks",
        "num_features",
        "num_extract_blocks",
        "num_reconstruct_blocks",
        "deformable_groups",
        "num_blocks",
        "dcn_backend",
    )
    if (
        snapshot["experiment_id"] != key
        or snapshot["training_dataset"] != "general"
        or source["selection_metric"] != load_experiment_config()["selection"]["general"]
        or snapshot["run_id"] != general.run_id
        or snapshot["verification_only"] != verification
        or any(source.get(k) != exp.get(k) for k in architecture)
    ):
        raise ValueError(f"Incompatible General initialization: {root}")
    original = json.loads((root / "status.json").read_text())
    if original["state"] != "completed" or original["sha256"] != require_complete(general, source):
        raise ValueError("General initialization run incomplete or modified")
    return weights(general, source)[0]


def run_experiment(experiment_id, paths, gpu, finetune=None):
    exp = prepare(experiment_id, paths, finetune)
    root = paths.run(exp)
    root.mkdir(parents=True, exist_ok=True)
    status = root / "status.json"
    runtime = load_experiment_config()["runtime"]
    if gpu == "auto":
        available = hardware.devices()
        gpu = f"cuda:{next(iter(available))}" if available else "cpu"
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(
            experiment_id=experiment_id,
            experiment=exp,
            runtime=runtime,
            training_dataset=paths.training_dataset,
            adaptation="block_v1_finetune" if exp.get("finetune") else "none",
            dataset_root=str(paths.dataset_root),
            run_id=paths.run_id,
            verification_only=load_experiment_config().get("verification_only", False),
        )
        manifest.check_training(paths, exp)
        inputs = []
        data = provenance.training_manifests(paths.dataset_root)
        config["data_manifests"] = {name: manifest.digest(rows) for name, rows in data.items()}
        config["training_revision"] = provenance.revision()
        config["verification_mode"] = load_experiment_config().get("verification_mode")
        if config["verification_mode"] == "production-smoke":
            config["schedule_steps"] = load_experiment_config().get("schedule_steps", {})
        if exp["model"] == "basicvsrpp":
            from .spynet import URL, SHA256, official_state

            if exp.get("phase3_id"):
                config["spynet"] = dict(initialization="full_exp09_checkpoint", sha256=exp["hashes"][0])
            elif exp["spynet_pretrained"]:
                official_state(exp["spynet_pretrained"])
                config["spynet"] = dict(url=URL, sha256=SHA256)
            else:
                config["spynet"] = dict(initialization="random")
        if exp["model"] == "trcm":
            sampling, explicit = MODES[exp["variant"]]
            config["ablation"] = dict(sampling=sampling, explicit_differences=explicit)
            config["selection_metric"] = "blockv1_trc"
            inputs = [
                paths.stage1_checkpoint,
                paths.trcm_init_checkpoint,
                WORKSPACE_ROOT / exp["formal_config"],
            ]
        if exp.get("spynet_pretrained"):
            inputs.append(exp["spynet_pretrained"])
        if exp.get("phase3_id"):
            from .phase3 import verify_source, files

            config["initialization"] = verify_source(exp)
            inputs.extend(files(exp))
        elif exp.get("init_dir"):
            inputs.extend(_general_initialization(paths, experiment_id, exp, config["verification_only"]))
        config["init_sha256"] = {str(path): sha256(path) for path in inputs}
        if experiment_id == FULL:
            if (
                config["verification_mode"] != "quick"
                and config["init_sha256"][str(paths.trcm_init_checkpoint)] != STAGE3_SHA256
            ):
                raise ValueError("Exp07 requires the verified recipe_E10 stage3_init.pt")
            if (root / "model_stage2/latest.pt").exists():
                check_files(root)
        snapshot = root / "config_snapshot.json"
        if snapshot.exists():
            if json.loads(snapshot.read_text()) != config:
                old = json.loads(snapshot.read_text())
                changed = [k for k in config if old.get(k) != config[k]]
                raise ValueError(f"Configuration changed {changed}. Choose a new --run-id: {root}")
            for name, digest in config["data_manifests"].items():
                if manifest.digest(json.loads((root / f"{name}_manifest.json").read_text())) != digest:
                    raise ValueError(f"Recorded {name} manifest changed. Choose a new --run-id")
            if status.exists() and json.loads(status.read_text()).get("state") == "completed":
                if require_complete(paths, exp) != json.loads(status.read_text())["sha256"]:
                    raise RuntimeError(f"Checkpoint changed: {root}")
                print(f"SKIP completed {root}")
                return weights(paths, exp)[0][-1]
            if exp.get("phase3_id"):
                history = root / "epochs.csv"
                if history.is_file():
                    import csv

                    with history.open() as stream:
                        for stage in {row["stage"] for row in csv.DictReader(stream)}:
                            directory = root if stage == "training" else root / stage
                            if not (directory / "last.pt").is_file():
                                raise ValueError(f"Missing resume checkpoint for {stage}")
                for checkpoint in root.rglob("best.pt"):
                    if not checkpoint.with_name("selection.json").is_file():
                        raise ValueError("Missing Phase 3 selection metadata")
                if (root / "stage2/last.pt").exists() and not (root / "stage1/last.pt").exists():
                    raise ValueError("Missing WBTSN Stage I resume state")
            for selection_file in root.rglob("selection.json"):
                if not selection_file.with_name("last.pt").is_file():
                    raise FileNotFoundError(f"Missing last.pt for {selection_file}")
            if (root / "model_stage2/model_best_blockv1_trc.pt").exists() and not (
                root / "model_stage2/latest.pt"
            ).exists():
                raise FileNotFoundError("Missing Stage-3 resume checkpoint latest.pt")
            if not runtime["resume"]:
                raise ValueError("Use a new run ID or enable resume")
        else:
            if any(root.rglob("*.pt")):
                raise ValueError("Checkpoint without a configuration snapshot. Choose a new --run-id")
            for name, rows in data.items():
                _atomic_json(root / f"{name}_manifest.json", rows)
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKSPACE_ROOT, text=True)
            pins = subprocess.check_output(["git", "submodule", "status"], cwd=WORKSPACE_ROOT, text=True)
            (root / "git_revision.txt").write_text(revision + pins)
            _atomic_json(
                root / "environment.json",
                dict(
                    python=sys.version,
                    executable=sys.executable,
                    platform=platform.platform(),
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    packages=subprocess.check_output(
                        [sys.executable, "-m", "pip", "freeze"], text=True
                    ).splitlines(),
                ),
            )
            _atomic_json(snapshot, config)
        _set_status(
            status,
            experiment_id=experiment_id,
            state="running",
            device=gpu,
            error=None,
            traceback=None,
            oom=False,
            failed_at=None,
            evaluation_state=None,
        )
        try:
            if exp["model"] == "trcm":
                best = run_trcm(experiment_id, exp, paths, gpu)
            else:
                with (root / "training.log").open("a", buffering=1) as log:
                    with (
                        contextlib.redirect_stdout(log),
                        contextlib.redirect_stderr(log),
                    ):
                        best = run_baseline(experiment_id, exp, paths, gpu)
            hashes = require_complete(paths, exp)
            _set_status(
                status,
                state="completed",
                stage="complete",
                sha256=hashes,
                best_checkpoint=str(best),
            )
            return best
        except BaseException as exc:
            with (root / "training.log").open("a") as log:
                traceback.print_exc(file=log)
            _set_status(
                status,
                state="failed",
                error=str(exc),
                oom="out of memory" in str(exc).lower(),
                traceback=traceback.format_exc(),
            )
            raise


def _last_log_lines(path: Path, count: int = 30, offset: int = 0) -> str:
    if not path.is_file():
        return "(log not created)"
    lines = deque(maxlen=count)
    oom = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(offset)
        for line in stream:
            oom |= "out of memory" in line.lower() or "outofmemoryerror" in line.lower()
            lines.append(line)
    return ("Out of memory during current launch\n" if oom else "") + "".join(lines)
