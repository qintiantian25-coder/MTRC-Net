from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import gpu as hardware
from .evaluation import evaluate_experiment
from .runner import prepare, run_experiment
from .settings import (
    WORKSPACE_ROOT,
    interpreter,
    jobs,
    load_experiment_config,
    targets,
)
from .tables import generate_tables
from .training import _set_status


def gpu_inventory() -> list[dict[str, int]]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return []
    inventory = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 4:
            continue
        index, used, total, utilization = (int(value.strip()) for value in row)
        inventory.append(
            {
                "index": index,
                "memory_used_mib": used,
                "memory_total_mib": total,
                "utilization_percent": utilization,
            }
        )
    visible = hardware.devices()
    return [row for row in inventory if row["index"] in visible]


def minimum_memory(config, exp):
    # Smoke runs measure the real peak on an explicitly chosen GPU before calibration.
    if config.get("verification_only"):
        return config["runtime"]["memory_reserve_mib"]
    model = exp["model"]
    if model == "trcm":
        name = exp["variant"]
    elif model in ("edvr", "basicvsrpp"):
        name = f"{model}_{exp['variant']}"
    else:
        name = model
    return max(config["runtime"]["memory_reserve_mib"], config["gpu_min_free_mib"][name])


def plan_rows(paths, ids=None, datasets=None):
    config = load_experiment_config()
    for key, exp, bound in jobs(paths, ids, datasets):
        required = [
            bound.dataset_root / f"{split}_{suffix}"
            for split in ("train", "val")
            for suffix in ("blur", "sharp")
        ]
        required.append(bound.dataset_root / "val_mask")
        if exp.get("loss") == "region_balanced_l1" or exp.get("phase3_id"):
            required.append(bound.dataset_root / "train_mask")
        if exp["model"] == "trcm":
            required += [
                bound.stage1_checkpoint,
                bound.trcm_init_checkpoint,
                bound.dataset_root / "train_mask",
                bound.dataset_root / "val_mask",
            ]
        if exp.get("phase3_id"):
            from .phase3 import files, source_dir

            required.extend(files(dict(exp, init_dir=str(source_dir(bound, exp, config)))))
        if exp.get("spynet_pretrained"):
            required.append(Path(exp["spynet_pretrained"]))
        requested = targets(bound, exp)
        for target in requested:
            if target == "real_ir":
                required += [paths.real_ir_root, paths.real_evaluator]
            elif target == "general":
                required += [bound.general_root / f"test_{suffix}" for suffix in ("blur", "sharp", "mask")]
            else:
                required += [
                    bound.block_v1_root / "test_sharp",
                    bound.severity_root / target / "test_blur",
                    bound.severity_root / target / "test_mask",
                ]
        missing = sorted(set(str(f) for f in required if not f or not f.exists()))
        yield dict(
            id=key,
            dataset=bound.training_dataset,
            run=str(bound.run(exp)),
            model=exp["model"],
            variant=exp.get("variant", "default"),
            selection="blockv1_trc"
            if exp["model"] == "trcm"
            else exp.get("selection_metric", config["selection"][bound.training_dataset]),
            min_free_mib=minimum_memory(config, exp),
            epochs=exp.get("epochs", exp.get("epochs_stage1", 0)) + exp.get("epochs_stage2", 0),
            targets=requested,
            missing=missing,
            python=interpreter(exp["model"]),
        )


def dry_run(paths, strict=False, ids=None, datasets=None):
    rows = list(plan_rows(paths, ids, datasets))
    if not rows:
        raise ValueError("No eligible experiment/dataset pairs")
    print(json.dumps(rows, indent=2))
    print(f"GPUs: {gpu_inventory()}")
    if strict and any(row["missing"] for row in rows):
        raise RuntimeError("Missing required assets")
    return rows


def _choose_free_gpu(active, runtime, requested, minimum=None, pool=None):
    pool = gpu_inventory() if pool is None else pool
    if requested != "auto":
        index = int(requested.removeprefix("cuda:"))
        pool = [gpu for gpu in pool if gpu["index"] == index]
    if not pool:
        raise RuntimeError(f"No matching GPU: {requested}")
    for gpu in pool:
        if (
            gpu["index"] not in active
            and gpu["utilization_percent"] < runtime["max_utilization"]
            and gpu["memory_total_mib"] - gpu["memory_used_mib"] >= (minimum or runtime["memory_reserve_mib"])
        ):
            return gpu["index"]
    return None


def run_job(key, paths, gpu, evaluate=False, finetune=None):
    exp = prepare(key, paths, finetune)
    if exp.get("phase3_id"):
        import fcntl

        root = paths.run(exp)
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".job.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _execute_job(key, paths, gpu, evaluate, finetune, exp)
    return _execute_job(key, paths, gpu, evaluate, finetune, exp)


def _execute_job(key, paths, gpu, evaluate, finetune, exp):
    config = load_experiment_config()
    runtime = config["runtime"]
    if gpu == "auto":
        minimum = minimum_memory(config, config["experiments"][key])
        while (gpu_id := _choose_free_gpu(set(), runtime, gpu, minimum)) is None:
            time.sleep(runtime["poll_seconds"])
        gpu = f"cuda:{gpu_id}"
    elif gpu != "cpu" and not config.get("verification_only"):
        # A direct run specifies an immediate reservation. launch handles the queue.
        gpu_id = int(gpu.removeprefix("cuda:"))
        minimum = minimum_memory(config, config["experiments"][key])
        if not any(
            item["index"] == gpu_id and item["memory_total_mib"] - item["memory_used_mib"] >= minimum
            for item in gpu_inventory()
        ):
            raise RuntimeError(f"GPU {gpu_id} unavailable or below {minimum} MiB. Use launch to wait.")
        gpu = f"cuda:{gpu_id}"
    best = run_experiment(key, paths, gpu, finetune)
    print(f"Verified best: {best}")
    if evaluate:
        status = paths.run(exp) / "status.json"
        errors, outputs = {}, {}
        _set_status(status, evaluation_oom=False)
        for target in targets(paths, exp):
            _set_status(status, evaluation_state="running", target=target)
            try:
                outputs[target] = str(evaluate_experiment(key, exp, paths, target, gpu))
            except Exception as exc:
                import traceback

                traceback.print_exc()
                errors[target] = str(exc)
                if "out of memory" in str(exc).lower():
                    _set_status(status, evaluation_oom=True)
            _set_status(status, evaluations=outputs, evaluation_errors=errors)
            if errors and exp.get("phase3_id"):
                break
        _set_status(status, evaluation_state="failed" if errors else "completed")
        if errors:
            raise RuntimeError(f"Failed evaluations: {errors}")


def launch_all(paths, strict=False, ids=None, datasets=None, gpu="auto"):
    rows = dry_run(paths, strict, ids, datasets)
    runtime = load_experiment_config()["runtime"]
    active, failed = {}, []
    while rows or active:
        for process, (slot, row, log) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del active[process]
            print(f"{row['run']} exit={code}", flush=True)
            if code:
                failed.append(row["run"])
        while rows and (not runtime["max_parallel_jobs"] or len(active) < runtime["max_parallel_jobs"]):
            pool = gpu_inventory()
            for index, pending in enumerate(rows):
                slot = _choose_free_gpu(
                    {v[0] for v in active.values()}, runtime, gpu, pending["min_free_mib"], pool
                )
                if slot is not None:
                    break
            else:
                break
            row = rows.pop(index)
            root = Path(row["run"])
            root.mkdir(parents=True, exist_ok=True)
            log = (root / "scheduler.log").open("a")
            command = [
                row["python"],
                "-Bu",
                "-m",
                "ipt_experiments.cli",
                "--profile",
                paths.profile,
                "run",
                "--experiment",
                row["id"],
                "--dataset",
                row["dataset"],
                "--gpu",
                f"cuda:{slot}",
                "--run-id",
                paths.run_id,
                "--with-evaluation",
            ]
            try:
                process = subprocess.Popen(
                    command,
                    cwd=WORKSPACE_ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, MKL_THREADING_LAYER="GNU"),
                )
            except OSError as exc:
                print(exc, file=log)
                log.close()
                failed.append(row["run"])
                continue
            active[process] = (slot, row, log)
            print(f"Started {root} on cuda:{slot}, pid={process.pid}", flush=True)
        if rows or active:
            if not active:
                print("Waiting for GPU memory/utilization", flush=True)
            time.sleep(runtime["poll_seconds"])
    if not ids or any(
        not (e.get("phase2_id") or e.get("phase3_id"))
        for e in (load_experiment_config()["experiments"][k] for k in ids)
    ):
        print(f"Report: {generate_tables(paths)}")
    if failed:
        print("Failed jobs:", failed)
    return int(bool(failed))


def monitor(paths, experiment=None, run_id=None):
    print("GPUs:", gpu_inventory())
    root = paths.results_root
    disk = next(p for p in (root, *root.parents) if p.exists())
    print(f"Free disk: {shutil.disk_usage(disk).free // 2**30} GiB")
    for status in sorted((root / "runs").rglob("status.json")):
        if run_id and status.parent.name != run_id:
            continue
        item = json.loads(status.read_text())
        if experiment and item.get("experiment_id") != experiment:
            continue
        durations = []
        history = status.parent / "epochs.csv"
        if history.exists():
            with history.open() as stream:
                durations = [
                    float(r["epoch_seconds"]) for r in csv.DictReader(stream) if r.get("epoch_seconds")
                ]
        eta = (
            (max(0, item.get("total_epochs", 0) - item.get("epoch", 0)) * sum(durations) / len(durations))
            if durations
            else None
        )
        peaks = status.parent / "gpu.json"
        if peaks.is_file():
            print(
                "Peak MiB:",
                {
                    k: round(v["peak_allocated_mib"])
                    for k, v in json.loads(peaks.read_text()).items()
                    if "peak_allocated_mib" in v
                },
            )
        print(
            status.parent.relative_to(root),
            f"ETA_seconds={eta}",
            " ".join(
                f"{key}={item.get(key)}"
                for key in (
                    "state",
                    "device",
                    "stage",
                    "epoch",
                    "total_epochs",
                    "train_loss",
                    "val_psnr",
                    "evaluation_state",
                    "target",
                    "oom",
                    "evaluation_oom",
                    "error",
                    "evaluation_errors",
                )
            ),
        )
