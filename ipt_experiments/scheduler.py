from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .evaluation import evaluate_experiment
from .runner import prepare, run_experiment, weights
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
    return inventory


def plan_rows(paths, ids=None, datasets=None):
    for key, exp, bound in jobs(paths, ids, datasets):
        required = [
            bound.dataset_root / f"{split}_{suffix}"
            for split in ("train", "val")
            for suffix in ("blur", "sharp")
        ]
        if exp["model"] == "trcm":
            required += [
                bound.stage1_checkpoint,
                bound.trcm_init_checkpoint,
                bound.dataset_root / "train_mask",
                bound.dataset_root / "val_mask",
            ]
        if exp.get("spynet_pretrained"):
            required.append(Path(exp["spynet_pretrained"]))
        if (
            bound.training_dataset == "block_v1"
            and exp["model"] != "trcm"
            and os.getenv("MTRC_IPT_INIT_GENERAL_RUN")
        ):
            general = paths.bind("general", os.environ["MTRC_IPT_INIT_GENERAL_RUN"])
            best, last = weights(general, exp)
            source = general.run(exp)
            required.extend([source / "config_snapshot.json", source / "status.json", *best, last])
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


def _choose_free_gpu(active, runtime, requested):
    pool = gpu_inventory()
    if requested != "auto":
        index = int(requested.removeprefix("cuda:"))
        pool = [gpu for gpu in pool if gpu["index"] == index]
    if not pool:
        raise RuntimeError(f"No matching GPU: {requested}")
    for gpu in pool:
        if (
            gpu["index"] not in active
            and gpu["utilization_percent"] < runtime["max_utilization"]
            and gpu["memory_total_mib"] - gpu["memory_used_mib"] >= runtime["memory_reserve_mib"]
        ):
            return gpu["index"]
    return None


def run_job(key, paths, gpu, evaluate=False):
    runtime = load_experiment_config()["runtime"]
    if gpu == "auto":
        while (gpu_id := _choose_free_gpu(set(), runtime, gpu)) is None:
            time.sleep(runtime["poll_seconds"])
        gpu = f"cuda:{gpu_id}"
    best = run_experiment(key, paths, gpu)
    print(f"Verified best: {best}")
    if evaluate:
        exp = prepare(key, paths)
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
            slot = _choose_free_gpu({v[0] for v in active.values()}, runtime, gpu)
            if slot is None:
                break
            row = rows.pop(0)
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
