from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .evaluation import evaluate_experiment
from .runner import run_experiment
from .settings import Paths, WORKSPACE_ROOT, load_experiment_config
from .tables import write_measured_evaluation_index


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
        inventory.append({"index": index, "memory_used_mib": used, "memory_total_mib": total,
                          "utilization_percent": utilization})
    return inventory


def build_plan(paths: Paths) -> dict:
    config = load_experiment_config()
    runtime = config["runtime"]
    inventory = gpu_inventory()
    reserve = int(runtime["memory_reserve_mib"])
    eligible = [
        gpu for gpu in inventory
        if gpu["memory_total_mib"] - gpu["memory_used_mib"] > reserve
    ]
    dataset_root = paths.dataset_root
    required_dirs = [
        dataset_root / f"{split}_{suffix}"
        for split in ("train", "val", "test")
        for suffix in ("blur", "sharp", "mask")
    ]
    required_checkpoints = [paths.stage1_checkpoint, paths.trcm_init_checkpoint]
    experiments = []
    for experiment_id, experiment in config["experiments"].items():
        if not experiment.get("enabled"):
            continue
        missing = [str(path) for path in required_dirs if not path.is_dir()]
        if experiment["model"] == "trcm":
            missing.extend(str(path) for path in required_checkpoints if not path.is_file())
        experiments.append({
            "id": experiment_id,
            "name": experiment["name"],
            "model": experiment["model"],
            "enabled": True,
            "epochs": experiment.get("epochs", experiment.get("epochs_stage1", 0))
                      + experiment.get("epochs_stage2", 0),
            "missing_assets": sorted(set(missing)),
        })
    return {
        "profile": paths.profile,
        "branch_root": str(WORKSPACE_ROOT),
        "git_sha": _git_sha(),
        "dataset_root": str(dataset_root),
        "results_root": str(paths.results_root),
        "disk_free_gib": round(shutil.disk_usage(paths.results_root.parent).free / (1024 ** 3), 2),
        "gpu_inventory": inventory,
        "eligible_gpus": eligible,
        "max_parallel_jobs": len(eligible),
        "experiments": experiments,
    }


def dry_run(paths: Paths, strict: bool = False) -> dict:
    plan = build_plan(paths)
    for item in plan["experiments"]:
        suffix = "READY" if not item["missing_assets"] else "SERVER_ONLY / MISSING ASSETS"
        print(f"{item['id']}: {item['name']} — {suffix}; epochs={item['epochs']}")
        for missing in item["missing_assets"]:
            print(f"  missing: {missing}")
    print(f"Git SHA: {plan['git_sha']}")
    print(f"GPUs: {plan['gpu_inventory']}")
    print(f"Eligible parallel GPUs: {len(plan['eligible_gpus'])}")
    print(f"Free disk: {plan['disk_free_gib']} GiB")
    if strict and any(item["missing_assets"] for item in plan["experiments"]):
        raise RuntimeError("Dry-run found required server data/checkpoints missing")
    return plan


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=WORKSPACE_ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _choose_free_gpu(active: set[int], reserve_mib: int) -> int | None:
    for gpu in gpu_inventory():
        if gpu["index"] in active:
            continue
        available = gpu["memory_total_mib"] - gpu["memory_used_mib"]
        if available > reserve_mib and gpu["utilization_percent"] < 20:
            return gpu["index"]
    return None


def _device_from_status(paths: Paths, experiment_id: str) -> str:
    status_path = paths.results_root / experiment_id / "status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        device = status.get("device")
        if device and str(device).startswith("cuda:"):
            return device
    return "cuda:0"


def launch_all(paths: Paths, strict: bool = True) -> int:
    plan = dry_run(paths, strict=strict)
    if not plan["eligible_gpus"]:
        raise RuntimeError("No GPU has enough free memory; refusing to schedule training")
    config = load_experiment_config()
    pending = [item["id"] for item in plan["experiments"]]
    active: dict[subprocess.Popen, tuple[str, int, object]] = {}
    failed: list[str] = []
    reserve = int(config["runtime"]["memory_reserve_mib"])
    poll_seconds = int(config["runtime"]["poll_seconds"])
    while pending or active:
        launched = False
        reserved_gpus = {device for _, device, _ in active.values()}
        while pending:
            gpu = _choose_free_gpu(reserved_gpus, reserve)
            if gpu is None:
                break
            experiment_id = pending.pop(0)
            run_dir = paths.results_root / experiment_id
            log_dir = run_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log = (log_dir / "scheduler.log").open("a", encoding="utf-8")
            command = [
                sys.executable,
                "-m",
                "ipt_experiments.cli",
                "--profile",
                paths.profile,
                "run",
                "--experiment",
                experiment_id,
                "--gpu",
                f"cuda:{gpu}",
            ]
            env = os.environ.copy()
            env["MTRC_IPT_PROFILE"] = paths.profile
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(WORKSPACE_ROOT), env.get("PYTHONPATH", "")))
            )
            process = subprocess.Popen(
                command,
                cwd=WORKSPACE_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            active[process] = (experiment_id, gpu, log)
            reserved_gpus.add(gpu)
            print(f"Started {experiment_id} on cuda:{gpu}, pid={process.pid}")
            launched = True
        completed = []
        for process, (experiment_id, gpu, log) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            if code:
                failed.append(experiment_id)
                print(f"FAILED {experiment_id}, exit={code}")
            else:
                print(f"COMPLETED {experiment_id}")
            completed.append(process)
        for process in completed:
            del active[process]
        if active and not completed and not launched:
            time.sleep(poll_seconds)
        elif pending and not active and not launched:
            time.sleep(poll_seconds)

    eval_errors = []
    for item in plan["experiments"]:
        experiment_id = item["id"]
        config_entry = config["experiments"][experiment_id]
        status_path = paths.results_root / experiment_id / "status.json"
        if not status_path.is_file():
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") != "completed":
            continue
        try:
            result = evaluate_experiment(
                experiment_id,
                config_entry,
                paths,
                device_name=_device_from_status(paths, experiment_id),
            )
            print(f"EVALUATED {experiment_id}: {result}")
        except Exception as exc:
            eval_errors.append((experiment_id, f"{type(exc).__name__}: {exc}"))
            status.update({"evaluation_state": "failed", "evaluation_error": str(exc)})
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(f"EVALUATION FAILED {experiment_id}: {exc}")
    write_measured_evaluation_index(paths)
    if failed or eval_errors:
        print(f"Training failures: {failed}; evaluation failures: {eval_errors}")
        return 1
    return 0
