"""One physical GPU, independent CLI jobs and bounded, evidence-based admission."""

import fcntl
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ipt_experiments import gpu, phase3, provenance, runner, scheduler, settings
from ipt_experiments.training import _atomic_json, sha256
from scripts import phase3_reports as reports


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def inventory(index):
    return next(x for x in scheduler.gpu_inventory() if x["index"] == index)


def reserve(job, minimum):
    peaks = job["peaks"]
    peak = max(peaks[p]["peak_reserved_mib"] for p in ("training", "validation", "inference"))
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("Missing CUDA peak")
    return max(minimum, math.ceil(peak * 1.25) + 1024)


def profile(folder, paths, device):
    data = phase3.read(folder / "profile.json")
    if (
        data["revision"] != provenance.revision()
        or data["config_sha256"] != sha256(Path(os.environ["MTRC_IPT_CONFIG"]))
        or data["device"] != gpu.describe(gpu.resolve(device))
        or set(data["jobs"]) != set(phase3.MATRIX)
        or data["fixture_weights"]
        or Path(data["source_root"]) != paths.results_root
        or data["smoke_sha256"] != sha256(folder / "smoke.toml")
    ):
        raise ValueError("Repeat production-smoke with the active configuration, real sources and GPU")
    cfg = settings.load_experiment_config()
    for key, job in data["jobs"].items():
        job["calibrated_min_mib"] = scheduler.minimum_memory(cfg, cfg["experiments"][key])
    return data


def check_progress(root, key, previous, now, job, budget):
    status = root / "status.json"
    state = phase3.read(status) if status.exists() else {}
    stage = state.get("stage")
    if key == phase3.WB and stage == "training":
        stage = "stage1"
    step = state.get("global_step", 0)
    old = previous.get(key, {})
    same = old.get("stage") == stage and now > old.get("at", now)
    speed = (step - old["step"]) / (now - old["at"]) if same else 0
    stages = job["training"]["stages"]
    baseline = stages.get(stage, {}).get("steps_per_second", 0)
    peak = max(speed, old["peak"] if same else baseline)
    previous[key] = dict(stage=stage, at=now, step=step, peak=peak)
    healthy = state.get("state") == "running" and baseline > 0 and speed >= 0.65 * peak
    history = root / "epochs.csv"
    epochs = reports.rows(history) if history.exists() else []
    seconds = [float(r["epoch_seconds"]) for r in epochs if r.get("epoch_seconds")]
    eta = max(budget - len(seconds), 0) * sum(seconds) / len(seconds) if seconds else None
    return dict(
        stage=stage,
        step=step,
        completed_epochs=len(seconds),
        train_eta_seconds=eta,
        evaluation=state.get("evaluation_state"),
        target=state.get("target"),
        steps_per_second=speed,
        healthy=healthy,
    )


def admit(card, free_required, active, limit, streak):
    if active >= limit or card["memory_total_mib"] - card["memory_used_mib"] < free_required:
        return False
    return active < 2 or (streak >= 2 and card["utilization_percent"] < 80)


def start(paths, key, exp, device):
    root = paths.run(exp)
    with (root / "scheduler.log").open("a") as log:
        cmd = [
            settings.interpreter(exp["model"]),
            "-Bu",
            "-m",
            "ipt_experiments.cli",
            "run",
            "--experiment",
            key,
            "--run-id",
            paths.run_id,
            "--gpu",
            device,
            "--with-evaluation",
        ]
        print(time.strftime("%FT%T"), cmd, file=log, flush=True)
        return subprocess.Popen(
            cmd,
            cwd=settings.WORKSPACE_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, MTRC_IPT_PROFILE=paths.profile),
        )


def queue(paths, data, device, limit, interval, probe=False):
    cfg = settings.load_experiment_config()
    if bool(cfg.get("verification_only")) != probe:
        raise ValueError("Probe must use isolated smoke paths")
    keys = phase3.ORDER[:2] if probe else phase3.ORDER
    exps = {k: runner.prepare(k, paths) for k in keys}
    jobs = data["jobs"]
    reservations = {
        k: reserve(jobs[k], max(jobs[k].get("calibrated_min_mib", 0), scheduler.minimum_memory(cfg, exp)))
        for k, exp in exps.items()
    }
    index = data["device"]["physical_gpu"]
    folder = paths.results_root / "phase3" / paths.run_id
    folder.mkdir(parents=True, exist_ok=True)
    pending, active, codes, errors, previous = [], {}, {}, {}, {}
    streak = 0
    max_active = 0
    with exclusive(folder.parent / f"gpu-{index}.lock"):
        for key, exp in exps.items():
            root = paths.run(exp)
            with exclusive(root / ".job.lock"):
                try:
                    if (root / "status.json").exists() and reports.completed(paths, key, exp, probe):
                        codes[key] = 0
                        print("SKIP completed", key, flush=True)
                    else:
                        pending.append(key)
                except Exception as exc:
                    codes[key] = 1
                    errors[key] = repr(exc)
        while pending or active:
            for key, proc in list(active.items()):
                if proc.poll() is not None:
                    codes[key] = proc.returncode
                    del active[key]
                    streak = 0
            card = inventory(index)
            now = time.monotonic()
            progress = {}
            for key in active:
                try:
                    progress[key] = check_progress(
                        paths.run(exps[key]), key, previous, now, jobs[key], 2 if probe else 20
                    )
                except (OSError, ValueError, KeyError) as exc:
                    progress[key] = dict(healthy=False, monitor_error=str(exc))
            healthy = (
                len(progress) >= 2
                and card["utilization_percent"] < 80
                and all(p["healthy"] for p in progress.values())
            )
            streak = streak + 1 if healthy else 0
            while pending and len(active) < limit:
                key = pending[0]
                need = sum(reservations[k] for k in [*active, key])
                if not admit(card, need, len(active), limit, streak):
                    if not active or probe:
                        codes[key] = 1
                        errors[key] = f"Insufficient safe free memory for {need} MiB"
                        pending.pop(0)
                        continue
                    break
                pending.pop(0)
                try:
                    active[key] = start(paths, key, exps[key], device)
                except (OSError, ValueError) as exc:
                    errors[key] = repr(exc)
                    codes[key] = 1
                streak = 0
            max_active = max(max_active, len(active))
            sample = dict(
                time=time.time(),
                run_id=paths.run_id,
                card=card,
                reservations_mib=reservations,
                active={k: p.pid for k, p in active.items()},
                pending=pending,
                progress=progress,
                exit_codes=codes,
                errors=errors,
                healthy_intervals=streak,
                max_active=max_active,
            )
            _atomic_json(folder / "queue.json", sample)
            with (folder / "monitor.jsonl").open("a") as trace:
                print(json.dumps(sample), file=trace)
            print(json.dumps(sample), flush=True)
            if active:
                time.sleep(interval)
    if any(codes.values()) or set(codes) != set(keys) or (probe and max_active != 2):
        raise RuntimeError(f"Review {folder}/queue.json and individual scheduler.log files")
    if probe:
        from scripts.phase3_smoke import inspect_job

        return {k: inspect_job(paths, k) for k in keys}
    return reports.generate(paths)


def probe(folder, paths, device):
    from scripts.phase3_smoke import activate

    data = profile(folder, paths, device)
    isolated = activate(folder).bind("block_v1", f"probe-{time.time_ns()}")
    result = queue(isolated, data, device, 2, 3, probe=True)
    _atomic_json(
        folder / "probe.json",
        dict(profile_sha256=sha256(folder / "profile.json"), run_id=isolated.run_id, jobs=result),
    )
    print("PASS: isolated two-process probe", folder / "probe.json")


def launch(folder, paths, device, limit, interval):
    data = profile(folder, paths, device)
    if limit > 1:
        check = phase3.read(folder / "probe.json")
        if check["profile_sha256"] != sha256(folder / "profile.json") or set(check["jobs"]) != set(
            phase3.ORDER[:2]
        ):
            raise ValueError("Repeat the two-process probe")
        for k, parallel in check["jobs"].items():
            for phase, peak in parallel["peaks"].items():
                solo = data["jobs"][k]["peaks"][phase]
                if peak["peak_reserved_mib"] > solo["peak_reserved_mib"]:
                    data["jobs"][k]["peaks"][phase] = peak
    return queue(paths, data, device, limit, interval)
