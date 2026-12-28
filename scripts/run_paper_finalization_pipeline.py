#!/usr/bin/env python3
"""Persistent sequential driver for all authorized paper-finalization stages."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
PY = Path("/root/Qtt/MTRC-IPT-Experiments/.venv-ipt/bin/python")
GEN_SMOKE = "smoke-general-20261226T024857Z"
GEN_RUN = "general-auxq-20261226T024857Z"
STAMP = "20261226T024857Z"
CONTROL_ORDER = [
    ("exp16_learned_direct", "direct"),
    ("exp16_point_sampling_1x1", "point"),
    ("exp16_without_explicit_differences", "nodiff"),
    ("exp16_zero_flow_sampling", "zeroflow"),
]
SHARED_ERROR = ("Manifest", "manifest", "SHA256", "hash mismatch", "frozen", "identity",
                "data_", "protocol", "redirected", "Changed weights")


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with (PF / "pipeline.log").open("a") as f:
        f.write(line + "\n")


def run_task(name, cmd, deps, success_check):
    status_path = PF / "task_status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    if name in statuses and statuses[name]["state"] in ("success", "failed", "skipped"):
        log(f"SKIP {name} state={statuses[name]['state']}")
        return statuses[name]["state"]
    for dep in deps:
        if not statuses.get(dep, {}).get("state") == "success":
            statuses[name] = dict(state="skipped", reason=f"dependency {dep} not successful",
                                  time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            status_path.write_text(json.dumps(statuses, indent=2) + "\n")
            log(f"SKIP {name} (dependency {dep})")
            return "skipped"
    PF.mkdir(parents=True, exist_ok=True)
    log_path = PF / "logs" / f"{name}.log"
    log(f"START {name}")
    start = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WS)
    env["MKL_THREADING_LAYER"] = "GNU"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with log_path.open("a") as stream:
        code = subprocess.run([str(c) for c in cmd], cwd=WS, env=env,
                              stdout=stream, stderr=subprocess.STDOUT).returncode
    ok = (code == 0 and success_check())
    tail = ""
    try:
        lines = log_path.read_text(errors="replace").splitlines()
        tail = "\n".join(lines[-40:])
    except Exception:
        pass
    state = "success" if ok else "failed"
    statuses[name] = dict(state=state, exit_code=code, seconds=time.time() - start,
                          time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          log=str(log_path), tail=tail[-4000:])
    statuses[name].update({"tail": tail[-4000:]})
    status_path.write_text(json.dumps(statuses, indent=2) + "\n")
    log(f"END {name} state={state} code={code} seconds={time.time()-start:.1f}")
    if not ok:
        shared = any(k in tail for k in SHARED_ERROR)
        statuses[name]["shared_error_suspected"] = shared
        status_path.write_text(json.dumps(statuses, indent=2) + "\n")
        if shared:
            log(f"SHARED_ERROR_SUSPECTED {name}; stopping all subsequent tasks")
            # Mark remaining as blocked by shared error.
            statuses.setdefault("_stopped_shared_error", {"task": name})
            status_path.write_text(json.dumps(statuses, indent=2) + "\n")
            return "failed"
    return state


def main():
    PF.mkdir(parents=True, exist_ok=True)
    (PF / "logs").mkdir(exist_ok=True)
    status_path = PF / "task_status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    if "_stopped_shared_error" in statuses:
        log("Pipeline previously stopped for shared error; refusing to continue automatically")
        return 2
    tasks = []
    tasks.append(("general_auxq", [
        PY, "-u", "scripts/general_aux_q.py", "run",
        "--run-id", GEN_RUN, "--smoke-id", GEN_SMOKE, "--gpu", "0"],
        [], lambda: (PF / "general_aux_q/runs" / GEN_RUN / "status.json").exists()
        and json.loads((PF / "general_aux_q/runs" / GEN_RUN / "status.json").read_text()).get("state") == "completed"))
    for arm, short in CONTROL_ORDER:
        run_dir = PF / "controls" / f"{arm}-{STAMP}"
        eval_dir = PF / "control_eval" / arm / "Q30"
        tasks.append((f"control_{short}_train", [
            PY, "-u", "scripts/exp16_matched.py", "train", "--experiment", arm,
            "--run", run_dir, "--gpu", "0"], [],
            lambda arm=arm, run_dir=run_dir: (run_dir / "selected.json").is_file()
            and (run_dir / "model_stage2/model_best_blockv1_trc.pt").is_file()))
        tasks.append((f"control_{short}_eval", [
            PY, "-u", "scripts/evaluate_control.py", "--arm", arm, "--run", run_dir,
            "--out", eval_dir, "--gpu", "0"], [f"control_{short}_train"],
            lambda eval_dir=eval_dir: (eval_dir / "summary.json").is_file()))
    tasks.append(("external_eval", [
        PY, "-u", "scripts/external_eval.py", "--spec", "all", "--gpu", "0"], [],
        lambda: all((PF / "external_eval" / spec / "summary.json").is_file()
                    for spec in ("bpcnet_general", "wbtsn_general", "edvr_general",
                                 "basicvsrpp_general", "bpcnet_block", "wbtsn_block",
                                 "edvr_block", "basicvsrpp_block"))))
    tasks.append(("complexity_pair", [
        PY, "-u", "scripts/run_complexity_pair.py", "--gpu", "0"], [],
        lambda: (PF / "complexity/complexity_pair.json").is_file()))
    tasks.append(("aligned_fusion", [
        PY, "-u", "scripts/run_aligned_fusion.py"], [],
        lambda: (PF / "aligned_fusion/summary.json").is_file()))
    tasks.append(("observation", [
        PY, "-u", "scripts/run_observation.py"], [],
        lambda: (PF / "observation/summary.json").is_file()))
    tasks.append(("ibpd", [
        PY, "-u", "scripts/run_ibpd_eval.py"], [],
        lambda: (PF / "ibpd/summary.json").is_file()))
    tasks.append(("build_report", [
        PY, "-u", "scripts/build_final_report.py"], [],
        lambda: (PF / "PAPER_FINALIZATION_EXECUTION_REPORT.md").is_file()))
    for name, cmd, deps, check in tasks:
        status = run_task(name, cmd, deps, check)
        if status == "failed":
            st = json.loads(status_path.read_text())
            if st.get("_stopped_shared_error"):
                log("PIPELINE_STOPPED_SHARED_ERROR")
                return 2
            # Continue independent tasks as authorized; dependent tasks skip via deps.
    log("PIPELINE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
