"""Standalone Exp16 matched-control entry point (Block-v1 H0, four arms)."""

import argparse
import csv
import fcntl
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments import exp16_matched as ex, gpu  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("preflight", "local-smoke", "production-smoke", "train", "resume"))
    ap.add_argument("--experiment", required=True, choices=tuple(ex.SPECS))
    ap.add_argument("--archive", type=Path, default=ex.ARCHIVE)
    ap.add_argument("--run", type=Path, help="Isolated run directory")
    ap.add_argument("--gpu", type=int, default=0, help="Physical index")
    ap.add_argument("--block", type=Path, help="Local smoke only")
    ap.add_argument("--weights", type=Path, help="Local smoke only")
    args = ap.parse_args()
    local = args.action == "local-smoke"
    smoke = "local" if local else "production" if args.action == "production-smoke" else None
    if local:
        if not args.weights or not args.block:
            ap.error("local-smoke requires --weights and --block")
        block = args.block.resolve()
        s1 = args.weights.resolve() / "stage1_model.pt"
        h0 = args.weights.resolve() / "stage3_init.pt"
        proof = {}
    else:
        if args.block or args.weights:
            ap.error("Formal paths must come from the Exp07 archive")
        block, s1, h0, proof = ex.preflight(args.archive.resolve())
        print(json.dumps(proof, indent=2), flush=True)
        if args.action == "preflight":
            return
    if not args.run:
        ap.error("Specify --run")
    root = args.run.resolve()
    for path in (block, args.archive.resolve(), s1.parent, h0.parent):
        ex.require(not root.is_relative_to(path), "Run must be outside original assets")
    device = gpu.resolve(args.gpu)
    torch.cuda.set_device(device)
    ex.require(gpu.describe(device)["bf16"], "Expected native BF16")
    if args.action not in ("resume",):
        root.mkdir(parents=True, exist_ok=False)
    else:
        ex.require(ex.read(root / "config_snapshot.json")["experiment_id"] == args.experiment, "Wrong run")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if smoke:
            ex.smoke_data(block, root / "fixture", local)
            block = root / "fixture"
        cfg, snapshot = ex.configuration(root, block, s1, h0, proof, args.experiment, smoke)
        if args.action == "resume":
            ex.check_snapshot(root, cfg, snapshot)
        chosen = ex.train(root, cfg, snapshot, args.gpu, resume=args.action == "resume")
        ex._atomic_json(root / "selected.json", chosen)
        print(json.dumps(chosen), flush=True)
        if smoke:
            reload_check = ex.verify_best_reload(root, snapshot, device)
            with (root / "epochs.csv").open() as f:
                hist = list(csv.DictReader(f))
            summary = {
                "experiment_id": args.experiment,
                "run": str(root),
                "smoke": smoke,
                "verification_only": True,
                "selected": chosen,
                "loss_name": snapshot["loss_name"],
                "epochs": len(hist),
                "updates_per_epoch": [
                    len(ex.read(root / "telemetry" / f"e{i:04}.json")["trcm_step_grad_l2"])
                    for i in range(1, len(hist) + 1)
                ],
                "total_optimizer_updates": int(hist[-1]["global_step"]),
                "best_reload": reload_check,
                "all_checks_passed": True,
            }
            ex._atomic_json(root / "smoke_summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
