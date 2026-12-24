"""Standalone Exp15 entry point. No registration in the legacy matrices."""

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments import exp15 as ex, gpu  # noqa: E402
from ipt_experiments.exp15_evaluation import evaluate  # noqa: E402

RESULTS = Path("/root/Qtt/MTRC-IPT-Results")
ARCHIVE = RESULTS / "runs" / ex.FULL / "trcm/block_v1/full" / ex.ARCHIVE_RUN


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=("preflight", "local-smoke", "production-smoke", "train", "resume", "evaluate")
    )
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--run", type=Path, help="Isolated Exp15 directory")
    ap.add_argument("--gpu", type=int, default=0, help="Physical index")
    ap.add_argument("--report", default="evaluation")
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
    if not args.run or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.report):
        ap.error("Specify --run and a valid report name")
    root = args.run.resolve()
    for path in (block, args.archive.resolve(), s1.parent, h0.parent):
        ex.require(not root.is_relative_to(path), "Run must be outside original assets")
    device = gpu.resolve(args.gpu)
    torch.cuda.set_device(device)
    ex.require(gpu.describe(device)["bf16"], "Expected native BF16")
    if args.action not in ("resume", "evaluate"):
        root.mkdir(parents=True, exist_ok=False)
    else:
        ex.require(ex.read(root / "config_snapshot.json")["experiment_id"] == ex.EXPERIMENT, "Wrong run")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if smoke:
            ex.smoke_data(block, root / "fixture", local)
            block = root / "fixture"
        cfg, snapshot = ex.configuration(root, block, s1, h0, proof, smoke)
        if args.action == "evaluate":
            ex.check_snapshot(root, cfg, snapshot)
            chosen = ex.complete(root, snapshot, proof["initial"])
            ex.require(chosen == ex.read(root / "selected.json"), "Changed selection")
        else:
            chosen = ex.train(root, cfg, snapshot, args.gpu, resume=args.action == "resume")
            ex._atomic_json(root / "selected.json", chosen)
        print(json.dumps(chosen), flush=True)
        if smoke or args.action == "evaluate":
            out = root / args.report
            evaluate(root, out, block, proof, chosen, device, smoke)
            print(out / "completed.json")


if __name__ == "__main__":
    main()
