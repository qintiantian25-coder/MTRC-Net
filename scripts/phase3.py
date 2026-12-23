"""Isolated control plane for Exp11–14. No implicit training or legacy queue."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments import gpu, manifest, phase3, runner, scheduler, settings  # noqa: E402
from ipt_experiments.data import _read_gray  # noqa: E402
from scripts import phase3_queue, phase3_reports, phase3_smoke  # noqa: E402


def check_data(paths):
    root = paths.dataset_root
    manifest.check_training(paths, runner.prepare(phase3.BASIC, paths))
    tests = {}
    for split, count in (("train", 1057), ("val", 316)):
        listing = manifest.build(
            root / f"{split}_blur", root / f"{split}_sharp", root / f"{split}_mask", split, count
        )
        print(
            split,
            len(listing),
            manifest.digest(listing),
            "with flash",
            sum(bool(r["flash_path"]) for r in listing),
        )
    centers = set()
    for q in manifest.SEVERITIES:
        listing = manifest.test_manifest(paths, q)
        if len(listing) != 461 or any(_read_gray(Path(r["gt_path"])).shape != (512, 640) for r in listing):
            raise ValueError(f"Invalid Block-v1 shape or count: {q}")
        centers.add(manifest.digest(manifest.ids(listing)))
        tests[q] = manifest.digest(listing)
        print(q, len(listing), tests[q])
    if len(centers) != 1:
        raise ValueError("Different center IDs")
    print("Shared test IDs", centers.pop())
    return tests


def preflight(paths, device):
    plans = scheduler.dry_run(paths, strict=True, ids=phase3.ORDER)
    if len(plans) != 4 or any(p["epochs"] != 20 or tuple(p["targets"]) != manifest.SEVERITIES for p in plans):
        raise ValueError("Unexpected Phase 3 matrix")
    print(gpu.describe(gpu.resolve(device)))
    tests = check_data(paths)
    for key in phase3.ORDER:
        exp = runner.prepare(key, paths)
        print(key, phase3.verify_source(exp))
        for q in manifest.SEVERITIES:
            source = phase3_reports.baseline(paths.results_root, exp, q, False)
            print("General baseline", source["path"])
            if (
                source["protocol"] != phase3_reports.PROTOCOL
                or manifest.digest(phase3_reports.rows(source["manifest"])) != tests[q]
            ):
                print("WARNING: baseline differs; no comparable gain expected", key, q)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "check-data", "smoke", "probe", "launch", "monitor", "tables"):
        cmd = commands.add_parser(name)
        if name in ("preflight", "launch", "monitor", "tables"):
            cmd.add_argument("--run-id", required=True)
        if name in ("preflight", "smoke", "probe", "launch"):
            cmd.add_argument("--gpu", default="cuda:0")
        if name in ("smoke", "probe", "launch"):
            cmd.add_argument("--folder", type=Path, required=True)
        if name == "smoke":
            cmd.add_argument("--fixture-weights", action="store_true")
        if name == "launch":
            cmd.add_argument("--max-parallel", type=int, choices=range(1, 5), default=4)
            cmd.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    os.environ["MTRC_IPT_PHASE3"] = "1"
    if "MTRC_IPT_CONFIG" not in os.environ or os.getenv("MTRC_IPT_TEST_INTERRUPT"):
        raise ValueError("Set the calibrated Phase 2 MTRC_IPT_CONFIG and remove test interrupt flags")
    if settings.load_experiment_config().get("verification_only"):
        raise ValueError("Start from the calibrated Phase 2 production configuration")
    paths = settings.load_paths().bind("block_v1", getattr(args, "run_id", "precheck"))
    if hasattr(args, "folder"):
        args.folder = args.folder.resolve()
    if args.command == "check-data":
        check_data(paths)
    elif args.command == "preflight":
        preflight(paths, args.gpu)
    elif args.command == "smoke":
        phase3_smoke.run(args.folder, paths, args.gpu, args.fixture_weights)
    elif args.command == "probe":
        phase3_queue.probe(args.folder, paths, args.gpu)
    elif args.command == "launch":
        if args.poll_seconds < 10:
            parser.error("--poll-seconds must be >= 10")
        phase3_queue.launch(args.folder, paths, args.gpu, args.max_parallel, args.poll_seconds)
    elif args.command == "monitor":
        print((paths.results_root / "phase3" / paths.run_id / "queue.json").read_text())
        scheduler.monitor(paths, None, paths.run_id)
    elif args.command == "tables":
        phase3_reports.generate(paths)


if __name__ == "__main__":
    main()
