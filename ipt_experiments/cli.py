from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from .evaluation import evaluate_experiment, evaluate_severities
from .runner import run_experiment
from .scheduler import build_plan, dry_run, launch_all
from .settings import load_experiment_config, load_paths
from .tables import evaluate_table_ix, write_measured_evaluation_index


def _smoke(gpu: str | None = None, components: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F

    from models.stage3_trcm import neighbor_slots, point_sample_taps, unfold_taps
    from .models import (
        build_basicvsrpp,
        build_bpcnet,
        build_edvr,
        build_wbtsn_stage1,
        build_wbtsn_stage2,
        image_output,
    )
    from .training import _loss_baseline

    device_name = gpu or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA smoke requested but not available: {device}")
    print(f"Smoke device: {device}")

    taps = torch.randn(2, 1, 5, 9, 11, device=device, requires_grad=True)
    sparse = point_sample_taps(taps, 3)
    dense = unfold_taps(taps, 3)
    neighbor_indices, _, _ = neighbor_slots(5, 3)
    sparse_neighbors = sparse.index_select(
        -1, torch.tensor(neighbor_indices, device=device)
    )
    dense_neighbors = dense.index_select(
        -1, torch.tensor(neighbor_indices, device=device)
    )
    center_indices = torch.tensor((4, 13, 22, 31), device=device)
    torch.testing.assert_close(sparse_neighbors.index_select(-1, center_indices),
                               dense_neighbors.index_select(-1, center_indices))
    sparse.sum().backward()
    if taps.grad is None or not torch.isfinite(taps.grad).all():
        raise AssertionError("TRCM point-sampling backward failed")
    print("TRCM 1x1 point sampling and gradients: OK")

    cases = [
        ("bpcnet", "BPCNet", build_bpcnet, (1, 1, 128, 128), (1, 1, 128, 128)),
        ("wbtsn", "WBTSN Stage I", build_wbtsn_stage1, (1, 1, 128, 128), (1, 1, 128, 128)),
        ("edvr", "EDVR", lambda: build_edvr(5, 32, 5, 10, 4), (1, 5, 1, 128, 128), (1, 1, 128, 128)),
        ("basicvsrpp", "BasicVSR++", lambda: build_basicvsrpp(5, 32, 7), (1, 5, 1, 256, 256), (1, 1, 256, 256)),
    ]
    selected = set(components or ("bpcnet", "wbtsn", "wbtsn_stage2", "edvr", "basicvsrpp"))
    for component, label, factory, input_shape, output_shape in cases:
        if component not in selected:
            continue
        model = factory().to(device).train()
        inputs = torch.rand(input_shape, device=device, requires_grad=True)
        target = torch.rand(output_shape, device=device)
        raw_output = model(inputs)
        output = image_output(raw_output)
        if output.shape != target.shape:
            raise AssertionError(f"{label} shape mismatch: {tuple(output.shape)} != {tuple(target.shape)}")
        if label == "BPCNet":
            loss = _loss_baseline(raw_output, target, "bpcnet", device)
        elif label == "WBTSN Stage I":
            loss = _loss_baseline(raw_output, target, "wbtsn", device)
        else:
            loss = F.l1_loss(output, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{label} smoke loss is not finite")
        loss.backward()
        del model, inputs, target, output, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{label} forward/backward: OK")

    if "wbtsn_stage2" in selected:
        generator, discriminator = build_wbtsn_stage2()
        generator, discriminator = generator.to(device), discriminator.to(device)
        source = torch.rand((1, 1, 64, 64), device=device)
        generated = generator(source, source)
        if generated.shape != source.shape or not torch.isfinite(discriminator(generated)).all():
            raise AssertionError("WBTSN Stage II smoke failed")
        print("WBTSN Stage II forward: OK")
    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"GPU peak allocated: {torch.cuda.max_memory_allocated(device) // (1024 * 1024)} MiB")


def _status(paths, experiment_id: str | None = None) -> None:
    roots = [paths.results_root / experiment_id] if experiment_id else [
        paths.results_root / key for key in load_experiment_config()["experiments"]
    ]
    found = False
    for root in roots:
        status_path = root / "status.json"
        if not status_path.is_file():
            print(f"{root.name}: NOT_STARTED")
            continue
        found = True
        status = json.loads(status_path.read_text(encoding="utf-8"))
        print(
            f"{status.get('experiment_id', root.name)}: {status.get('state')} "
            f"stage={status.get('stage')} epoch={status.get('epoch')}/{status.get('total_epochs')} "
            f"loss={status.get('train_loss')} val_mae={status.get('val_mae')} "
            f"val_psnr={status.get('val_psnr')} best={status.get('best_checkpoint')} "
            f"device={status.get('device')} error={status.get('error')}"
        )
    if not found and all(not (root / "status.json").is_file() for root in roots):
        print("No experiment has started.")


def _monitor(paths) -> None:
    import csv
    import shutil
    import subprocess

    plan = build_plan(paths)
    print(f"Free disk: {shutil.disk_usage(paths.results_root.parent).free // (1024 ** 3)} GiB")
    print(f"GPUs: {plan['gpu_inventory']}")
    for experiment_id in load_experiment_config()["experiments"]:
        status_file = paths.results_root / experiment_id / "status.json"
        if not status_file.is_file():
            print(f"{experiment_id}: NOT_STARTED")
            continue
        status = json.loads(status_file.read_text(encoding="utf-8"))
        epoch_file = paths.results_root / experiment_id / "epochs.csv"
        if experiment_id == "exp02_wbtsn" and status.get("stage") == "stage2":
            epoch_file = paths.results_root / experiment_id / "stage2" / "epochs.csv"
        if epoch_file.is_file():
            with epoch_file.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                latest = rows[-1]
                durations = [float(row["epoch_seconds"]) for row in rows if row.get("epoch_seconds")]
                remaining = max(0, int(status.get("total_epochs", 0)) - int(latest["epoch"]))
                eta = remaining * (sum(durations) / len(durations)) if durations else None
                print(
                    f"{experiment_id}: {status.get('state')} epoch={latest['epoch']}/{latest['total_epochs']} "
                    f"loss={latest['train_loss']} val_mae={latest.get('val_mae')} "
                    f"val_psnr={latest.get('val_psnr')} ETA_seconds={eta} "
                    f"best={status.get('best_checkpoint')} device={status.get('device')}"
                )
                continue
        print(
            f"{experiment_id}: {status.get('state')} epoch={status.get('epoch')}/"
            f"{status.get('total_epochs')} error={status.get('error')}"
        )
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        )
        print("GPU (index, util %, used MiB, total MiB):")
        print(result.stdout.strip())
    except FileNotFoundError:
        print("nvidia-smi not installed (CPU-only host)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mtrc-ipt")
    parser.add_argument("--profile", choices=("local", "server"), default=None)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("plan", help="Print configured experiment matrix")
    dry_parser = commands.add_parser("dry-run", help="Inspect required paths and GPU resources")
    dry_parser.add_argument("--strict", action="store_true")
    smoke_parser = commands.add_parser("smoke", help="Run bounded random-tensor forward/backward checks")
    smoke_parser.add_argument("--gpu")
    smoke_parser.add_argument(
        "--components",
        nargs="+",
        choices=("bpcnet", "wbtsn", "wbtsn_stage2", "edvr", "basicvsrpp"),
    )
    run_parser = commands.add_parser("run", help="Train one configured experiment")
    run_parser.add_argument("--experiment", required=True)
    run_parser.add_argument("--gpu", default="auto")
    eval_parser = commands.add_parser("evaluate", help="Run prediction and full-precision evaluation")
    eval_parser.add_argument("--experiment", required=True)
    eval_parser.add_argument("--gpu", default=None)
    eval_parser.add_argument("--split", default="test", choices=("val", "test"))
    eval_parser.add_argument("--dataset-root", type=Path)
    eval_parser.add_argument("--severity", default="general")
    eval_parser.add_argument("--expected-samples", type=int)
    severity_parser = commands.add_parser(
        "evaluate-severities", help="Evaluate one model on the formal Q06/Q12/Q18/Q30 sets"
    )
    severity_parser.add_argument("--experiment", required=True)
    severity_parser.add_argument("--root", required=True, type=Path)
    severity_parser.add_argument("--gpu", default=None)
    severity_parser.add_argument("--severities", nargs="+", default=("Q06", "Q12", "Q18", "Q30"))
    status_parser = commands.add_parser("status", help="Show latest status for jobs")
    status_parser.add_argument("--experiment")
    monitor_parser = commands.add_parser("monitor", help="Show concise logs, ETA, disk, and GPU state")
    launch_parser = commands.add_parser("launch", help="Schedule all jobs across available GPUs")
    launch_parser.add_argument("--strict", action="store_true", default=True)
    commands.add_parser("results-index", help="Index completed measured evaluations")
    table_ix_parser = commands.add_parser(
        "table-ix", help="Aggregate measured PSNR by a sequence-motion manifest"
    )
    table_ix_parser.add_argument("--manifest", required=True, type=Path)
    table_ix_parser.add_argument("--method", action="append", required=True, metavar="NAME=CSV")
    table_ix_parser.add_argument("--baseline", default="spatial_res")

    args = parser.parse_args(argv)
    try:
        paths = load_paths(args.profile)
        if args.command == "plan":
            config = load_experiment_config()
            for experiment_id, experiment in config["experiments"].items():
                if experiment.get("enabled"):
                    print(
                        f"{experiment_id}: {experiment['name']} model={experiment['model']} "
                        f"epochs={experiment.get('epochs', experiment.get('epochs_stage1', 0))}"
                    )
            return 0
        if args.command == "dry-run":
            dry_run(paths, strict=args.strict)
            return 0
        if args.command == "smoke":
            _smoke(args.gpu, args.components)
            return 0
        if args.command == "run":
            checkpoint = run_experiment(args.experiment, paths, args.gpu)
            print(f"Training finished; best checkpoint: {checkpoint}")
            return 0
        if args.command == "evaluate":
            experiment = load_experiment_config()["experiments"][args.experiment]
            result = evaluate_experiment(
                args.experiment,
                experiment,
                paths,
                split=args.split,
                device_name=args.gpu,
                dataset_root=args.dataset_root,
                severity=args.severity,
                expected_samples=args.expected_samples,
            )
            print(json.dumps({key: str(value) for key, value in result.items()}, indent=2))
            return 0
        if args.command == "evaluate-severities":
            experiment = load_experiment_config()["experiments"][args.experiment]
            result = evaluate_severities(
                args.experiment, experiment, paths, args.root,
                severities=tuple(args.severities), device_name=args.gpu
            )
            print(json.dumps({
                severity: {key: str(path) for key, path in outputs.items()}
                for severity, outputs in result.items()
            }, indent=2))
            return 0
        if args.command == "status":
            _status(paths, args.experiment)
            return 0
        if args.command == "monitor":
            _monitor(paths)
            return 0
        if args.command == "launch":
            return launch_all(paths, strict=args.strict)
        if args.command == "results-index":
            print(write_measured_evaluation_index(paths))
            return 0
        if args.command == "table-ix":
            method_csvs = {}
            for entry in args.method:
                method, separator, csv_path = entry.partition("=")
                if not separator or not method or not csv_path:
                    raise ValueError(f"Expected --method NAME=CSV, got {entry!r}")
                if method in method_csvs:
                    raise ValueError(f"Duplicate --method {method!r}")
                method_csvs[method] = Path(csv_path)
            output = evaluate_table_ix(
                paths,
                motion_manifest=args.manifest,
                method_csvs=method_csvs,
                baseline_method=args.baseline,
            )
            print(output)
            return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
