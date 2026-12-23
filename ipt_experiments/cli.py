from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from .evaluation import evaluate_experiment, evaluate_severities
from .runner import prepare
from .scheduler import dry_run, launch_all, monitor, run_job
from .settings import load_experiment_config, load_paths
from .tables import evaluate_table_ix, generate_tables, write_measured_evaluation_index


def _smoke(gpu: str | None = None, components: list[str] | None = None) -> None:
    import torch
    import torch.nn.functional as F

    from models.stage3_trcm import neighbor_slots, point_sample_taps, unfold_taps

    from .models import (
        build_model,
        build_wbtsn_stage2,
        image_output,
    )
    from .training import _loss_baseline

    from .gpu import resolve, describe

    device = resolve(gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(describe(device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA smoke requested but not available: {device}")
    print(f"Smoke device: {device}")

    taps = torch.randn(2, 1, 5, 9, 11, device=device, requires_grad=True)
    sparse = point_sample_taps(taps, 3)
    dense = unfold_taps(taps, 3)
    neighbor_indices, _, _ = neighbor_slots(5, 3)
    sparse_neighbors = sparse.index_select(-1, torch.tensor(neighbor_indices, device=device))
    dense_neighbors = dense.index_select(-1, torch.tensor(neighbor_indices, device=device))
    center_indices = torch.tensor((4, 13, 22, 31), device=device)
    torch.testing.assert_close(
        sparse_neighbors.index_select(-1, center_indices), dense_neighbors.index_select(-1, center_indices)
    )
    sparse.sum().backward()
    if taps.grad is None or not torch.isfinite(taps.grad).all():
        raise AssertionError("TRCM point-sampling backward failed")
    print("TRCM 1x1 point sampling and gradients: OK")

    experiments = {
        e["model"]: e
        for e in load_experiment_config()["experiments"].values()
        if not e.get("phase2_id") and not e.get("phase3_id")
    }
    cases = [
        ("bpcnet", "BPCNet", (1, 1, 128, 128), (1, 1, 128, 128)),
        ("wbtsn", "WBTSN Stage I", (1, 1, 128, 128), (1, 1, 128, 128)),
        ("edvr", "EDVR", (1, 5, 1, 128, 128), (1, 1, 128, 128)),
        ("basicvsrpp", "BasicVSR++", (1, 5, 1, 256, 256), (1, 1, 256, 256)),
    ]
    selected = set(components or ("bpcnet", "wbtsn", "wbtsn_stage2", "edvr", "basicvsrpp"))
    for component, label, input_shape, output_shape in cases:
        if component not in selected:
            continue
        model = build_model(component, experiments[component], 5).to(device).train()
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
        if inputs.grad is None or not torch.isfinite(inputs.grad).all():
            raise FloatingPointError(f"{label} gradient")
        if component in ("edvr", "basicvsrpp"):
            net = model.model
            if component == "edvr":
                layers = (net.predeblur.conv_first, net.pcd_align.cas_dcnpack, net.conv_last)
            else:
                layers = (net.spynet, *net.deform_align.values(), net.conv_last)
            for layer in layers:
                grads = [p.grad for p in layer.parameters() if p.grad is not None]
                if (
                    not grads
                    or not all(torch.isfinite(g).all() for g in grads)
                    or not any(g.any() for g in grads)
                ):
                    raise FloatingPointError(f"Missing or invalid gradient: {type(layer)}")
            with torch.inference_mode():
                model.eval()
                full = model(torch.rand(1, 5, 1, 512, 640, device=device))
                if full.shape != (1, 1, 512, 640) or not torch.isfinite(full).all():
                    raise ValueError(f"{label} 512x640 inference")
                print(
                    label,
                    experiments[component]["variant"],
                    "512x640 OK",
                    sum(p.numel() for p in model.parameters()),
                )
        del model, inputs, target, output, loss, raw_output
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{label} forward/backward: OK")

    if "wbtsn_stage2" in selected:
        generator, discriminator = build_wbtsn_stage2(experiments["wbtsn"])
        generator, discriminator = generator.to(device), discriminator.to(device)
        source = torch.rand((1, 1, 64, 64), device=device)
        generated = generator(source, source)
        if generated.shape != source.shape or not torch.isfinite(discriminator(generated)).all():
            raise AssertionError("WBTSN Stage II smoke failed")
        print("WBTSN Stage II forward: OK")
    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"GPU peak allocated: {torch.cuda.max_memory_allocated(device) // (1024 * 1024)} MiB")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mtrc-ipt")
    parser.add_argument("--profile", choices=("local", "server"))
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "plan",
        "dry-run",
        "launch",
        "run",
        "finetune",
        "evaluate",
        "evaluate-severities",
        "score",
        "infer",
        "manifest",
        "tables",
        "table-ix",
        "monitor",
        "status",
        "smoke",
        "results-index",
    ):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--run-id",
            required=name == "finetune",
            default=None if name in ("status", "monitor") else "default",
        )
        if name in ("plan", "dry-run", "launch"):
            sub.add_argument("--experiments", nargs="+")
            sub.add_argument("--datasets", nargs="+", choices=("general", "block_v1"))
            sub.add_argument("--strict", action="store_true")
        if name in ("run", "evaluate", "evaluate-severities", "score", "infer"):
            sub.add_argument("--experiment", required=True)
            sub.add_argument("--dataset", choices=("general", "block_v1"))
        if name in ("evaluate", "score", "infer", "manifest"):
            sub.add_argument(
                "--target",
                "--severity",
                choices=("general", "Q06", "Q12", "Q18", "Q30", "real_ir"),
                required=True,
            )
        if name in ("run", "launch", "evaluate", "evaluate-severities", "score", "infer", "smoke"):
            sub.add_argument("--gpu", default="auto")
        if name == "finetune":
            sub.add_argument("--experiment", required=True)
            sub.add_argument("--from-general-run", required=True)
            sub.add_argument("--epochs", type=int, required=True)
            sub.add_argument("--epochs-stage2", type=int)
            sub.add_argument("--gpu", default="auto")
        if name in ("run", "finetune"):
            sub.add_argument("--with-evaluation", action="store_true")
        if name in ("status", "monitor"):
            sub.add_argument("--experiment")
        if name == "smoke":
            sub.add_argument(
                "--components", nargs="+", choices=("bpcnet", "wbtsn", "wbtsn_stage2", "edvr", "basicvsrpp")
            )
        if name in ("tables", "table-ix"):
            sub.add_argument("--adaptation", choices=("none", "block_v1_finetune"), default="none")
        if name == "table-ix":
            sub.add_argument("--manifest", required=True, type=Path)
            sub.add_argument("--method", action="append", required=True, metavar="NAME=CSV")

    args = parser.parse_args(argv)
    try:
        dataset = getattr(args, "dataset", None)
        if not dataset and args.command in ("run", "evaluate", "evaluate-severities", "score", "infer"):
            dataset = load_experiment_config()["experiments"][args.experiment]["training_dataset"]
        paths = load_paths(args.profile).bind(dataset or "block_v1", args.run_id or "default")
        action = args.command
        if action in ("plan", "dry-run"):
            dry_run(paths, args.strict, args.experiments, args.datasets)
        elif action == "launch":
            return launch_all(paths, args.strict, args.experiments, args.datasets, args.gpu)
        elif action == "smoke":
            _smoke(None if args.gpu == "auto" else args.gpu, args.components)
        elif action == "run":
            run_job(args.experiment, paths, args.gpu, args.with_evaluation)
        elif action == "finetune":
            options = dict(
                from_general_run=args.from_general_run, epochs=args.epochs, epochs_stage2=args.epochs_stage2
            )
            run_job(args.experiment, paths, args.gpu, args.with_evaluation, finetune=options)
        elif action == "manifest":
            from .evaluation import write_csv
            from .manifest import digest, test_manifest

            rows = test_manifest(paths, args.target)
            out = paths.results_root / "manifests" / args.target / (digest(rows) + ".csv")
            out.parent.mkdir(parents=True, exist_ok=True)
            write_csv(out, rows)
            print(len(rows), out)
        elif action in ("evaluate", "infer", "score", "evaluate-severities"):
            exp = prepare(args.experiment, paths, evaluation=True)
            if action == "evaluate-severities":
                print(evaluate_severities(args.experiment, exp, paths, args.gpu))
            else:
                print(evaluate_experiment(args.experiment, exp, paths, args.target, args.gpu, action))
        elif action in ("status", "monitor"):
            monitor(paths, args.experiment, args.run_id)
        elif action == "results-index":
            print(write_measured_evaluation_index(paths))
        elif action == "tables":
            print(generate_tables(paths, args.adaptation))
        elif action == "table-ix":
            methods = {}
            for entry in args.method:
                key, path = entry.split("=", 1)
                if key in methods:
                    raise ValueError(f"Duplicate method {key}")
                methods[key] = Path(path)
            print(evaluate_table_ix(paths, args.manifest, methods, adaptation=args.adaptation))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
