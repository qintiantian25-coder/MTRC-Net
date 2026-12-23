"""Bounded CLI integration test. Fixture checkpoints never share the official result tree."""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import torch

from ipt_experiments import gpu, manifest, phase3, provenance, runner, settings
from ipt_experiments.data import _image_files
from ipt_experiments.models import build_model, build_wbtsn_stage2
from ipt_experiments.training import _atomic_json, _save_checkpoint, sha256
from scripts.verify_pipeline import copy_window


def fixture_weights(folder, paths):
    """Create independent, explicitly marked checkpoint fixtures, with no General training."""
    general = replace(paths, results_root=folder / "fixtures").bind("general", "fixture-general")
    hashes = {}
    torch.manual_seed(31415)
    for key, spec in phase3.MATRIX.items():
        source = spec["source_experiment"]
        exp = runner.prepare(source, general)
        root = general.run(exp)
        snapshot = root / "config_snapshot.json"
        _atomic_json(
            snapshot,
            dict(
                experiment=exp,
                experiment_id=source,
                training_dataset="general",
                adaptation="none",
                run_id=general.run_id,
                verification_only=True,
            ),
        )
        digest = sha256(snapshot)
        model = build_model(exp["model"], exp, 5)
        # Distinguish the fixture flow state from any external SPyNet initialization.
        if key == phase3.BASIC:
            with torch.no_grad():
                next(model.model.spynet.parameters()).add_(0.001)
        files = runner.weights(general, exp)[0]
        hashes[key] = []
        for i, path in enumerate(files):
            state = dict(
                epoch=0,
                experiment_config=exp,
                selection_metric=phase3.METRIC,
                config_sha256=digest,
                validation={phase3.METRIC: 0.0},
                fixture_only=True,
            )
            if not i:
                state.update(model_state_dict=model.state_dict())
            else:
                generator, disc = build_wbtsn_stage2(exp)
                state.update(
                    generator_state_dict=generator.state_dict(),
                    discriminator_state_dict=disc.state_dict(),
                    stage1_sha256=hashes[key][0],
                )
            _save_checkpoint(path, state)
            hashes[key].append(sha256(path))
            best = dict(epoch=1, value=0.0, file="best_val_blind_psnr.pt", sha256=hashes[key][-1])
            _atomic_json(
                path.parent / "selection.json",
                dict(
                    selected=best, winners={phase3.METRIC: best}, metric=phase3.METRIC, config_sha256=digest
                ),
            )
        _atomic_json(
            root / "status.json",
            dict(state="completed", sha256=dict(zip(map(str, files), hashes[key], strict=True))),
        )
        del model, state
    return hashes


def setup(folder, paths, fixture):
    folder = folder.resolve()
    base = Path(os.environ["MTRC_IPT_CONFIG"]).resolve()
    cfg = settings.load_experiment_config()
    if cfg.get("verification_only"):
        raise ValueError("Start smoke from the calibrated production file")
    protected = [paths.block_v1_root, paths.general_root, paths.severity_root]
    protected.extend(paths.results_root / d for d in ("runs", "evaluation", "tables"))
    if any(folder.is_relative_to(p.resolve()) for p in protected if p is not None):
        raise ValueError("Choose a new smoke directory outside datasets and production artifacts")
    folder.mkdir(parents=True, exist_ok=False)
    dst = folder / "block"
    for split, count in (("train", 6), ("val", 5)):
        copy_window(paths.block_v1_root, paths.block_v1_root, dst, dst, split, count)
    for target in manifest.SEVERITIES:
        copy_window(
            paths.severity_root / target, paths.block_v1_root, dst / "test_severity" / target, dst, "test", 5
        )
    steps = len(_image_files(paths.block_v1_root / "train_blur")) // 2
    sources = folder / "fixtures" if fixture else paths.results_root
    options = dict(folder=str(folder), source_root=str(sources), fixture_weights=fixture)
    if fixture:
        options["hashes"] = fixture_weights(folder, paths)

    def toml(value):
        if isinstance(value, dict):
            return "{" + ", ".join(k + " = " + toml(v) for k, v in value.items()) + "}"
        return json.dumps(value)

    header = dict(
        verification_only=True,
        verification_mode="production-smoke",
        schedule_steps=dict(bpcnet=steps * 20, wbtsn=steps * 10),
        phase3_smoke=options,
    )
    (folder / "smoke.toml").write_text(
        "".join(f"{k} = {toml(v)}\n" for k, v in header.items()) + base.read_text()
    )
    _atomic_json(
        folder / "base.json",
        dict(config_sha256=sha256(base), source_root=str(sources), fixture_weights=fixture),
    )
    return activate(folder)


def activate(folder):
    folder = folder.resolve()
    os.environ.update(
        MTRC_IPT_CONFIG=str(folder / "smoke.toml"),
        MTRC_IPT_BLOCK_V1_ROOT=str(folder / "block"),
        MTRC_IPT_SEVERITY_ROOT=str(folder / "block/test_severity"),
        MTRC_IPT_RESULTS_ROOT=str(folder / "results"),
    )
    cfg = settings.load_experiment_config()
    if not cfg.get("verification_only") or Path(cfg["phase3_smoke"]["folder"]) != folder:
        raise ValueError("Invalid isolated configuration")
    return settings.load_paths().bind("block_v1", "smoke")


def run_one(paths, key, device):
    exp = runner.prepare(key, paths)
    root = paths.run(exp)
    root.mkdir(parents=True, exist_ok=True)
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
    stages = ["stage1", "stage2"] if key == phase3.WB else ["training"]
    for stage in [*stages, None]:
        env = os.environ.copy()
        if stage:
            env["MTRC_IPT_TEST_INTERRUPT"] = stage
        with (root / "smoke.log").open("a") as stream:
            print("SMOKE", key, stage or "resume + evaluate", flush=True)
            result = subprocess.run(
                cmd, env=env, cwd=settings.WORKSPACE_ROOT, stdout=stream, stderr=subprocess.STDOUT
            )
        if not stage:
            result.check_returncode()
        elif not result.returncode or "Bounded verification interrupt" not in str(
            phase3.read(root / "status.json").get("error")
        ):
            raise RuntimeError(f"Unexpected smoke failure: {root}/smoke.log")
    return inspect_job(paths, key)


def inspect_job(paths, key):
    exp = runner.prepare(key, paths)
    root = paths.run(exp)
    status = phase3.read(root / "status.json")
    cfg = settings.load_experiment_config()
    actual = phase3.read(root / "model.json")
    if (
        status["state"] != "completed"
        or status.get("evaluation_state") != "completed"
        or status["sha256"] != runner.require_complete(paths, exp)
        or actual["patch_size"] != exp["patch_size"]
        or actual["batch_size"] != exp.get("batch_size", exp.get("batch_size_stage1"))
        or actual["workers"] != cfg["runtime"]["workers"]
        or actual["validation_workers"] != cfg["runtime"]["workers"]
        or actual["validation_centers"] != 1
        or actual["selection_metric"] != phase3.METRIC
        or actual["learning_rate"] != exp.get("learning_rate", exp.get("learning_rate_stage1"))
        or actual["schedule_steps"] != cfg["schedule_steps"].get(exp["model"])
        or actual["variant"] != exp.get("variant", "default")
    ):
        raise ValueError(f"Smoke settings mismatch: {root}")
    if key == phase3.WB:
        stage2 = phase3.read(root / "stage2_model.json")
        if (
            stage2["batch_size"] != exp["batch_size_stage2"]
            or stage2["workers"] != cfg["runtime"]["workers"]
            or stage2["stage1_sha256"] != sha256(root / "stage1/best.pt")
        ):
            raise ValueError("Wrong WBTSN Stage II settings")
    if key == phase3.BASIC and (actual["dcn_backend"] != "torchvision" or not actual["spynet_trainable"]):
        raise ValueError("Unexpected Exp14 flow or backend")
    training = phase3.training_report(root, exp)
    for stage, data in training["stages"].items():
        directory = root if stage == "training" else root / stage
        audit = phase3.read(directory / "initialization.json")
        if (
            data["actual_epochs"] != 2
            or data["optimizer_updates"] != 2
            or audit["source_sha256"] != exp["hashes"][int(stage == "stage2")]
            or data["stop_reason"] == "early_stopping"
            or (stage == "stage2" and data["discriminator_updates"] != 2 * exp["discriminator_updates"])
        ):
            raise ValueError(f"Unexpected smoke budget or initialization: {key}/{stage}")
    if exp.get("diagnostics"):
        diagnostic = phase3.read(root / "diagnostics/E001.json")
        if not 0 < diagnostic["parameter_delta_from_general_l2"] < float("inf") or diagnostic["nonfinite"]:
            raise ValueError(f"Unexpected identity diagnostic: {root}")
    if key == phase3.BASIC and not audit.get("spynet_sha256"):
        raise ValueError("Missing SPyNet import check")
    measurements = phase3.read(root / "gpu.json")
    peaks = {k: measurements[k] for k in ("training", "validation")}
    summaries = [phase3.read(Path(status["evaluations"][t])) for t in manifest.SEVERITIES]
    if (
        not all(
            s["verification_only"] and s["images"] == 1 and s["adaptation"] == "block_v1_finetune"
            for s in summaries
        )
        or len({s["ids_sha256"] for s in summaries}) != 1
        or len({manifest.digest(s["checkpoint"]) for s in summaries}) != 1
    ):
        raise ValueError("Inconsistent smoke evaluations")
    all_inference = [s["inference_gpu"]["inference"] for s in summaries]
    peaks["inference"] = max(all_inference, key=lambda x: x["peak_reserved_mib"])
    return dict(peaks=peaks, training=training, checkpoints=summaries[0]["checkpoint"])


def run(folder, paths, device, fixture):
    test = setup(folder, paths, fixture)
    results = {}
    for key in phase3.ORDER:
        results[key] = run_one(test, key, device)
    profile = dict(
        **phase3.read(folder / "base.json"),
        revision=provenance.revision(),
        smoke_sha256=sha256(folder / "smoke.toml"),
        device=gpu.describe(gpu.resolve(device)),
        jobs=results,
    )
    if fixture:
        fixture_report(test, device)
    _atomic_json(folder / "profile.json", profile)
    print("PASS: 4 isolated adaptations, 5 stage resumes, 16 evaluations", folder / "profile.json")


def fixture_report(paths, device):
    """Score the unadapted fixture on the identical test subset for the reporting integration test."""
    from ipt_experiments import evaluation, inference
    from scripts import phase3_reports as reports

    smoke = settings.load_experiment_config()["phase3_smoke"]
    if not smoke["fixture_weights"]:
        raise ValueError("Only fixture sources can be evaluated here")
    for key in phase3.MATRIX:
        exp = runner.prepare(key, paths)
        phase3.verify_source(exp)
        root = Path(exp["init_dir"])
        snapshot = phase3.read(root / "config_snapshot.json")
        weights = phase3.files(exp)
        hashes = dict(zip(map(str, weights), exp["hashes"], strict=True))
        for q in manifest.SEVERITIES:
            rows = manifest.test_manifest(paths, q)
            out = reports.location(Path(smoke["source_root"]), root, q) / "best-fixture/test/fixture"
            if (out / "summary.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            evaluation.write_csv(out / "manifest.csv", rows)
            inference.predict(
                dict(snapshot["experiment"], spynet_pretrained=None), root, weights, rows, out, device
            )
            evaluation.evaluate_predictions(
                exp["source_experiment"],
                out / "predictions",
                paths,
                severity=q,
                rows=rows,
                output_dir=out,
                raw_root=out / "float",
            )
            info = dict(
                **snapshot,
                checkpoint=hashes,
                checkpoint_sha256=exp["hashes"][-1],
                test_dataset="block_v1",
                severity=q,
                split="test",
                images=len(rows),
                ids_sha256=manifest.digest(manifest.ids(rows)),
                protocol=reports.PROTOCOL,
            )
            for field, name in (
                ("manifest", "manifest"),
                ("metrics", "per_image_metrics"),
                ("pooled", "pooled_metrics"),
            ):
                file = out / (name + ".csv")
                info[field] = str(file)
                info[field + "_sha256"] = sha256(file)
            info["values"] = {
                r["region"]: float(r["pooled_psnr"]) if int(r["pixels"]) else None
                for r in reports.rows(info["pooled"])
            }
            _atomic_json(out / "summary.json", info)
    return reports.generate(paths)
