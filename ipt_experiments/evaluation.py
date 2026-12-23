from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from evaluation import evaluate as formal_metrics

from . import manifest
from .inference import predict
from .runner import require_complete, weights
from .settings import TABLE_MATRIX_CONFIG, Paths, load_experiment_config, load_toml
from .training import _atomic_json, sha256


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read grayscale image: {path}")
    return image


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-") or "unnamed"


def dataset_namespace(dataset_root: Path) -> str:
    resolved = dataset_root.expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:10]
    return f"{_safe_name(resolved.name)}-{digest}"


def _ground_truth_blind_mask(
    mask_root: Path,
    relative: Path,
    frame_name: str,
    height: int,
    width: int,
    mask_cache: dict[str, tuple[np.ndarray | None, dict[str, list[tuple[int, int]]]]],
) -> np.ndarray:
    sequence = relative.parent.as_posix()
    if sequence == ".":
        sequence = "001"
    if sequence not in mask_cache:
        mask_dir = mask_root / sequence
        mask_cache[sequence] = (
            formal_metrics.load_blind_coords(mask_dir / "blind_pixel_coords.csv"),
            formal_metrics.load_flash_map(mask_dir / "flash_pixel_coords.csv"),
        )
    blind_coords, flash_map = mask_cache[sequence]
    points: list[tuple[int, int]] = []
    if blind_coords is not None:
        for x, y in blind_coords:
            if 0 <= x < width and 0 <= y < height:
                points.append((int(x), int(y)))
    points.extend((x, y) for x, y in flash_map.get(frame_name, []) if 0 <= x < width and 0 <= y < height)
    mask = np.zeros((height, width), dtype=bool)
    if points:
        coords = np.unique(np.asarray(points, dtype=np.int32), axis=0)
        mask[coords[:, 1], coords[:, 0]] = True
    return mask


def _psnr_from_sse(squared_error: float, count: int) -> float:
    if count == 0:
        return float("nan")
    mse = squared_error / count
    return 10.0 * math.log10(255.0**2 / max(mse, 1e-12))


def _region_masks(blind: np.ndarray) -> dict[str, np.ndarray]:
    from models.mtrc_net import blind_region_gate_np

    interior, depth, _ = blind_region_gate_np(blind.astype(np.float32))
    return {
        "full": np.ones_like(blind, dtype=bool),
        "blind": blind,
        "interior": interior,
        "depth_2_4": blind & (depth >= 2) & (depth < 4),
        "depth_4_6": blind & (depth >= 4) & (depth < 6),
        "depth_ge6": blind & (depth >= 6),
        "boundary": blind & ~interior,
    }


def _region_record(error: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    count = int(mask.sum())
    squared_error = float(np.square(error[mask], dtype=np.float64).sum()) if count else 0.0
    return {
        "count": count,
        "sse": squared_error,
        "psnr": _psnr_from_sse(squared_error, count),
    }


def _aggregate_paper_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sequence"]].append(row)
    summary = []
    for seq, batch in [*sorted(groups.items()), ("AVERAGE", rows)]:
        n = sum(row["blind_count"] for row in batch)
        absolute = sum(row["blind_abs_sum"] for row in batch)
        sse = sum(row["blind_sse"] for row in batch)
        psnr = [row["psnr"] for row in batch if math.isfinite(row["psnr"])]
        record = dict(
            sequence=seq,
            images=len(batch),
            psnr=float(np.mean(psnr)) if psnr else None,
            ssim=float(np.mean([row["ssim"] for row in batch])),
            blind_mae=absolute / n if n else None,
            blind_rmse=math.sqrt(sse / n) if n else None,
            blind_psnr=formal_metrics.blind_psnr_from_stats(absolute, sse, n) if n else None,
        )
        for t in formal_metrics.BLIND_OPERABLE_THRESHOLDS:
            tag = formal_metrics.threshold_tag(t)
            hits = sum(row[f"blind_hits_{tag}"] for row in batch)
            record[f"blind_operable_rate_{tag}"] = 100 * hits / n if n else None
        summary.append(record)
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pooled_regions(records, region_names):
    rows = []
    for region in region_names:
        count = sum(int(row[f"{region}_count"]) for row in records)
        sse = sum(float(row[f"{region}_sse"]) for row in records)
        rows.append(dict(region=region, pixels=count, sse=sse, pooled_psnr=_psnr_from_sse(sse, count)))
    return rows


def evaluate_predictions(
    experiment_id: str,
    output_root: Path,
    paths: Paths,
    split: str = "test",
    dataset_root: Path | None = None,
    severity: str = "general",
    expected_samples: int | None = None,
    checkpoint_id: str | None = None,
    rows=None,
    output_dir=None,
    raw_root=None,
    by_sequence=False,
) -> dict[str, Path]:
    if split != "test":
        raise ValueError("Only test is allowed for formal evaluation")
    dataset_root = Path(dataset_root or paths.general_root or paths.dataset_root)
    mask_root = dataset_root / "test_mask"
    if rows is None:
        rows = manifest.build(
            dataset_root / "test_blur", dataset_root / "test_sharp", mask_root, severity, expected_samples
        )
    pairs = {row["image"]: (Path(row["input_path"]), Path(row["gt_path"])) for row in rows}
    if len(pairs) != len(rows):
        raise ValueError("Duplicate center IDs")
    mask_root = Path(rows[0]["mask_path"]).parent.parent
    predicted = {
        path.relative_to(output_root).as_posix(): path
        for path in output_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    }
    if set(predicted) != set(pairs):
        raise ValueError(
            f"Prediction coverage mismatch for {experiment_id}: "
            f"missing={sorted(set(pairs) - set(predicted))[:5]}, "
            f"unexpected={sorted(set(predicted) - set(pairs))[:5]}"
        )

    protocol = load_toml(TABLE_MATRIX_CONFIG)["protocols"]
    thresholds = tuple(float(value) for value in protocol["blind_operable_thresholds"])
    mask_cache: dict[str, tuple[np.ndarray | None, dict[str, list[tuple[int, int]]]]] = {}
    records: list[dict] = []
    for relative_name, (input_path, target_path) in sorted(pairs.items()):
        relative = Path(relative_name)
        prediction = _read_gray(predicted[relative_name])
        target = _read_gray(target_path)
        source = _read_gray(input_path)
        if prediction.shape != target.shape or source.shape != target.shape:
            raise ValueError(
                f"Image shape mismatch for {relative}: prediction={prediction.shape}, "
                f"input={source.shape}, target={target.shape}"
            )
        if raw_root:
            raw = np.load(raw_root / (relative_name + ".npy"), allow_pickle=False)
            if by_sequence and raw.dtype != np.float32:
                raise ValueError("Phase 3 requires float32 raw predictions")
            if raw.shape != target.shape or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
                raise ValueError(f"Invalid floating prediction for {relative}")
            if not np.array_equal(prediction, np.rint(raw * 255).astype(np.uint8)):
                raise ValueError(f"Raw/PNG mismatch: {relative}")
            prediction = raw.astype(np.float64) * 255
        error = prediction.astype(np.float64) - target.astype(np.float64)
        blind = _ground_truth_blind_mask(
            mask_root, relative, relative.name, target.shape[0], target.shape[1], mask_cache
        )
        count = int(blind.sum())
        blind_error = error[blind]
        blind_abs = float(np.abs(blind_error).sum()) if count else 0.0
        blind_sse = float(np.square(blind_error).sum()) if count else 0.0
        input_error = source.astype(np.float64)[blind] - target.astype(np.float64)[blind]
        input_abs = float(np.abs(input_error).sum()) if count else 0.0
        row = {
            "image": relative.as_posix(),
            "severity": severity,
            "sequence": relative.parent.as_posix(),
            "psnr": formal_metrics.calculate_psnr(target, prediction),
            "ssim": float(formal_metrics.calculate_ssim(target, prediction)),
            "blind_mae": blind_abs / count if count else float("nan"),
            "blind_rmse": math.sqrt(blind_sse / count) if count else float("nan"),
            "blind_psnr": formal_metrics.blind_psnr_from_stats(blind_abs, blind_sse, count)
            if count
            else float("nan"),
            "blind_count": count,
            "blind_abs_sum": blind_abs,
            "blind_sse": blind_sse,
            "input_blind_mae": input_abs / count if count else float("nan"),
            "input_blind_abs_sum": input_abs,
        }
        for threshold in thresholds:
            tag = formal_metrics.threshold_tag(threshold)
            row[f"blind_hits_{tag}"] = int((np.abs(blind_error) < threshold).sum())
            row[f"blind_operable_rate_{tag}"] = (
                100.0 * float((np.abs(blind_error) < threshold).sum()) / count if count else float("nan")
            )
        for region_name, region_mask in _region_masks(blind).items():
            region = _region_record(error, region_mask)
            row[f"{region_name}_count"] = region["count"]
            row[f"{region_name}_sse"] = region["sse"]
            if region_name != "blind":
                row[f"{region_name}_psnr"] = region["psnr"]
        records.append(row)

    if checkpoint_id is None:
        checkpoint_id = output_root.parent.name
    dataset_id = dataset_namespace(dataset_root)
    output_dir = output_dir or (
        paths.results_root
        / "evaluation"
        / dataset_id
        / _safe_name(severity)
        / _safe_name(experiment_id)
        / _safe_name(checkpoint_id)
        / split
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "per_image_metrics.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = _aggregate_paper_rows(records)
    paper_path = output_dir / "paper_format.csv"
    with paper_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    pooled_path = output_dir / "pooled_metrics.csv"
    region_names = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary")
    pooled_rows = pooled_regions(records, region_names)
    if by_sequence:
        groups = defaultdict(list)
        for record in records:
            groups[record["sequence"]].append(record)
        write_csv(
            output_dir / "per_sequence_metrics.csv",
            [
                dict(sequence=name, severity=severity, images=len(batch), **item)
                for name, batch in groups.items()
                for item in pooled_regions(batch, region_names)
            ],
        )
    with pooled_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pooled_rows[0]))
        writer.writeheader()
        writer.writerows(pooled_rows)
    md_fields = (
        "sequence",
        "images",
        "psnr",
        "ssim",
        "blind_mae",
        "blind_rmse",
        "blind_psnr",
        *(f"blind_operable_rate_{formal_metrics.threshold_tag(threshold)}" for threshold in thresholds),
    )
    markdown_path = output_dir / "paper_format.md"
    lines = [
        f"# {experiment_id} ({dataset_root.name}/{severity}/{split})",
        "",
        "PSNR/SSIM are averaged per image as in `evaluation/evaluate.py`; blind errors are pooled by blind-pixel count.",
        "",
        "| " + " | ".join(md_fields) + " |",
        "|" + "|".join("---" for _ in md_fields) + "|",
    ]
    for row in summary:
        values = [
            str(row[field]) if not isinstance(row[field], float) or math.isfinite(row[field]) else ""
            for field in md_fields
        ]
        lines.append("| " + " | ".join(values) + " |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "full_precision_csv": detail_path,
        "paper_csv": paper_path,
        "pooled_csv": pooled_path,
        "markdown": markdown_path,
    }


def real_metrics(paths, out, rows):
    """An author-supplied script owns all no-reference formulae and pooling."""
    if not paths.real_evaluator or not paths.real_evaluator.is_file():
        raise FileNotFoundError("SERVER_ONLY: set MTRC_IPT_REAL_EVALUATOR to the approved protocol adapter")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        result = Path(folder) / "real_metrics.json"
        subprocess.run(
            [
                sys.executable,
                str(paths.real_evaluator),
                "--manifest",
                str(out / "manifest.csv"),
                "--predictions",
                str(out / "predictions"),
                "--output-json",
                str(result),
            ],
            check=True,
        )
        payload = json.loads(result.read_text())
    fields = load_toml(TABLE_MATRIX_CONFIG)["protocols"]["real_infrared_metrics"]
    images = payload["per_image"]
    if sorted(manifest.ids(images)) != sorted(manifest.ids(rows)):
        raise ValueError("Real evaluation ID mismatch")
    for record in [*images, payload["pooled"]]:
        if not all(math.isfinite(float(record[field])) for field in fields):
            raise ValueError("Invalid real metrics")
    _atomic_json(out / "real_metrics.json", payload)
    write_csv(out / "per_image_metrics.csv", images)
    write_csv(out / "pooled_metrics.csv", [payload["pooled"]])
    return payload["pooled"]


def evaluate_experiment(experiment_id, experiment, paths, target, device_name=None, action="evaluate"):
    from .settings import targets
    from . import selection, provenance

    real_infer = (
        action == "infer"
        and target == "real_ir"
        and not experiment.get("phase2_id")
        and paths.real_ir_root
        and paths.training_dataset == "general"
        and experiment["model"] != "trcm"
    )
    if not real_infer and target not in targets(paths, experiment):
        raise ValueError(f"{target} is outside this training/evaluation matrix")
    root = paths.run(experiment)
    files, _ = weights(paths, experiment)
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(f"Required best or initialization checkpoint missing: {file}")
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "completed" or require_complete(paths, experiment) != status["sha256"]:
        raise RuntimeError(f"Incomplete or modified run: {root}")
    snapshot = json.loads((root / "config_snapshot.json").read_text())
    if snapshot["experiment"] != experiment or snapshot["verification_only"] != load_experiment_config().get(
        "verification_only", False
    ):
        raise ValueError("Inference configuration differs from training")
    adaptation = "block_v1_finetune" if experiment.get("finetune") else "none"
    if (
        snapshot["training_dataset"] != paths.training_dataset
        or snapshot["run_id"] != paths.run_id
        or snapshot.get("adaptation", "none") != adaptation
        or experiment["training_dataset"] != paths.training_dataset
        or snapshot["experiment_id"] != experiment_id
    ):
        raise ValueError("Wrong training dataset, run or adaptation")
    revision = provenance.revision()
    if experiment["model"] == "trcm":
        chosen = {"metric": "blockv1_trc", "sha256": status["sha256"][str(files[-1])]}
        if experiment.get("variant") == "full":
            chosen.update(epoch=status["best_val_trc_epoch"], value=status["best_val_trc"], mode="min")
    else:
        chosen = {
            k: dict(metric=r["metric"], **r["selected"])
            for k, r in selection.report(root, experiment)[0].items()
        }
    rows = manifest.test_manifest(paths, target)
    if (experiment.get("phase2_id") or experiment.get("phase3_id")) and not snapshot["verification_only"]:
        if len(rows) != 461 or any(_read_gray(Path(r["gt_path"])).shape != (512, 640) for r in rows):
            raise ValueError("Expected 461 full resolution test centers")
    dataset = "block_v1" if target in manifest.SEVERITIES else target
    hashes = {str(f): status["sha256"][str(f)] for f in files}
    ckpt = "best-" + manifest.digest(hashes)[:16]
    out = (
        paths.results_root
        / "evaluation"
        / root.relative_to(paths.results_root / "runs")
        / dataset
        / target
        / ckpt
        / "test"
        / manifest.digest(rows)[:16]
    )
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "manifest.csv"
    if listing.exists():
        with listing.open() as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError(f"Manifest changed: {listing}")
    else:
        write_csv(listing, rows)
    paired = experiment.get("variant") == "full"
    if paired:
        from .paired_outputs import NODES, score_pair
    marker = out / "predicted.json"
    inference_record = out / "inference.json"

    def prediction_hashes(row):
        name = row["image"]
        if paired:
            return {
                node: dict(
                    prediction=sha256(out / node / "predictions" / name),
                    float=sha256(out / node / "float" / (name + ".npy")),
                )
                for node in NODES
            }
        hashes = {"prediction": sha256(out / "predictions" / name)}
        if dataset == "block_v1":
            hashes["float"] = sha256(out / "float" / (name + ".npy"))
        return hashes

    if not marker.exists():
        if action == "score":
            raise FileNotFoundError(f"Missing complete predictions: {out}")
        predict(experiment, root, files, rows, out, device_name)
        _atomic_json(inference_record, dict(revision=revision, selection=chosen, checkpoint=hashes))
        _atomic_json(marker, {r["image"]: prediction_hashes(r) for r in rows})
    for node in NODES if paired else ("",):
        for folder in ("predictions", "float") if paired else ("predictions",):
            base = out / node / folder
            predicted = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
            suffix = ".npy" if folder == "float" else ""
            if predicted != {name + suffix for name in manifest.ids(rows)}:
                raise ValueError(f"Prediction coverage mismatch: {base}")
    if {r["image"]: prediction_hashes(r) for r in rows} != json.loads(marker.read_text()):
        raise ValueError(f"Prediction coverage mismatch or modified images: {out}")
    inference = json.loads(inference_record.read_text())
    if inference["checkpoint"] != hashes or inference["selection"] != chosen:
        raise ValueError("Prediction provenance mismatch")
    if action == "infer":
        return out if paired else out / "predictions"
    if experiment.get("phase3_id") and (out / "summary.json").is_file():
        # Resuming after a later severity failed must preserve completed scores.
        existing = json.loads((out / "summary.json").read_text())
        if (
            existing["checkpoint"] != hashes
            or existing["selection"] != chosen
            or existing["severity"] != target
            or existing["ids_sha256"] != manifest.digest(manifest.ids(rows))
            or existing["config_snapshot_sha256"] != sha256(root / "config_snapshot.json")
        ):
            raise ValueError(f"Existing Phase 3 provenance mismatch: {out}")
        for field in ("manifest", "metrics", "per_sequence", "pooled", "config_snapshot"):
            if sha256(existing[field]) != existing[field + "_sha256"]:
                raise ValueError(f"Modified Phase 3 evaluation: {existing[field]}")
        return out / "summary.json"
    if paired:
        return score_pair(
            out,
            rows,
            dict(
                **snapshot,
                model="trcm",
                variant="full",
                test_dataset=dataset,
                split="test",
                severity=target,
                checkpoint=hashes,
                checkpoint_sha256=hashes[str(files[-1])],
                checkpoint_id=ckpt,
                selection=chosen,
                evaluation_revision=revision,
                inference_revision=inference["revision"],
                inference_gpu=json.loads((out / "gpu.json").read_text()),
                ids_sha256=manifest.digest(manifest.ids(rows)),
                images=len(rows),
                git_revision=(root / "git_revision.txt").read_text(),
                model_config=json.loads((root / "model.json").read_text()),
                inference_config_sha256=sha256(root / "inference.cfg"),
                res_sha256=json.loads((root / "parameters_end.json").read_text())["res_sha256"],
            ),
        )
    if target == "real_ir":
        if (out / "summary.json").exists() and paths.real_evaluator:
            old = json.loads((out / "summary.json").read_text())
            if old["protocol"] != f"{paths.real_evaluator} sha256={sha256(paths.real_evaluator)}":
                raise RuntimeError("Real evaluator changed. Use a new run ID")
        values = real_metrics(paths, out, rows)
        protocol = f"{paths.real_evaluator} sha256={sha256(paths.real_evaluator)}"
    else:
        outputs = evaluate_predictions(
            experiment_id,
            out / "predictions",
            paths,
            severity=target,
            rows=rows,
            output_dir=out,
            raw_root=out / "float" if dataset == "block_v1" else None,
            by_sequence=bool(experiment.get("phase3_id")),
        )
        if dataset == "general":
            with outputs["paper_csv"].open() as stream:
                avg = list(csv.DictReader(stream))[-1]
            values = {k: float(v) if v else None for k, v in avg.items() if k not in ("sequence", "images")}
            protocol = "evaluate.py uint8 mean PSNR/SSIM, blind pixel pooling, strict OR"
        else:
            with outputs["pooled_csv"].open() as stream:
                values = {
                    r["region"]: float(r["pooled_psnr"]) if int(r["pixels"]) else None
                    for r in csv.DictReader(stream)
                }
            protocol = "Trainer_BlockV1.validate regions, FP32 predictions, pooled SSE"
    summary = dict(
        **dict(snapshot, adaptation=adaptation),
        model=experiment["model"],
        variant=experiment.get("variant", "default"),
        test_dataset=dataset,
        split="test",
        severity=target,
        checkpoint=hashes,
        checkpoint_sha256=hashes[str(files[-1])],
        checkpoint_id=ckpt,
        selection=chosen,
        evaluation_revision=revision,
        inference_revision=inference["revision"],
        inference_gpu=json.loads((out / "gpu.json").read_text()),
        manifest=str(listing),
        manifest_sha256=sha256(listing),
        ids_sha256=manifest.digest(manifest.ids(rows)),
        images=len(rows),
        protocol=protocol,
        git_revision=(root / "git_revision.txt").read_text(),
        metrics=str(out / "per_image_metrics.csv"),
        pooled=str(out / "pooled_metrics.csv"),
        metrics_sha256=sha256(out / "per_image_metrics.csv"),
        pooled_sha256=sha256(out / "pooled_metrics.csv"),
        values=values,
    )
    if experiment.get("phase3_id"):
        _atomic_json(out / "config_snapshot.json", snapshot)
        for field, name in (
            ("per_sequence", "per_sequence_metrics.csv"),
            ("config_snapshot", "config_snapshot.json"),
        ):
            summary[field] = str(out / name)
            summary[field + "_sha256"] = sha256(out / name)
    _atomic_json(out / "summary.json", summary)
    return out / "summary.json"


def evaluate_severities(experiment_id, experiment, paths, device_name=None):
    return {
        q: evaluate_experiment(experiment_id, experiment, paths, q, device_name) for q in manifest.SEVERITIES
    }
