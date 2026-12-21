from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from evaluation import evaluate as formal_metrics
from .data import PairedFrameDataset
from .inference import predict_baseline, predict_trcm
from .settings import Paths, TABLE_MATRIX_CONFIG, load_experiment_config, load_toml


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


def checkpoint_fingerprint(checkpoint_paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in checkpoint_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint is missing: {path}")
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


def _paired_paths(
    dataset_root: Path,
    split: str,
    sequence: bool = False,
    frame_count: int = 5,
) -> dict[str, tuple[Path, Path]]:
    if sequence:
        dataset = PairedFrameDataset(
            dataset_root, split, frame_count=frame_count, sequence=True
        )
        pairs = {}
        for _, _, window in dataset.sequence_windows:
            blur_path, sharp_path = window[frame_count // 2]
            relative = blur_path.relative_to(dataset.blur_root).as_posix()
            pairs[relative] = (blur_path, sharp_path)
        return pairs

    blur_root = dataset_root / f"{split}_blur"
    sharp_root = dataset_root / f"{split}_sharp"
    if not blur_root.is_dir() or not sharp_root.is_dir():
        raise FileNotFoundError(f"Expected {blur_root} and {sharp_root}")

    def files(root: Path) -> dict[str, Path]:
        supported = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
        return {
            path.relative_to(root).as_posix(): path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in supported
        }

    blur_files, sharp_files = files(blur_root), files(sharp_root)
    missing_sharp = sorted(blur_files.keys() - sharp_files.keys())
    missing_blur = sorted(sharp_files.keys() - blur_files.keys())
    if missing_sharp or missing_blur:
        raise ValueError(
            f"Dataset pairing mismatch: missing sharp={missing_sharp[:5]}, "
            f"missing blur={missing_blur[:5]}"
        )
    if not blur_files:
        raise ValueError(f"No paired images under {blur_root} and {sharp_root}")
    return {relative: (blur_files[relative], sharp_files[relative]) for relative in blur_files}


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
    points.extend(
        (x, y)
        for x, y in flash_map.get(frame_name, [])
        if 0 <= x < width and 0 <= y < height
    )
    mask = np.zeros((height, width), dtype=bool)
    if points:
        coords = np.unique(np.asarray(points, dtype=np.int32), axis=0)
        mask[coords[:, 1], coords[:, 0]] = True
    return mask


def _psnr_from_sse(squared_error: float, count: int) -> float:
    if count == 0:
        return float("nan")
    mse = squared_error / count
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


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


def _aggregate_paper_rows(rows: list[dict]) -> list[dict]:
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_sequence[row["sequence"]].append(row)

    summary: list[dict] = []
    for sequence, sequence_rows in sorted(by_sequence.items()):
        record = {
            "sequence": sequence,
            "images": len(sequence_rows),
            "psnr": float(np.mean([row["psnr"] for row in sequence_rows])),
            "ssim": float(np.mean([row["ssim"] for row in sequence_rows])),
        }
        for metric in ("blind_mae", "blind_rmse", "blind_psnr"):
            numerator_field = {
                "blind_mae": "blind_abs_sum",
                "blind_rmse": "blind_sse",
                "blind_psnr": "blind_sse",
            }[metric]
            count = sum(int(row["blind_count"]) for row in sequence_rows)
            numerator = sum(float(row[numerator_field]) for row in sequence_rows)
            if count == 0:
                record[metric] = float("nan")
            elif metric == "blind_mae":
                record[metric] = numerator / count
            elif metric == "blind_rmse":
                record[metric] = math.sqrt(numerator / count)
            else:
                record[metric] = _psnr_from_sse(numerator, count)
        for field in (key for key in sequence_rows[0] if key.startswith("blind_operable_rate_")):
            operable_count = sum(
                float(row[field]) * int(row["blind_count"]) / 100.0
                for row in sequence_rows
                if int(row["blind_count"]) > 0
            )
            record[field] = 100.0 * operable_count / count if count else float("nan")
        summary.append(record)

    if rows:
        count = sum(int(row["blind_count"]) for row in rows)
        blind_abs = sum(float(row["blind_abs_sum"]) for row in rows)
        blind_sse = sum(float(row["blind_sse"]) for row in rows)
        record = {
            "sequence": "AVERAGE",
            "images": len(rows),
            "psnr": float(np.mean([row["psnr"] for row in rows])),
            "ssim": float(np.mean([row["ssim"] for row in rows])),
            "blind_mae": blind_abs / count if count else float("nan"),
            "blind_rmse": math.sqrt(blind_sse / count) if count else float("nan"),
            "blind_psnr": _psnr_from_sse(blind_sse, count),
        }
        for field in (key for key in rows[0] if key.startswith("blind_operable_rate_")):
            operable_count = sum(
                float(row[field]) * int(row["blind_count"]) / 100.0
                for row in rows
                if int(row["blind_count"]) > 0
            )
            record[field] = 100.0 * operable_count / count if count else float("nan")
        summary.append(record)
    return summary


def evaluate_predictions(
    experiment_id: str,
    output_root: Path,
    paths: Paths,
    split: str = "test",
    dataset_root: Path | None = None,
    severity: str = "general",
    expected_samples: int | None = None,
    checkpoint_id: str | None = None,
    sequence: bool = False,
    frame_count: int = 5,
) -> dict[str, Path]:
    dataset_root = Path(dataset_root or paths.dataset_root)
    pairs = _paired_paths(dataset_root, split, sequence=sequence, frame_count=frame_count)
    if expected_samples is not None and len(pairs) != expected_samples:
        raise ValueError(
            f"{dataset_root}/{split} has {len(pairs)} paired centers; expected {expected_samples}"
        )
    mask_root = dataset_root / f"{split}_mask"
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Blind-pixel mask directory is required by the formal protocol: {mask_root}")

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
    sequences = {Path(relative).parent.as_posix() for relative in pairs}
    sequences.discard(".")
    missing_masks = sorted(
        sequence
        for sequence in sequences
        if not (mask_root / sequence / "blind_pixel_coords.csv").is_file()
    )
    if "." in {Path(relative).parent.as_posix() for relative in pairs}:
        if not (mask_root / "001" / "blind_pixel_coords.csv").is_file():
            missing_masks.append("001")
    if missing_masks:
        raise FileNotFoundError(
            f"Missing formal blind-pixel coordinate files under {mask_root}: {missing_masks[:10]}"
        )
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
            "sequence": relative.parent.as_posix(),
            "psnr": formal_metrics.calculate_psnr(target, prediction),
            "ssim": float(formal_metrics.calculate_ssim(target, prediction)),
            "blind_mae": blind_abs / count if count else float("nan"),
            "blind_rmse": math.sqrt(blind_sse / count) if count else float("nan"),
            "blind_psnr": formal_metrics.blind_psnr_from_stats(blind_abs, blind_sse, count)
            if count else float("nan"),
            "blind_count": count,
            "blind_abs_sum": blind_abs,
            "blind_sse": blind_sse,
            "input_blind_mae": input_abs / count if count else float("nan"),
            "input_blind_abs_sum": input_abs,
        }
        for threshold in thresholds:
            tag = formal_metrics.threshold_tag(threshold)
            row[f"blind_operable_rate_{tag}"] = (
                100.0 * float((np.abs(blind_error) < threshold).sum()) / count
                if count else float("nan")
            )
        for region_name, region_mask in _region_masks(blind).items():
            region = _region_record(error, region_mask)
            row[f"{region_name}_count"] = region["count"]
            row[f"{region_name}_sse"] = region["sse"]
            row[f"{region_name}_psnr"] = region["psnr"]
        records.append(row)

    if checkpoint_id is None:
        checkpoint_id = output_root.parent.name
    dataset_id = dataset_namespace(dataset_root)
    output_dir = (
        paths.results_root / "evaluation" / dataset_id / _safe_name(severity)
        / _safe_name(experiment_id) / _safe_name(checkpoint_id) / split
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "full_precision.csv"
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
    pooled_rows = []
    for region in region_names:
        count = sum(int(row[f"{region}_count"]) for row in records)
        sse = sum(float(row[f"{region}_sse"]) for row in records)
        pooled_rows.append({
            "region": region,
            "pixels": count,
            "sse": sse,
            "pooled_psnr": _psnr_from_sse(sse, count),
        })
    with pooled_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pooled_rows[0]))
        writer.writeheader()
        writer.writerows(pooled_rows)
    md_fields = (
        "sequence", "images", "psnr", "ssim", "blind_mae", "blind_rmse", "blind_psnr",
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
        values = [str(row[field]) if not isinstance(row[field], float) or math.isfinite(row[field])
                  else "" for field in md_fields]
        lines.append("| " + " | ".join(values) + " |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "full_precision_csv": detail_path,
        "paper_csv": paper_path,
        "pooled_csv": pooled_path,
        "markdown": markdown_path,
    }


def evaluate_experiment(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    split: str = "test",
    device_name: str | None = None,
    dataset_root: Path | None = None,
    severity: str = "general",
    expected_samples: int | None = None,
) -> dict[str, Path]:
    dataset_root = Path(dataset_root or paths.dataset_root)
    run_dir = paths.results_root / experiment_id
    checkpoint_paths: list[Path]
    if experiment["model"] == "trcm":
        config_path = run_dir / "training.cfg"
        checkpoint_path = run_dir / "model_stage2" / "model_best_blockv1_trc.pt"
        if not checkpoint_path.is_file():
            for candidate in (
                run_dir / "model_stage2" / "model_best.pt",
                run_dir / "model_stage2" / "latest.pt",
            ):
                if candidate.is_file():
                    checkpoint_path = candidate
                    break
        stage1 = paths.resolve(paths.stage1_checkpoint)
        checkpoint_paths = [stage1, checkpoint_path]
        prediction_root = predict_trcm(
            experiment_id, paths, config_path, checkpoint_path, split=split,
            device_name=device_name, dataset_root=dataset_root, severity=severity,
            checkpoint_id=checkpoint_fingerprint(checkpoint_paths),
        )
    else:
        if experiment["model"] == "wbtsn":
            checkpoint_paths = [run_dir / "best.pt", run_dir / "stage2" / "best.pt"]
            checkpoint_path = checkpoint_paths[-1]
        else:
            checkpoint_path = run_dir / "best.pt"
            checkpoint_paths = [checkpoint_path]
        prediction_root = predict_baseline(
            experiment_id, experiment, paths, split=split, device_name=device_name,
            dataset_root=dataset_root, severity=severity,
            checkpoint_id=checkpoint_fingerprint(checkpoint_paths),
        )
    return evaluate_predictions(
        experiment_id, prediction_root, paths, split, dataset_root, severity,
        expected_samples=expected_samples,
        sequence=experiment["model"] in {"edvr", "basicvsrpp", "trcm"},
        frame_count=int(load_experiment_config()["frame_count"]),
    )


def evaluate_severities(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    severity_root: Path,
    severities: tuple[str, ...] = ("Q06", "Q12", "Q18", "Q30"),
    device_name: str | None = None,
) -> dict[str, dict[str, Path]]:
    results = {}
    for severity in severities:
        results[severity] = evaluate_experiment(
            experiment_id,
            experiment,
            paths,
            split="val",
            device_name=device_name,
            dataset_root=severity_root / severity,
            severity=severity,
            expected_samples=461,
        )
    return results


def evaluate_all(paths: Paths, include_trcm: bool = True) -> dict[str, dict[str, Path]]:
    config = load_experiment_config()
    results = {}
    for experiment_id, experiment in config["experiments"].items():
        if not experiment.get("enabled", False) or (not include_trcm and experiment["model"] == "trcm"):
            continue
        results[experiment_id] = evaluate_experiment(experiment_id, experiment, paths)
    return results
