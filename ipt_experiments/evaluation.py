from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np

from .inference import predict_baseline, predict_trcm
from .settings import Paths, load_experiment_config
from .tables import generate_table_templates


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read grayscale image: {path}")
    return image.astype(np.float64) / 255.0


def _ssim(first: np.ndarray, second: np.ndarray) -> float:
    first, second = first * 255.0, second * 255.0
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    kernel_1d = cv2.getGaussianKernel(11, 1.5)
    window = kernel_1d @ kernel_1d.T
    mu_1 = cv2.filter2D(first, -1, window)[5:-5, 5:-5]
    mu_2 = cv2.filter2D(second, -1, window)[5:-5, 5:-5]
    if not mu_1.size:
        return float("nan")
    mu_1_sq, mu_2_sq, mu_12 = mu_1**2, mu_2**2, mu_1 * mu_2
    sigma_1 = cv2.filter2D(first**2, -1, window)[5:-5, 5:-5] - mu_1_sq
    sigma_2 = cv2.filter2D(second**2, -1, window)[5:-5, 5:-5] - mu_2_sq
    sigma_12 = cv2.filter2D(first * second, -1, window)[5:-5, 5:-5] - mu_12
    numerator = (2 * mu_12 + c1) * (2 * sigma_12 + c2)
    denominator = (mu_1_sq + mu_2_sq + c1) * (sigma_1 + sigma_2 + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def _read_mask(mask_dir: Path, frame_name: str, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    blind_path = mask_dir / "blind_pixel_coords.csv"
    if blind_path.is_file():
        with blind_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    x, y = int(float(row["x"])), int(float(row["y"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= x < width and 0 <= y < height:
                    mask[y, x] = True
    flash_path = mask_dir / "flash_pixel_coords.csv"
    if flash_path.is_file():
        with flash_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if Path(row.get("frame_name", "")).name != frame_name:
                    continue
                try:
                    x, y = int(float(row["x"])), int(float(row["y"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if 0 <= x < width and 0 <= y < height:
                    mask[y, x] = True
    return mask


def evaluate_predictions(
    experiment_id: str,
    output_root: Path,
    paths: Paths,
    split: str = "test",
) -> dict[str, Path]:
    gt_root = paths.dataset_root / f"{split}_sharp"
    input_root = paths.dataset_root / f"{split}_blur"
    mask_root = paths.dataset_root / f"{split}_mask"
    records = []
    for prediction_path in sorted(output_root.rglob("*.png")):
        relative = prediction_path.relative_to(output_root)
        gt_path, input_path = gt_root / relative, input_root / relative
        if not gt_path.is_file() or not input_path.is_file():
            raise FileNotFoundError(f"Prediction has no paired input/ground truth: {relative}")
        prediction, target, source = map(_read_gray, (prediction_path, gt_path, input_path))
        if prediction.shape != target.shape or source.shape != target.shape:
            raise ValueError(f"Image shape mismatch for {relative}: pred={prediction.shape}, gt={target.shape}")
        error = prediction - target
        mse = float(np.mean(error**2))
        full_mae = float(np.mean(np.abs(error)) * 255.0)
        full_psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
        blind = _read_mask(mask_root / relative.parent, relative.name, *target.shape)
        count = int(blind.sum())
        if count:
            blind_error = error[blind]
            input_blind_error = source[blind] - target[blind]
            blind_mse = float(np.mean(blind_error**2))
            blind_psnr = float("inf") if blind_mse == 0 else 10.0 * math.log10(1.0 / blind_mse)
            blind_mae = float(np.mean(np.abs(blind_error)) * 255.0)
            input_blind_mae = float(np.mean(np.abs(input_blind_error)) * 255.0)
        else:
            blind_psnr = blind_mae = input_blind_mae = float("nan")
        records.append({
            "image": relative.as_posix(),
            "sequence": relative.parent.as_posix(),
            "psnr": full_psnr,
            "ssim": _ssim(prediction, target),
            "mae": full_mae,
            "blind_mae": blind_mae,
            "blind_psnr": blind_psnr,
            "input_blind_mae": input_blind_mae,
            "blind_mae_gain": input_blind_mae - blind_mae,
            "blind_count": count,
        })

    if not records:
        raise ValueError(f"No prediction PNGs found in {output_root}")

    output_dir = paths.results_root / "evaluation" / experiment_id / split
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "full_precision.csv"
    fields = list(records[0])
    with detail_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["sequence"], []).append(record)
    summary = []
    for sequence, rows in sorted(grouped.items()):
        summary.append({
            "sequence": sequence,
            "images": len(rows),
            "psnr": float(np.mean([row["psnr"] for row in rows])),
            "ssim": float(np.mean([row["ssim"] for row in rows])),
            "mae": float(np.mean([row["mae"] for row in rows])),
            "blind_mae": _weighted_mean(rows, "blind_mae", "blind_count"),
            "blind_psnr": _weighted_psnr(rows, "blind_psnr", "blind_count"),
            "blind_count": sum(row["blind_count"] for row in rows),
        })

    summary_path = output_dir / "paper_format.csv"
    summary_fields = list(summary[0])
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    markdown_path = output_dir / "paper_format.md"
    md_fields = ("sequence", "images", "psnr", "ssim", "mae", "blind_mae", "blind_psnr", "blind_count")
    lines = [
        f"# {experiment_id} evaluation ({split})",
        "",
        "| " + " | ".join(md_fields) + " |",
        "|" + "|".join("---" for _ in md_fields) + "|",
    ]
    for row in summary:
        lines.append("| " + " | ".join(_format(row[key]) for key in md_fields) + " |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"full_precision_csv": detail_path, "paper_csv": summary_path, "markdown": markdown_path}


def _weighted_mean(rows, value_key: str, weight_key: str) -> float:
    valid = [row for row in rows if row[weight_key] and math.isfinite(row[value_key])]
    total = sum(row[weight_key] for row in valid)
    return sum(row[value_key] * row[weight_key] for row in valid) / total if total else float("nan")


def _weighted_psnr(rows, value_key: str, weight_key: str) -> float:
    valid = [row for row in rows if row[weight_key] and math.isfinite(row[value_key])]
    total = sum(row[weight_key] for row in valid)
    if not total:
        return float("nan")
    mse = sum(10 ** (-row[value_key] / 10) * row[weight_key] for row in valid) / total
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)


def _format(value) -> str:
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.6f}"
    return str(value)


def evaluate_experiment(
    experiment_id: str,
    experiment: dict,
    paths: Paths,
    split: str = "test",
    device_name: str | None = None,
) -> dict[str, Path]:
    if experiment["model"] == "trcm":
        run_dir = paths.results_root / experiment_id
        config_path = run_dir / "training.cfg"
        checkpoint_path = run_dir / "model_stage2" / "model_best_blockv1_trc.pt"
        if not checkpoint_path.is_file():
            for candidate in (run_dir / "model_stage2" / "model_best.pt", run_dir / "model_stage2" / "latest.pt"):
                if candidate.is_file():
                    checkpoint_path = candidate
                    break
        prediction_root = predict_trcm(
            experiment_id, paths, config_path, checkpoint_path, split=split, device_name=device_name
        )
    else:
        prediction_root = predict_baseline(
            experiment_id, experiment, paths, split=split, device_name=device_name
        )
    return evaluate_predictions(experiment_id, prediction_root, paths, split)


def evaluate_all(paths: Paths, include_trcm: bool = True) -> dict[str, dict[str, Path]]:
    config = load_experiment_config()
    results = {}
    for experiment_id, experiment in config["experiments"].items():
        if not experiment.get("enabled", False) or (not include_trcm and experiment["model"] == "trcm"):
            continue
        results[experiment_id] = evaluate_experiment(experiment_id, experiment, paths)
    generate_table_templates(paths)
    return results
