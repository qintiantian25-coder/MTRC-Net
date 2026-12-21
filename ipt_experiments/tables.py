from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from .settings import TABLE_MATRIX_CONFIG, Paths, load_toml


_INDEX_FIELDS = ("evaluation_csv", "images", "psnr", "ssim", "blind_mae", "blind_rmse", "blind_psnr")


def write_measured_evaluation_index(paths: Paths) -> Path:
    """Index completed measurements only; never emit empty template rows."""
    evaluation_root = paths.results_root / "evaluation"
    records = []
    if evaluation_root.is_dir():
        for paper_path in sorted(evaluation_root.rglob("paper_format.csv")):
            with paper_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            average = next((row for row in rows if row.get("sequence") == "AVERAGE"), None)
            if average is None:
                continue
            records.append({
                "evaluation_csv": paper_path.relative_to(paths.results_root).as_posix(),
                "images": average.get("images", ""),
                "psnr": average.get("psnr", ""),
                "ssim": average.get("ssim", ""),
                "blind_mae": average.get("blind_mae", ""),
                "blind_rmse": average.get("blind_rmse", ""),
                "blind_psnr": average.get("blind_psnr", ""),
            })
    output = paths.results_root / "tables" / "evaluation_index.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    markdown = [
        "# Measured evaluation index",
        "",
        "Only completed evaluations are listed; no unconfigured or synthetic rows are added.",
        "",
        "| Evaluation | Images | PSNR | SSIM | Blind MAE | Blind RMSE | Blind PSNR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    markdown.extend(
        "| " + " | ".join(str(record[field]) for field in _INDEX_FIELDS) + " |"
        for record in records
    )
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return output


def _read_metrics(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation CSV is required for motion aggregation: {path}")
    values: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            f"{region}_{field}": 0.0
            for region in ("full", "blind", "interior", "depth_ge6")
            for field in ("sse", "count")
        }
    )
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            sequence = row.get("sequence", "").strip()
            if not sequence:
                raise ValueError(f"Missing sequence field in {path}")
            sequence = Path(sequence).as_posix()
            for region in ("full", "blind", "interior", "depth_ge6"):
                try:
                    values[sequence][f"{region}_sse"] += float(row[f"{region}_sse"])
                    values[sequence][f"{region}_count"] += float(row[f"{region}_count"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Missing {region} sufficient statistics in {path}") from exc
    return dict(values)


def _psnr(sse: float, count: float) -> float:
    if count <= 0:
        return float("nan")
    mse = sse / count
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0**2) / mse)


def evaluate_table_ix(
    paths: Paths,
    motion_manifest: Path,
    method_csvs: dict[str, Path],
    baseline_method: str = "spatial_res",
) -> Path:
    if baseline_method not in method_csvs:
        raise ValueError(f"Motion aggregation requires baseline method {baseline_method!r}")
    required_methods = set(load_toml(TABLE_MATRIX_CONFIG)["protocols"]["motion_methods"])
    missing_methods = sorted(required_methods - method_csvs.keys())
    if missing_methods:
        raise ValueError(f"Motion aggregation is missing required methods: {missing_methods}")
    if not motion_manifest.is_file():
        raise FileNotFoundError(f"Motion sequence-group manifest is missing: {motion_manifest}")

    with motion_manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sequence", "motion_group"}.issubset(reader.fieldnames or ()):
            raise ValueError("Motion manifest requires sequence,motion_group columns")
        groups = {}
        for row in reader:
            sequence, motion_group = row["sequence"].strip(), row["motion_group"].strip()
            if not sequence or not motion_group:
                raise ValueError("Motion manifest contains an empty sequence or motion_group")
            sequence = Path(sequence).as_posix()
            if sequence in groups:
                raise ValueError(f"Duplicate sequence in motion manifest: {sequence}")
            groups[sequence] = motion_group
    if not groups:
        raise ValueError(f"Motion manifest contains no rows: {motion_manifest}")

    method_data = {method: _read_metrics(path) for method, path in method_csvs.items()}
    for method, values in method_data.items():
        missing = sorted(set(groups) - values.keys())
        extra = sorted(values.keys() - set(groups))
        if missing or extra:
            raise ValueError(
                f"{method} sequence coverage differs from motion manifest: "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )

    regions = ("full", "blind", "interior", "depth_ge6")
    group_names = sorted(set(groups.values()))
    rows = []
    for method, values in method_data.items():
        for group in group_names:
            sequences = [sequence for sequence, item_group in groups.items() if item_group == group]
            for region in regions:
                sse = sum(values[sequence][f"{region}_sse"] for sequence in sequences)
                count = sum(values[sequence][f"{region}_count"] for sequence in sequences)
                score = _psnr(sse, count)
                baseline_values = method_data[baseline_method]
                baseline_sse = sum(
                    baseline_values[sequence][f"{region}_sse"] for sequence in sequences
                )
                baseline_count = sum(
                    baseline_values[sequence][f"{region}_count"] for sequence in sequences
                )
                baseline_score = _psnr(baseline_sse, baseline_count)
                rows.append({
                    "motion_group": group,
                    "method": method,
                    "region": region,
                    "sequences": len(sequences),
                    "pixels": int(count),
                    "psnr": score,
                    "baseline_method": baseline_method,
                    "baseline_psnr": baseline_score,
                    "gain_db": score - baseline_score if math.isfinite(score) and math.isfinite(baseline_score) else float("nan"),
                })

    output = paths.results_root / "tables" / "table_ix.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "# Table IX — measured motion-group PSNR",
        "",
        f"Motion groups come from `{motion_manifest}`. Positive gain is PSNR improvement over `{baseline_method}`.",
        "",
        "| Motion group | Method | Region | Sequences | Pixels | PSNR | Spatial Res PSNR | Gain (dB) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    markdown.extend(
        f"| {row['motion_group']} | {row['method']} | {row['region']} | {row['sequences']} | "
        f"{row['pixels']} | {row['psnr']:.6f} | {row['baseline_psnr']:.6f} | {row['gain_db']:.6f} |"
        for row in rows
    )
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return output
