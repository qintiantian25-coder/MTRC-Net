from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .manifest import SEVERITIES, digest, ids, test_manifest
from .settings import PHASE2, TABLE_MATRIX_CONFIG, Paths, load_experiment_config, load_toml
from .training import _atomic_json, sha256

_INDEX_FIELDS = (
    "evaluation_csv",
    "images",
    "psnr",
    "ssim",
    "blind_mae",
    "blind_rmse",
    "blind_psnr",
)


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
            records.append(
                {
                    "evaluation_csv": paper_path.relative_to(paths.results_root).as_posix(),
                    "images": average.get("images", ""),
                    "psnr": average.get("psnr", ""),
                    "ssim": average.get("ssim", ""),
                    "blind_mae": average.get("blind_mae", ""),
                    "blind_rmse": average.get("blind_rmse", ""),
                    "blind_psnr": average.get("blind_psnr", ""),
                }
            )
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
        "| " + " | ".join(str(record[field]) for field in _INDEX_FIELDS) + " |" for record in records
    )
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return output


def _read_metrics(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation CSV is required for motion aggregation: {path}")
    values: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            f"{region}_{field}": 0.0
            for region in ("full", "blind", "interior", "depth_ge6")
            for field in ("sse", "count")
        }
    )
    centers = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sequence = row.get("sequence", "").strip()
            if not sequence:
                raise ValueError(f"Missing sequence field in {path}")
            sequence = Path(sequence).as_posix()
            image = row.get("image", "")
            if not image or Path(image).parent.as_posix() != sequence or image in centers:
                raise ValueError(f"Missing, duplicate or wrong sequence for image {image} in {path}")
            if row.get("severity") != "Q30":
                raise ValueError("Motion analysis requires Q30")
            centers[image] = {}
            for region in ("full", "blind", "interior", "depth_ge6"):
                try:
                    count, sse = (
                        int(row[f"{region}_count"]),
                        float(row[f"{region}_sse"]),
                    )
                    if count < 0 or sse < 0 or not math.isfinite(sse) or (not count and sse):
                        raise ValueError("Invalid SSE/count")
                    centers[image][region] = count
                    values[sequence][f"{region}_sse"] += float(row[f"{region}_sse"])
                    values[sequence][f"{region}_count"] += float(row[f"{region}_count"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Missing {region} sufficient statistics in {path}") from exc
    return dict(values), centers


def _psnr(sse: float, count: float) -> float:
    if count <= 0:
        return float("nan")
    mse = sse / count
    return 10.0 * math.log10((255.0**2) / max(mse, 1e-12))


def evaluate_table_ix(
    paths: Paths,
    motion_manifest: Path,
    method_csvs: dict[str, Path],
    baseline_method: str = "spatial_res",
    *,
    adaptation=None,
) -> Path:
    if baseline_method != "spatial_res" or baseline_method not in method_csvs:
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
            sequence, motion_group = (
                row["sequence"].strip(),
                row["motion_group"].strip(),
            )
            if not sequence or not motion_group:
                raise ValueError("Motion manifest contains an empty sequence or motion_group")
            sequence = Path(sequence).as_posix()
            if sequence in groups:
                raise ValueError(f"Duplicate sequence in motion manifest: {sequence}")
            if motion_group.lower() not in ("low", "medium", "high"):
                raise ValueError(f"Unknown motion group: {motion_group}")
            groups[sequence] = motion_group.lower()
    if not groups:
        raise ValueError(f"Motion manifest contains no rows: {motion_manifest}")

    method_data = {}
    centers = None
    if set(method_csvs) != required_methods:
        raise ValueError("Unexpected motion methods")
    for method, path in method_csvs.items():
        method_data[method], current = _read_metrics(path)
        if centers is not None and centers != current:
            raise ValueError(f"Motion center IDs or region counts differ: {method}")
        centers = current
    if paths.block_v1_root:
        if set(centers) != set(ids(test_manifest(paths, "Q30"))):
            raise ValueError("Motion centers differ from Q30 test manifest")
    for method, values in method_data.items():
        missing = sorted(set(groups) - values.keys())
        extra = sorted(values.keys() - set(groups))
        if missing or extra:
            raise ValueError(
                f"{method} sequence coverage differs from motion manifest: "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )

    regions = ("full", "blind", "interior", "depth_ge6")
    group_names = [group for group in ("low", "medium", "high") if group in groups.values()]
    rows = []
    for method, values in method_data.items():
        for group in group_names:
            sequences = [sequence for sequence, item_group in groups.items() if item_group == group]
            for region in regions:
                sse = sum(values[sequence][f"{region}_sse"] for sequence in sequences)
                count = sum(values[sequence][f"{region}_count"] for sequence in sequences)
                score = _psnr(sse, count)
                baseline_values = method_data[baseline_method]
                baseline_sse = sum(baseline_values[sequence][f"{region}_sse"] for sequence in sequences)
                baseline_count = sum(baseline_values[sequence][f"{region}_count"] for sequence in sequences)
                baseline_score = _psnr(baseline_sse, baseline_count)
                rows.append(
                    {
                        "motion_group": group,
                        "method": method,
                        "region": region,
                        "sequences": len(sequences),
                        "centers": sum(Path(image).parent.as_posix() in sequences for image in centers),
                        "pixels": int(count),
                        "psnr": score,
                        "baseline_method": baseline_method,
                        "baseline_psnr": baseline_score,
                        "gain_db": score - baseline_score
                        if math.isfinite(score) and math.isfinite(baseline_score)
                        else float("nan"),
                    }
                )

    sources = {method: {"metrics": str(path), "sha256": sha256(path)} for method, path in method_csvs.items()}
    video_modes = set()
    for method, path in method_csvs.items():
        meta = (
            path.with_name("summary.json")
            if path.name == "per_image_metrics.csv"
            else path.with_suffix(".json")
        )
        if not meta.is_file():
            raise FileNotFoundError(f"Missing provenance for {method}: {meta}")
        provenance = json.loads(meta.read_text())
        required = (
            "experiment_id",
            "model",
            "git_revision",
            "training_dataset",
            "checkpoint",
            "manifest",
            "protocol",
            "metrics_sha256",
        )
        if any(not provenance.get(k) for k in required) or provenance["model"] != method:
            raise ValueError(f"Incomplete or mismatched provenance for {method}: {meta}")
        if provenance["metrics_sha256"] != sources[method]["sha256"] or provenance.get("verification_only"):
            raise ValueError(f"Unverified or test-only metrics: {path}")
        if method in ("edvr", "basicvsrpp"):
            mode = provenance.get("adaptation", "unspecified")
            if mode != "unspecified":
                expected = {"none": "general", "block_v1_finetune": "block_v1"}.get(mode)
                if (
                    provenance["training_dataset"] != expected
                    or provenance.get("test_dataset") != "block_v1"
                    or provenance.get("severity") != "Q30"
                    or not provenance.get("checkpoint_sha256")
                ):
                    raise ValueError(f"Invalid Q30 adaptation provenance: {method}")
            video_modes.add(mode)
        sources[method]["provenance"] = provenance
    if len(video_modes) != 1 or (adaptation is not None and video_modes != {adaptation}):
        raise ValueError("Mixed or unverified video adaptation protocols")
    for row in rows:
        evidence = sources[row["method"]]["provenance"]
        row.update(
            training_dataset=evidence["training_dataset"],
            adaptation=evidence.get("adaptation", "unspecified"),
            checkpoint_sha256=evidence.get("checkpoint_sha256", ""),
        )
    sources["motion"] = {
        "manifest": str(motion_manifest),
        "observed_groups": group_names,
        "sha256": sha256(motion_manifest),
    }
    output = paths.results_root / "tables" / paths.run_id / digest(sources)[:16] / "Table_IX.csv"
    _write_table(output, rows)
    _atomic_json(output.with_suffix(".sources.json"), sources)
    return output


def _write_table(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"# {output.stem}",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "---|" * len(fields),
    ]

    def display(key, value):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return "pending"
        if isinstance(value, float):
            places = 2 if key.startswith("blind_operable") else 4 if key == "ssim" else 3
            return f"{value:.{places}f}"
        return str(value)

    for row in rows:
        lines.append("| " + " | ".join(display(k, row[k]) for k in fields) + " |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_tables(paths, adaptation="none"):
    """Immutable report per selection of measured summaries. Missing cells stay empty."""
    config = load_experiment_config()
    protocols = load_toml(TABLE_MATRIX_CONFIG)["protocols"]
    verification = config.get("verification_only", False)
    if adaptation not in ("none", "block_v1_finetune"):
        raise ValueError("Unknown adaptation")
    selected, comparable, sources, motion, checkpoints_by_model = {}, {}, {}, {}, {}
    for file in sorted((paths.results_root / "evaluation").rglob("summary.json")):
        item = json.loads(file.read_text())
        if item.get("run_id") != paths.run_id or item.get("verification_only") != verification:
            continue
        key, target = item["experiment_id"], item["severity"]
        if key in PHASE2 or item.get("experiment", {}).get("phase3_id"):
            continue
        exp = config["experiments"][key]
        if item.get("adaptation") != adaptation:
            continue
        if item["variant"] != exp.get("variant", "default"):
            continue
        expected_dataset = "block_v1" if target in SEVERITIES else target
        expected_train = exp["training_dataset"] if adaptation == "none" else "block_v1"
        if (
            item["training_dataset"] != expected_train
            or item["test_dataset"] != expected_dataset
            or item["model"] != exp["model"]
            or (exp["model"] == "trcm" and (target != "Q30" or adaptation != "none"))
            or (adaptation != "none" and target not in SEVERITIES)
        ):
            raise ValueError(f"Invalid training/test or adaptation provenance: {file}")
        identity = (item["checkpoint_sha256"], item["checkpoint"], item["selection"])
        if checkpoints_by_model.setdefault(key, identity) != identity:
            raise ValueError(f"Different checkpoints across test targets: {key}")
        for category, value in [
            (item["test_dataset"], item["ids_sha256"]),
            ((item["test_dataset"], target), item["manifest_sha256"]),
        ]:
            if comparable.setdefault(category, value) != value:
                raise ValueError(f"Inconsistent evaluation IDs/manifest: {file}")
        if item["split"] != "test" or sha256(item["manifest"]) != item["manifest_sha256"]:
            raise ValueError(f"Invalid test provenance: {file}")
        if (
            sha256(item["metrics"]) != item["metrics_sha256"]
            or sha256(item["pooled"]) != item["pooled_sha256"]
        ):
            raise ValueError(f"Metrics changed: {file}")
        if (key, target) in selected:
            raise ValueError(f"Ambiguous results for {key}/{target}. Use a distinct run ID")
        if item["model"] != "trcm":
            metric = config["selection"][item["training_dataset"]]
            if not item.get("selection") or any(
                info["metric"] != metric for info in item["selection"].values()
            ):
                raise ValueError(f"Selection strategy differs from current configuration: {file}")
        selected[key, target] = item
        sources[f"{key}/{target}"] = {
            "summary": str(file),
            **{
                field: item[field]
                for field in (
                    "training_dataset",
                    "test_dataset",
                    "adaptation",
                    "variant",
                    "severity",
                    "run_id",
                    "checkpoint_sha256",
                )
            },
            "sha256": sha256(file),
            "selection": item["selection"],
            "training_revision": item["training_revision"],
            "inference_revision": item["inference_revision"],
            "evaluation_revision": item["evaluation_revision"],
        }
        if target == "Q30" and item["model"] in ("edvr", "basicvsrpp"):
            motion[item["model"]] = Path(item["metrics"])
    folder = paths.results_root / "tables" / paths.run_id / adaptation / digest(sources)[:16]
    report = dict(
        adaptation=adaptation, sources=sources, verification_only=verification, incomplete=[], generated=[]
    )
    fields = dict(
        I=[
            "psnr",
            "ssim",
            "blind_mae",
            "blind_rmse",
            "blind_psnr",
            "blind_operable_rate_5",
            "blind_operable_rate_10",
            "blind_operable_rate_20",
        ],
        II=SEVERITIES,
        IV=protocols["block_v1_regions"][1:],
        V=protocols["block_v1_regions"],
        VIII=protocols["real_infrared_metrics"],
    )
    for number, columns in fields.items():
        if adaptation != "none" and number not in ("II", "IV"):
            continue
        records = []
        for key, exp in config["experiments"].items():
            if exp.get("phase2_id") or exp.get("phase3_id"):
                continue
            if (exp["model"] == "trcm") != (number == "V"):
                continue
            method = exp["name"] + (
                " (" + exp["variant"] + ")" if exp["model"] in ("edvr", "basicvsrpp") else ""
            )
            record = dict(method=method, experiment_id=key)
            checkpoints = set()
            for col in columns:
                target = {"I": "general", "II": col, "VIII": "real_ir"}.get(number, "Q30")
                source = selected.get((key, target))
                if source:
                    checkpoints.add(source["checkpoint_id"])
                record[col] = source["values"]["full" if number == "II" else col] if source else None
                if record[col] is None:
                    report["incomplete"].append(f"Table_{number}/{key}/{col}")
            if len(checkpoints) > 1:
                raise ValueError("Different checkpoints across severities")
            if checkpoints:
                record["checkpoint"] = next(iter(checkpoints))
                record["checkpoint_sha256"] = checkpoints_by_model[key][0]
                record["adaptation"] = adaptation
                record["training_dataset"] = exp["training_dataset"] if adaptation == "none" else "block_v1"
                records.append(record)
        if records:
            out = folder / f"Table_{number}.csv"
            _write_table(out, records)
            if verification:
                doc = out.with_suffix(".md")
                doc.write_text("**SOFTWARE TEST ONLY**\n\n" + doc.read_text())
            report["generated"].append(str(out))
    if paths.motion_reference_root:
        for model in ("spatial_res", "mtrc_net", "learned_direct"):
            motion[model] = paths.motion_reference_root / f"{model}.csv"
    if paths.motion_manifest and len(motion) == 5 and all(file.exists() for file in motion.values()):
        ix = evaluate_table_ix(paths, paths.motion_manifest, motion, adaptation=adaptation)
        report["generated"].append(str(ix))
    else:
        report["incomplete"].append("Table_IX: Q30 method CSVs or motion manifest missing")
    _atomic_json(folder / "report.json", report)
    return folder / "report.json"
