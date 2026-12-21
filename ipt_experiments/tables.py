from __future__ import annotations

import csv
from pathlib import Path

from .settings import Paths, TABLE_MATRIX_CONFIG, load_toml


TABLE_COUNTS = {
    "I": 32,
    "II": 16,
    "IV": 20,
    "V": 12,
    "VIII": 24,
}

_FIELDS = ("table", "slot", "experiment", "dataset", "severity", "metric", "value", "status")


def _write_table(path: Path, table_name: str, slots: int) -> list[dict[str, str]]:
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    rows = [
        {
            "table": table_name,
            "slot": f"{table_name}-{index:02d}",
            "experiment": "",
            "dataset": "",
            "severity": "",
            "metric": "",
            "value": "",
            "status": "UNCONFIGURED",
        }
        for index in range(1, slots + 1)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    markdown_path = path.with_suffix(".md")
    lines = [
        f"# Table {table_name} result slots",
        "",
        "Unconfigured rows are placeholders, not measured results. Fill the matrix and rerun evaluation.",
        "",
        "| Slot | Experiment | Dataset | Severity | Metric | Value | Status |",
        "|---|---|---|---|---|---:|---|",
    ]
    lines.extend(
        f"| {r['slot']} | — | — | — | — | — | {r['status']} |" for r in rows
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def generate_table_templates(paths: Paths) -> dict[str, int]:
    config = load_toml(TABLE_MATRIX_CONFIG)
    output_dir = paths.results_root / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for table_name, count in TABLE_COUNTS.items():
        rows = _write_table(output_dir / f"table_{table_name.lower()}.csv", table_name, int(count))
        counts[table_name] = len(rows)

    table_ix = config["table_ix"]
    ix_rows = [
        {
            "table": "IX",
            "slot": f"IX-{group}",
            "experiment": "",
            "dataset": "",
            "severity": group,
            "metric": f"{table_ix['default_metric']}: {table_ix['gain_formula']}",
            "value": "",
            "status": table_ix["motion_source"],
        }
        for group in table_ix["groups"]
    ]
    ix_path = output_dir / "table_ix.csv"
    if ix_path.is_file():
        with ix_path.open(encoding="utf-8", newline="") as stream:
            counts["IX"] = len(list(csv.DictReader(stream)))
    else:
        with ix_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=_FIELDS)
            writer.writeheader()
            writer.writerows(ix_rows)
        md_lines = [
            "# Table IX result slots",
            "",
            "Motion grouping and gains are not measured until a server-side sequence-group manifest and metric are configured.",
            "",
            "| Motion group | Experiment | Metric / gain | Value | Status |",
            "|---|---|---|---:|---|",
        ]
        md_lines.extend(
            f"| {row['severity']} | — | {row['metric']} | — | {row['status']} |" for row in ix_rows
        )
        ix_path.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        counts["IX"] = len(ix_rows)
    return counts


def evaluate_table_ix(
    paths: Paths,
    baseline_experiment: str,
    target_experiments: list[str],
    metric: str,
    motion_manifest: Path | None = None,
) -> Path:
    if metric not in {"psnr", "ssim", "mae", "blind_mae", "blind_psnr"}:
        raise ValueError(f"Unsupported Table IX metric: {metric}")
    manifest_path = motion_manifest or paths.results_root / "tables" / "motion_groups.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Motion grouping is SERVER_ONLY until a sequence manifest exists: {manifest_path}"
        )

    def load_sequence_values(experiment_id: str) -> dict[str, float]:
        path = paths.results_root / "evaluation" / experiment_id / "test" / "full_precision.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Run evaluation before Table IX aggregation: {path}")
        values: dict[str, list[float]] = {}
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                text = row.get(metric, "")
                if not text:
                    continue
                try:
                    value = float(text)
                except ValueError:
                    continue
                if value == value and abs(value) != float("inf"):
                    values.setdefault(row["sequence"], []).append(value)
        return {key: sum(group) / len(group) for key, group in values.items()}

    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            sequence = row.get("sequence", "").strip()
            motion_group = row.get("motion_group", "").strip()
            if not sequence or not motion_group:
                raise ValueError("Motion manifest requires non-empty sequence,motion_group columns")
            groups[sequence] = motion_group
    if not groups:
        raise ValueError(f"Motion manifest contains no sequence groups: {manifest_path}")

    baseline = load_sequence_values(baseline_experiment)
    all_experiments = {key: load_sequence_values(key) for key in target_experiments}
    higher_is_better = metric in {"psnr", "ssim", "blind_psnr"}
    rows = []
    for experiment_id, values in all_experiments.items():
        by_group: dict[str, list[tuple[float, float]]] = {}
        for sequence, motion_group in groups.items():
            if sequence in baseline and sequence in values:
                by_group.setdefault(motion_group, []).append((baseline[sequence], values[sequence]))
        for motion_group, pairs in sorted(by_group.items()):
            baseline_value = sum(pair[0] for pair in pairs) / len(pairs)
            target_value = sum(pair[1] for pair in pairs) / len(pairs)
            gain = target_value - baseline_value if higher_is_better else baseline_value - target_value
            rows.append({
                "motion_group": motion_group,
                "baseline_experiment": baseline_experiment,
                "experiment": experiment_id,
                "metric": metric,
                "sequences": len(pairs),
                "baseline_value": f"{baseline_value:.10g}",
                "target_value": f"{target_value:.10g}",
                "gain": f"{gain:.10g}",
            })
    if not rows:
        raise ValueError("No matching evaluated sequences were found in the motion manifest")

    output = paths.results_root / "tables" / "table_ix.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "# Table IX — motion groups and gains",
        "",
        f"Metric: `{metric}`; positive gain means improvement. Baseline: `{baseline_experiment}`.",
        "",
        "| Motion group | Experiment | Sequences | Baseline | Target | Gain |",
        "|---|---|---:|---:|---:|---:|",
    ]
    markdown.extend(
        f"| {r['motion_group']} | {r['experiment']} | {r['sequences']} | "
        f"{r['baseline_value']} | {r['target_value']} | {r['gain']} |" for r in rows
    )
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return output
