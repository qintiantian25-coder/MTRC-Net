"""Publish separate Phase 3 tables from verified evaluations, never mutate source runs."""

import csv
import math
from pathlib import Path

from ipt_experiments import evaluation, manifest, phase3, runner, settings
from ipt_experiments.training import _atomic_json, sha256

REGIONS = {
    "interior": "Interior",
    "depth_2_4": "Depth 2–4",
    "depth_4_6": "Depth 4–6",
    "depth_ge6": "Depth ≥6",
    "boundary": "Boundary",
}
ALL = {"full": "Full", "blind": "Blind", **REGIONS}
PROTOCOL = "Trainer_BlockV1.validate regions, FP32 predictions, pooled SSE"


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def location(base, root, target):
    return base / "evaluation" / root.relative_to(base / "runs") / "block_v1" / target


def validate(path, expected, checkpoints, after):
    item = phase3.read(path)
    if (
        not expected.items() <= item.items()
        or item["checkpoint"] != checkpoints
        or item["checkpoint_sha256"] != list(checkpoints.values())[-1]
        or item["test_dataset"] != "block_v1"
        or item["split"] != "test"
        or (after and item["protocol"] != PROTOCOL)
    ):
        raise ValueError(f"Wrong run, weights or protocol: {path}")
    artifacts = ["manifest", "metrics", "pooled"]
    if after:
        artifacts += ["per_sequence", "config_snapshot"]
    for field in artifacts:
        file = Path(item[field])
        if file.parent != path.parent or sha256(file) != item[field + "_sha256"]:
            raise ValueError(f"Modified evaluation artifact: {file}")
    listing = rows(item["manifest"])
    ids = manifest.ids(listing)
    detail = rows(item["metrics"])
    if (
        len(set(ids)) != len(ids)
        or len(ids) != item["images"]
        or sorted(ids) != manifest.ids(detail)
        or manifest.digest(ids) != item["ids_sha256"]
        or any(r["severity"] != item["severity"] for r in listing + detail)
    ):
        raise ValueError(f"Invalid image list: {path}")
    pooled = rows(item["pooled"])
    if after:
        actual = evaluation.pooled_regions(detail, ALL)
        if [{k: str(v) for k, v in r.items()} for r in actual] != pooled:
            raise ValueError(f"Invalid pooled statistics: {path}")
        sequences = {}
        for row in detail:
            sequences.setdefault(row["sequence"], []).append(row)
        expected_rows = [
            dict(sequence=name, severity=item["severity"], images=len(batch), **stat)
            for name, batch in sequences.items()
            for stat in evaluation.pooled_regions(batch, ALL)
        ]
        if [{k: str(v) for k, v in r.items()} for r in expected_rows] != rows(item["per_sequence"]):
            raise ValueError(f"Invalid sequence statistics: {path}")
    values = {r["region"]: float(r["pooled_psnr"]) if int(r["pixels"]) else None for r in pooled}
    if (
        set(values) != set(ALL)
        or values != item["values"]
        or any(v is not None and not math.isfinite(v) for v in values.values())
    ):
        raise ValueError(f"Inconsistent PSNR: {path}")
    return dict(
        path=str(path),
        sha256=sha256(path),
        **{
            k: item[k]
            for k in (
                "experiment_id",
                "run_id",
                "severity",
                "checkpoint",
                "protocol",
                "images",
                "manifest_sha256",
                "ids_sha256",
                "values",
                "metrics",
                "pooled",
                "manifest",
            )
        },
    )


def completed(paths, key, exp, test):
    root = paths.run(exp)
    status = phase3.read(root / "status.json")
    if status.get("state") != "completed" or status.get("evaluation_state") != "completed":
        return None
    if runner.require_complete(paths, exp) != status["sha256"]:
        raise ValueError(f"Modified weights: {root}")
    config = phase3.read(root / "config_snapshot.json")
    if config["experiment"] != exp or config["initialization"] != phase3.verify_source(exp):
        raise ValueError(f"Different training configuration: {root}")
    hashes = {str(p): status["sha256"][str(p)] for p in runner.weights(paths, exp)[0]}
    result = {}
    for target in manifest.SEVERITIES:
        expected = dict(
            experiment_id=key,
            run_id=paths.run_id,
            training_dataset="block_v1",
            adaptation="block_v1_finetune",
            verification_only=test,
            severity=target,
            images=1 if test else 461,
        )
        path = Path(status["evaluations"][target])
        if not path.is_relative_to(location(paths.results_root, root, target)):
            raise ValueError(f"Wrong evaluation directory: {path}")
        result[target] = validate(path, expected, hashes, True)
        if phase3.read(path.parent / "config_snapshot.json") != config:
            raise ValueError(f"Different snapshot: {path}")
    return result


def baseline(base, exp, target, test):
    directory = location(base, Path(exp["init_dir"]), target)
    files = list(directory.glob("best-*/test/*/summary.json"))
    if len(files) != 1:
        raise ValueError(f"Expected one General evaluation under {directory}, got {len(files)}")
    expected = dict(
        experiment_id=exp["source_experiment"],
        run_id=exp["source_run"],
        training_dataset="general",
        adaptation="none",
        verification_only=test,
        severity=target,
    )
    hashes = dict(zip(map(str, phase3.files(exp)), exp["hashes"], strict=True))
    return validate(files[0], expected, hashes, False)


def compare(method, before, after, region, **column):
    reasons = [k for k in ("protocol", "images", "manifest_sha256", "ids_sha256") if before[k] != after[k]]
    left, right = before["values"][region], after["values"][region]
    if left is None or right is None:
        reasons.append("empty region")
    return dict(
        Method=method,
        **column,
        Before=left,
        After=right,
        Gain=None if reasons else right - left,
        Reason=", ".join(reasons),
    )


def publish(folder, name, records, sources, test):
    paper = [{k: f"{v:.3f}" if isinstance(v, float) else v for k, v in row.items()} for row in records]
    _atomic_json(
        folder / f"{name}.json", dict(verification_only=test, full=records, paper=paper, sources=sources)
    )
    lines = [f"# {name}" + (" (verification only)" if test else ""), "", f"[Sources]({name}.json)", ""]
    for label, suffix, data in (("Paper", "_paper", paper), ("Full precision", "", records)):
        evaluation.write_csv(folder / f"{name}{suffix}.csv", data)
        lines += [f"## {label}", "", "| " + " | ".join(data[0]) + " |", "|" + "---|" * len(data[0])]
        lines.extend(
            "| " + " | ".join(str(v) if v is not None else "" for v in row.values()) + " |" for row in data
        )
        lines.append("")
    (folder / f"{name}.md").write_text("\n".join(lines))


def generate(paths):
    cfg = settings.load_experiment_config()
    test = cfg.get("verification_only", False)
    base = paths.results_root
    if test:
        if not cfg["phase3_smoke"]["fixture_weights"]:
            raise ValueError("Do not compare a reduced smoke to a real General test")
        base = Path(cfg["phase3_smoke"]["source_root"])
    sources, training, ids, manifests = {}, {}, set(), {}
    tables = dict(Table_II=[], Table_IV=[], Before_After=[], Q30_Before_After=[])
    for key in phase3.MATRIX:
        exp = runner.prepare(key, paths)
        method = exp["method"]
        after = completed(paths, key, exp, test)
        if not after:
            raise ValueError(f"Unfinished evaluation: {key}")
        training[key] = phase3.training_report(paths.run(exp), exp)
        before = {}
        for q, item in after.items():
            ids.add(item["ids_sha256"])
            if len(ids) != 1 or manifests.setdefault(q, item["manifest_sha256"]) != item["manifest_sha256"]:
                raise ValueError(f"Different Phase 3 test lists: {method}/{q}")
            before[q] = baseline(base, exp, q, test)
            tables["Before_After"].append(compare(method, before[q], item, "full", Severity=q))
        sources[method] = dict(before=before, after=after)
        tables["Table_II"].append(dict(Method=method, **{q: a["values"]["full"] for q, a in after.items()}))
        tables["Table_IV"].append(
            dict(Method=method, **{v: after["Q30"]["values"][k] for k, v in REGIONS.items()})
        )
        tables["Q30_Before_After"].extend(
            compare(method, before["Q30"], after["Q30"], k, Region=v) for k, v in ALL.items()
        )
    folder = paths.results_root / "tables" / paths.run_id / "phase3" / manifest.digest(sources)[:16]
    report = folder / "report.json"
    if report.exists():
        saved = phase3.read(report)
        if (
            saved["sources"] != sources
            or saved["training"] != training
            or saved["verification_only"] != test
            or len(saved["artifacts"]) != 4 * len(tables)
            or any(sha256(folder / name) != digest for name, digest in saved["artifacts"].items())
        ):
            raise ValueError(f"Existing report changed: {report}")
        print(folder, "Verified existing tables. Excluded gains:", len(saved["excluded_gains"]))
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        publish(folder, name, data, sources, test)
    mismatches = [r for data in tables.values() for r in data if r.get("Reason")]
    _atomic_json(
        folder / "report.json",
        dict(
            verification_only=test,
            run_id=paths.run_id,
            training=training,
            sources=sources,
            excluded_gains=mismatches,
            artifacts={p.name: sha256(p) for name in tables for p in folder.glob(name + "*") if p.is_file()},
        ),
    )
    print(folder, "Excluded gains:", len(mismatches))
    return folder
