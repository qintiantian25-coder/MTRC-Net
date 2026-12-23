"""Per-stage validation winners. Publish one immutable checkpoint per winning epoch."""

import json
import math
import os
import shutil
from decimal import Decimal
from pathlib import Path

from .settings import SELECTION_METRICS

NAMES = dict(zip(SELECTION_METRICS, ("best_val_mae.pt", "best_val_full_psnr.pt", "best_val_blind_psnr.pt")))


def _publish(source, target):
    # last.pt is always replaced atomically. Existing links keep their original epoch.
    tmp = target.with_suffix(".pt.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def stage_policy(exp, stage="training"):
    """Resolve independent bounds for each external stage, including bounded software tests."""
    suffix = "" if stage == "training" else "_" + stage
    maximum = exp["epochs" + suffix]
    minimum = exp["min_epochs" + suffix]
    # Explicit smoke and fine-tuning budgets can be shorter than the General minimum.
    return dict(exp["early_stopping"], min_epochs=min(minimum, maximum), max_epochs=maximum)


def _decision(policy, epoch, reference_epoch):
    bad = epoch - reference_epoch
    reason = None
    if epoch == policy["max_epochs"]:
        # The first observation is a baseline, never evidence of a recent gain.
        recent = reference_epoch > 1 and bad < policy["recent_epochs"]
        reason = "potentially_not_converged" if recent else "max_epochs_reached"
    elif not policy.get("fixed_budget") and epoch >= policy["min_epochs"] and bad >= policy["patience"]:
        reason = "early_stopping"
    return dict(bad_epochs=bad, stopped=reason == "early_stopping", stop_reason=reason, actual_epochs=epoch)


def _gain(policy, value, reference):
    # Compare decimal scores so a gain of exactly 0.01 dB never rounds up to a reset.
    delta = Decimal(str(value)) - Decimal(str(reference))
    return delta if policy["mode"] == "max" else -delta


def advance(stop, policy, metric, value, epoch):
    """Accumulate small gains from the last significant reference, starting with epoch one."""
    if metric != policy["monitor"] or not math.isfinite(value):
        raise ValueError("Invalid early stopping observation")
    if epoch != stop.get("actual_epochs", 0) + 1 or stop.get("stop_reason") or epoch > policy["max_epochs"]:
        raise ValueError("Unexpected early stopping epoch")
    if not stop:
        stop.update(policy, reference=value, reference_epoch=epoch, best_value=value, best_epoch=epoch)
    else:
        if _gain(policy, value, stop["reference"]) > Decimal(str(policy["min_delta"])):
            stop.update(reference=value, reference_epoch=epoch)
        if _gain(policy, value, stop["best_value"]) > 0:
            stop.update(best_value=value, best_epoch=epoch)
    stop.update(_decision(policy, epoch, stop["reference_epoch"]))


def _valid_stop(meta, policy):
    stop = meta.get("early_stopping")
    last = meta["last"]["epoch"]
    best = meta["winners"][policy["monitor"]]
    if not isinstance(stop, dict) or any(stop.get(key) != value for key, value in policy.items()):
        return False
    ref = stop.get("reference_epoch")
    if type(ref) is not int or not 1 <= ref <= best["epoch"] <= last <= policy["max_epochs"]:
        return False
    if stop.get("best_epoch") != best["epoch"] or stop.get("best_value") != best["value"]:
        return False
    if not isinstance(stop.get("reference"), (float, int)) or not math.isfinite(stop["reference"]):
        return False
    gap = _gain(policy, best["value"], stop["reference"])
    if not 0 <= gap <= Decimal(str(policy["min_delta"])) or (gap == 0) != (ref == best["epoch"]):
        return False
    if last > max(policy["min_epochs"], ref + policy["patience"]):
        return False
    decision = _decision(policy, last, ref)
    return all(key in stop and stop[key] == value for key, value in decision.items())


def finished(meta, budget, policy):
    return (
        budget == policy["max_epochs"]
        and _valid_stop(meta, policy)
        and meta["early_stopping"]["stop_reason"] is not None
    )


def save(folder: Path, state, record, winners, metric, snapshot_hash, stop):
    from .training import _atomic_json, _save_checkpoint, sha256

    epoch = state["epoch"] + 1
    improved = []
    for key in NAMES:
        value = record[key]
        if not math.isfinite(value):
            raise FloatingPointError(f"Invalid {key}")
        if key not in winners or (
            value < winners[key]["value"] if key == "val_full_mae" else value > winners[key]["value"]
        ):
            improved.append(key)
    policy = stage_policy(state["experiment_config"], record.get("stage", "training"))
    monitor = policy["monitor"]
    advance(stop, policy, monitor, record[monitor], epoch)
    record.update(stop, early_stopped=stop["stopped"])
    state["early_stopping"] = stop.copy()
    state.update(selection_metric=metric, config_sha256=snapshot_hash, validation=dict(record))
    last = folder / "last.pt"
    _save_checkpoint(last, state)
    digest = sha256(last)
    for key in improved:
        _publish(last, folder / NAMES[key])
        winners[key] = dict(epoch=epoch, value=record[key], file=NAMES[key], sha256=digest)
    if metric in improved:
        _publish(folder / NAMES[metric], folder / "best.pt")
    result = dict(
        metric=metric,
        selected=winners[metric],
        winners=winners,
        early_stopping=state["early_stopping"],
        config_sha256=snapshot_hash,
        last=dict(epoch=epoch, sha256=digest),
    )
    _atomic_json(folder / "selection.json", result)
    return result


def verify(folder, metric, snapshot_hash, policy):
    from .training import sha256

    meta = json.loads((folder / "selection.json").read_text())
    winners = meta["winners"]
    if (
        meta["metric"] != metric
        or meta["config_sha256"] != snapshot_hash
        or set(winners) != set(NAMES)
        or meta["selected"] != winners[metric]
    ):
        raise ValueError(f"Validation selection or snapshot mismatch: {folder}")
    expected = {"last.pt": meta["last"]["sha256"], "best.pt": winners[metric]["sha256"]}
    for key, name in NAMES.items():
        entry = winners[key]
        if (
            entry["file"] != name
            or not 1 <= entry["epoch"] <= meta["last"]["epoch"]
            or not math.isfinite(entry["value"])
        ):
            raise ValueError(f"Invalid winner {key}: {folder}")
        expected[name] = entry["sha256"]
    if not _valid_stop(meta, policy):
        raise ValueError(f"Invalid early stopping record: {folder}")
    by_inode = {}
    for name, digest in expected.items():
        path = folder / name
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode not in by_inode:
            by_inode[inode] = sha256(path)
        if by_inode[inode] != digest:
            raise ValueError(f"Modified validation checkpoint: {path}")
    return meta, {str(folder / name): value for name, value in expected.items()}


def report(root, exp):
    from .training import sha256

    snapshot_hash = sha256(root / "config_snapshot.json")
    stages = ("stage1", "stage2") if exp["model"] == "wbtsn" else ("",)
    reports, hashes = {}, {}
    for stage in stages:
        folder = root / stage
        label = stage or "training"
        meta, files = verify(folder, exp["selection_metric"], snapshot_hash, stage_policy(exp, label))
        reports[label] = meta
        hashes.update(files)
        hashes[str(folder / "selection.json")] = sha256(folder / "selection.json")
    return reports, hashes
