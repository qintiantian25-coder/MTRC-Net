"""Per-stage validation winners. Publish one immutable checkpoint per winning epoch."""

import json
import math
import os
import shutil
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


def advance(stop, policy, metric, value, epoch):
    """Patience is stage-local and independent of the three strict score rankings."""
    delta = policy["min_delta"]
    lower = metric == "val_full_mae"
    if not stop or (value < stop["reference"] - delta if lower else value > stop["reference"] + delta):
        stop.update(reference=value, reference_epoch=epoch)
    bad = epoch - stop["reference_epoch"]
    stop.update(bad_epochs=bad, stopped=bad >= policy["patience"])


def finished(meta, budget, policy):
    last = meta["last"]["epoch"]
    stop = meta["early_stopping"]
    if not 1 <= last <= budget:
        return False
    if not stop:
        return last == budget
    if not policy or not 1 <= stop["reference_epoch"] <= last:
        return False
    bad = last - stop["reference_epoch"]
    if bad != stop["bad_epochs"] or stop["stopped"] != (bad >= policy["patience"]):
        return False
    return last == budget or stop["stopped"]


def save(folder: Path, state, record, winners, metric, snapshot_hash, stop=None):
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
    if stop is not None:
        advance(stop, state["experiment_config"]["early_stopping"], metric, record[metric], epoch)
        record.update(bad_epochs=stop["bad_epochs"], early_stopped=stop["stopped"])
    state["early_stopping"] = dict(stop or {})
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


def verify(folder, metric, snapshot_hash):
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
        meta, files = verify(folder, exp["selection_metric"], snapshot_hash)
        reports[stage or "training"] = meta
        hashes.update(files)
        hashes[str(folder / "selection.json")] = sha256(folder / "selection.json")
    return reports, hashes
