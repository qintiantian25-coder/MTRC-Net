"""Offline cross-check of a sealed output directory. No model or dataset reads."""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import a_assets as assets
import a_metrics as metrics
from a_assets import read, sha256
from a_metrics import REGIONS, check, eq
from a_report import report
from ipt_experiments import manifest


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def recheck(directory, entry, ids, counts, shared):
    loaded = read(directory / "loaded.json")
    check(
        entry.items() <= loaded.items()
        and loaded["strict_tensor_match"]
        and not loaded["missing"]
        and not loaded["unexpected"],
        "Load mismatch",
    )
    score = read(directory / "score.json")
    check(score["sha256"] == entry["sha256"] and score["epoch"] == entry["epoch"], "Score identity")
    frames = csv_rows(directory / "frames.csv")
    check([v["image"] for v in frames] == ids, "Unexpected validation frames")
    samples = csv_rows(directory / "per_image_regions.csv")
    check([(v["image"], v["region"]) for v in samples] == [(i, r) for i in ids for r in REGIONS], "Row order")
    for i, r in enumerate(frames):
        fixed = [r[k] for k in ("input", "gt", "blind", "Y_Res", "M_b", "B_pred")]
        check(fixed == shared.setdefault(i, fixed), "Differences in frozen outputs or inputs")
    with np.load(directory / "deep_pixels.npz", allow_pickle=False) as deep:
        raw = {k: deep[k] for k in deep.files}
    idx = raw["frame_index"]
    check(
        len(idx) == counts["all"]["depth_ge6"] and int(idx.min()) >= 0 and int(idx.max()) < len(frames),
        "Deep frame indices",
    )
    check(
        [int(r["pixels"]) for r in samples if r["region"] == metrics.DEEP]
        == np.bincount(idx, minlength=len(frames)).tolist(),
        "Deep pixel counts",
    )
    for scope in ("all", "001", "002"):
        group = [i for i, r in enumerate(frames) if scope == "all" or r["sequence"] == scope]
        eq(
            math.fsum(float(frames[i]["val_L_TRC"]) for i in group) / len(group),
            score["val_trc"][scope],
            "Recomputed val_L_TRC",
        )
        for offset, region in enumerate(REGIONS):
            lines = [samples[i * len(REGIONS) + offset] for i in group]
            row = score["regions"][scope][region]
            check(row["pixels"] == counts[scope][region], "Region count mismatch")
            keys = ["pixels", "on_pixels", "raw_on_pixels", "off_pixels", "clipped_pixels", "center_pixels"]
            keys.extend(
                p + suffix
                for p in ("net", "res")
                for suffix in ("_sse", "_on_sse", "_off_sse", "_center_sse", "_outer_sse")
            )
            for key in keys:
                eq(math.fsum(float(r[key]) for r in lines), row[key], f"{scope}/{region}/{key}")
            for prefix in ("net", "res"):
                if row["pixels"]:
                    eq(
                        10 * math.log10(255**2 / max(row[prefix + "_sse"] / row["pixels"], 1e-12)),
                        row[prefix + "_psnr"],
                        "Recomputed pooled PSNR",
                    )
            eq(row["net_off_sse"], row["res_off_sse"], "Gate off error")
        m = np.isin(idx, group)
        tail = metrics.deep_stats({k: v[m] for k, v in raw.items()}, score["regions"][scope])
        for key, x in tail.items():
            y = score["deep"][scope][key]
            if x is None or y is None:
                check(x == y, "Unexpected missing tail statistic")
            else:
                eq(x, y, key)
    e2 = np.square(raw["net"].astype(np.float64) * 255 - raw["gt"])
    worst = np.argsort(-e2, kind="stable")[: (len(idx) + 99) // 100]
    actual = csv_rows(directory / "worst_1pct.csv")
    for i, row in zip(worst, actual, strict=True):
        check(
            (ids[idx[i]], int(raw["y"][i]), int(raw["x"][i])) == (row["image"], int(row["y"]), int(row["x"])),
            "Tail pixel identity",
        )
        eq(float(e2[i]), float(row["sse"]), "Tail pixel SSE")
    return score


def verify(out):
    check(not (out / "FAILED.json").exists(), "Failed run")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=out, check=True)
    status = read(out / "status.json")
    p = read(out / "preregistered.json")
    check(
        not p["preflight"] and status["state"] == "completed" and status["optimizer_steps"] == 0,
        "Not a completed audit",
    )
    check(p["code"]["head"] == assets.CODE and p["audit"]["run_id"] == assets.RUN, "Wrong version")
    check(p["code"]["package"] == {f.name: sha256(f) for f in assets.PACKAGE.glob("*.py")}, "Changed package")
    ids = manifest.ids(csv_rows(out / "validation_manifest.csv"))
    check(manifest.digest(ids) == assets.VAL_IDS and len(ids) == 316, "Center IDs")
    check(
        manifest.digest(read(out / "val_manifest.json")) == p["validation"]["val_sha256"],
        "Validation manifest",
    )
    entries = p["audit"]["checkpoints"]
    check(
        list(entries) in (["H0", "E1", "E10"], ["H0", "E1", "E5", "E10"])
        and status["forward_count"] == 316 * len(entries),
        "Incomplete candidates",
    )
    check(entries["H0"]["sha256"] == assets.STAGE3_SHA256, "H0 identity")
    check(p["validation"]["region_counts"]["all"] == assets.REG_COUNTS, "Geometry")
    shared = {}
    results = {
        k: recheck(out / k, v, ids, p["validation"]["region_counts"], shared) for k, v in entries.items()
    }
    choice = metrics.decide(results)
    choice.update(
        selected_sha256=results[choice["selected"]]["sha256"] if choice["selected"] else None,
        reference_sha256=results["E1"]["sha256"],
        preregistered_sha256=sha256(out / "preregistered.json"),
    )
    check(choice == read(out / "decision.json"), "Invalid decision")
    check(
        (out / "EXPERIMENT_A_AUDIT.md").read_text() == report(p, results, choice),
        "Report does not match scores",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    verify(directory)
    print("VERIFIED", directory)
