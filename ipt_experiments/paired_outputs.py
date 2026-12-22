"""Paired Exp07 statistics on unquantized outputs. No model calls in scoring."""

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluation import (
    _ground_truth_blind_mask,
    _psnr_from_sse,
    _read_gray,
    _region_masks,
    write_csv,
)
from .training import _atomic_json, sha256

NODES = {
    "input": ("Input", "degraded center frame (uint8)"),
    "spatial_res": ("Spatial Res", "Y_Res = clamp(R_raw, 0, 1)"),
    "full": ("MTRC-Net", "Y_final = clamp(Y_Res + M_b * Delta_T, 0, 1)"),
}
DEPTH = ("depth_2_4", "depth_4_6", "depth_ge6")


def masks_for(blind):
    masks = dict(_region_masks(blind), non_blind=~blind)
    if any(m.shape != blind.shape or m.dtype != bool for m in masks.values()):
        raise ValueError("Invalid region mask")
    if any((m & ~blind).any() for k, m in masks.items() if k not in ("full", "non_blind")):
        raise ValueError("Blind subregion exceeds blind mask")
    partitions = {"full": ("blind", "non_blind"), "blind": ("boundary", "interior")}
    depth = sum(masks[k].astype(np.uint8) for k in DEPTH)
    if depth.max() > 1:
        raise ValueError("Overlapping depth bands")
    # The official Interior gate has a component area condition as well as a depth condition.
    if np.array_equal(depth, masks["interior"]):
        partitions["interior"] = DEPTH
    for parent, children in partitions.items():
        if not np.array_equal(sum(masks[k].astype(np.uint8) for k in children), masks[parent]):
            raise ValueError(f"Region partition mismatch for {parent}")
    return masks, partitions


def region_sums(prediction, gt, masks, partitions):
    error2 = np.square(prediction - gt, dtype=np.float64)
    stats = {key: (int(m.sum()), float(error2[m].sum(dtype=np.float64))) for key, m in masks.items()}
    for parent, children in partitions.items():
        n, sse = stats[parent]
        if sum(stats[k][0] for k in children) != n or not math.isclose(
            math.fsum(stats[k][1] for k in children), sse, rel_tol=1e-12
        ):
            raise ValueError(f"Region statistics mismatch for {parent}")
    return stats


def pool(samples, **labels):
    totals = {
        key: (sum(s[key][0] for s in samples), math.fsum(s[key][1] for s in samples)) for key in samples[0]
    }
    n, total = totals["full"]
    return [
        dict(
            **labels,
            region=k,
            pixels=count,
            sse=sse,
            mse=sse / count if count else None,
            psnr=_psnr_from_sse(sse, count) if count else None,
            pixel_ratio=count / n,
            sse_ratio=sse / total if total else None,
        )
        for k, (count, sse) in totals.items()
    ]


def gain_rows(spatial, full):
    for a, b in zip(spatial, full, strict=True):
        keys = {k: a[k] for k in ("severity", "sequence", "image", "region", "pixels") if k in a}
        if any(b[k] != v for k, v in keys.items()):
            raise ValueError("Unpaired region statistics")
        reduction = a["sse"] - b["sse"]
        yield dict(
            **keys,
            spatial_res_psnr=a["psnr"],
            full_psnr=b["psnr"],
            psnr_gain_db=b["psnr"] - a["psnr"] if a["pixels"] else None,
            sse_reduction=reduction,
            relative_sse_reduction=reduction / a["sse"] if a["sse"] else None,
        )


def read_prediction(root, name, gt):
    raw = np.load(root / "float" / (name + ".npy"), allow_pickle=False)
    if (
        raw.shape != gt.shape
        or raw.dtype != np.float32
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 1
    ):
        raise ValueError(f"Invalid FP32 prediction: {root}/{name}")
    png = _read_gray(root / "predictions" / name)
    if not np.array_equal(png, np.rint(raw * 255).astype(np.uint8)):
        raise ValueError(f"Raw/PNG mismatch: {name}")
    return raw.astype(np.float64) * 255


def score_pair(out, rows, meta):
    severity = meta["severity"]
    samples = {node: defaultdict(list) for node in NODES}
    images = {node: [] for node in NODES}
    cache = {}
    depth_closed = 0
    for row in rows:
        name, seq = row["image"], row["sequence"]
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        blind = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1], Path(name), row["center_frame"], *gt.shape, cache
        )
        masks, partitions = masks_for(blind)
        depth_closed += int("interior" in partitions)
        for node in NODES:
            pred = read_prediction(out / node, name, gt)
            if node == "input":
                source = _read_gray(Path(row["input_path"]))
                if not np.array_equal(np.rint(pred), source):
                    raise ValueError(f"Input baseline mismatch: {name}")
                pred = source.astype(np.float64)
            stats = region_sums(pred, gt, masks, partitions)
            samples[node][seq].append(stats)
            images[node].extend(pool([stats], severity=severity, sequence=seq, image=name))
    sequences, pooled = {}, {}
    for node, (method, source) in NODES.items():
        folder = out / node
        groups = samples[node]
        sequences[node] = [
            r for seq, group in groups.items() for r in pool(group, severity=severity, sequence=seq)
        ]
        pooled[node] = pool([s for group in groups.values() for s in group], severity=severity)
        files = {}
        for field, name, records in (
            ("manifest", "manifest", rows),
            ("metrics", "per_image_metrics", images[node]),
            ("per_sequence", "per_sequence_metrics", sequences[node]),
            ("pooled", "pooled_metrics", pooled[node]),
        ):
            path = folder / f"{name}.csv"
            write_csv(path, records)
            files[field], files[field + "_sha256"] = str(path), sha256(path)
        _atomic_json(
            folder / "summary.json",
            dict(
                **meta,
                **files,
                output=node,
                method=method,
                output_node=source,
                protocol="original_fp32, no tiling, float64 SSE, pooled PSNR"
                if node != "input"
                else "uint8 input, float64 SSE, pooled PSNR",
                depth_partition_images=depth_closed,
                values={r["region"]: r["psnr"] for r in pooled[node]},
            ),
        )
    hashes = {}
    for name, data in (("per_image", images), ("per_sequence", sequences), ("pooled", pooled)):
        path = out / f"{name}_gains.csv"
        write_csv(path, list(gain_rows(data["spatial_res"], data["full"])))
        hashes[path.name] = sha256(path)
    _atomic_json(
        out / "paired.json",
        dict(
            ids_sha256=meta["ids_sha256"],
            checkpoint_sha256=meta["checkpoint_sha256"],
            summaries={node: sha256(out / node / "summary.json") for node in NODES},
            gains=hashes,
        ),
    )
    return out / "paired.json"
