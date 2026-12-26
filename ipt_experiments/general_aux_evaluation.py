"""Score a sealed Exp10 winner. This module is not used for training or selection."""

import csv
import math
from collections import Counter

import cv2
import numpy as np
import torch

from inference.mtrc_inference import infer_window
from . import manifest, paired_outputs
from .evaluation import write_csv
from .phase4_data import Frames, TARGETS
from .phase4_init import require, read, METRIC, frozen, check_state
from .general_aux_metrics import check_output, raw_image, general_row, general_summary, uint8
from .training import _atomic_json, sha256

LABELS = {k: v[0] for k, v in paired_outputs.NODES.items()}
FIELDS = {
    "PSNR": "psnr",
    "SSIM": "ssim",
    "Blind MAE": "blind_mae",
    "Blind RMSE": "blind_rmse",
    "Blind PSNR": "blind_psnr",
    **{f"Blind OR@{t}": f"blind_operable_rate_{t}" for t in (5, 10, 20)},
}
DEPTH = {
    "Interior": "interior",
    "Depth 2–4": "depth_2_4",
    "Depth 4–6": "depth_4_6",
    "Depth ≥6": "depth_ge6",
    "Boundary": "boundary",
}


def topology(masks):
    bands = sum(masks[k].astype(np.uint8) for k in paired_outputs.DEPTH)
    area = masks["interior"]
    return dict(
        depth_overlap=int((bands > 1).sum()),
        depth_outside_interior=int(((bands > 0) & ~area).sum()),
        interior_uncovered=int(((bands == 0) & area).sum()),
        depth_boundary_overlap=int(((bands > 0) & masks["boundary"]).sum()),
        **{k + "_empty": int(not v.any()) for k, v in masks.items()},
    )


def save_prediction(out, name, raw):
    fp = out / "float" / (name + ".npy")
    png = out / "predictions" / name
    for path in (fp, png):
        path.parent.mkdir(parents=True, exist_ok=True)
    with fp.open("xb") as stream:
        np.save(stream, raw, allow_pickle=False)
    require(cv2.imwrite(str(png), uint8(raw)), "Prediction write failed")
    return dict(image=name, raw_sha256=sha256(fp), png_sha256=sha256(png))


def general_gains(data):
    for a, b in zip(data["spatial_res"], data["full"], strict=True):
        require(a.get("image") == b.get("image") and a["sequence"] == b["sequence"], "Unpaired image")
        record = {k: a[k] for k in ("image", "sequence", "blind_count") if k in a}
        for key in (*FIELDS.values(), "full_sse", "blind_sse"):
            record["delta_" + key] = (
                b[key] - a[key] if all(v is not None and math.isfinite(v) for v in (a[key], b[key])) else None
            )
        yield record


@torch.inference_mode()
def target_scores(model, cfg, rows, target, device, out, meta, shape=(512, 640)):
    out.mkdir(parents=True, exist_ok=False)
    ds = Frames(rows)
    model.eval()
    records = {k: [] for k in LABELS}
    links = []
    layout = []
    write_csv(out / "manifest.csv", rows)
    for i in range(len(rows)):
        x, y, mask, name = ds[i]
        require(tuple(y.shape[1:]) == shape and x.shape == (1, 5, *shape), "Wrong full resolution")
        prediction = infer_window(model, x.unsqueeze(0).to(device), "original_fp32", cfg)
        check_output(prediction)
        gt = uint8(y[0].numpy())
        blind = mask[0].numpy()
        if target != "general":
            layout.append(dict(image=name, **topology(paired_outputs.masks_for(blind)[0])))
        for node, raw in (
            ("input", x[0, 2].numpy()),
            ("spatial_res", raw_image(prediction["Y_Res"])),
            ("full", raw_image(prediction["Y_final"])),
        ):
            links.append(dict(output=node, **save_prediction(out / node, name, raw)))
            if target == "general":
                records[node].append(general_row(name, raw, gt, blind))
        if i % 50 == 0 or i + 1 == len(rows):
            print(f"{target} {i + 1}/{len(rows)}", flush=True)
    write_csv(out / "predictions_sha256.csv", links)
    if target == "general":
        overall = {}
        for node, images in records.items():
            overall[node] = general_summary(images)
            write_csv(out / node / "per_image_metrics.csv", images)
            write_csv(out / node / "per_sequence_metrics.csv", overall[node])
            _atomic_json(
                out / node / "summary.json",
                dict(
                    **meta,
                    output=node,
                    method=LABELS[node],
                    protocol="uint8 mean image PSNR/SSIM, pooled blind errors and OR (%)",
                    values=overall[node][-1],
                ),
            )
        for name, data in (("per_image", records), ("per_sequence", overall)):
            write_csv(out / (name + "_gains.csv"), list(general_gains(data)))
    else:
        write_csv(out / "regions_check.csv", layout)
        totals = Counter()
        for item in layout:
            totals.update({k: v for k, v in item.items() if k != "image"})
        _atomic_json(
            out / "regions_check.json",
            dict(
                counts=totals,
                definition="Interior requires component area >=21 and depth >=2. Bands only require depth. No reclassification.",
                equal=not (totals["depth_outside_interior"] or totals["interior_uncovered"]),
                disjoint=not totals["depth_overlap"],
                overlaps_boundary=bool(totals["depth_boundary_overlap"]),
            ),
        )
        paired_outputs.score_pair(out, rows, meta)
    _atomic_json(
        out / "target.json",
        dict(
            **meta,
            centers=len(rows),
            summaries={k: sha256(out / k / "summary.json") for k in LABELS},
            manifest_sha256=sha256(out / "manifest.csv"),
        ),
    )


def write_table(out, name, rows):
    write_csv(out / (name + "_raw.csv"), rows)
    display = []
    for row in rows:
        formatted = {"Method": row["Method"]}
        for k, v in list(row.items())[1:]:
            if v is None:
                formatted[k] = ""
            elif "OR@" in k:
                formatted[k] = f"{v:.2f}%"
            else:
                formatted[k] = format(v, ".4f" if k == "SSIM" else ".3f")
        display.append(formatted)
    write_csv(out / (name + ".csv"), display)


def tables(out, expected_sha):
    data = {}
    ids = set()
    for target in TARGETS:
        folder = out / target
        meta = read(folder / "target.json")
        require(
            meta["checkpoint_sha256"] == expected_sha
            and sha256(folder / "manifest.csv") == meta["manifest_sha256"],
            "Unpaired checkpoint or manifest",
        )
        ids.add(meta["ids_sha256"])
        data[target] = {}
        for node in LABELS:
            file = folder / node / "summary.json"
            require(sha256(file) == meta["summaries"][node], "Changed summary")
            item = read(file)
            require(
                item["checkpoint_sha256"] == expected_sha
                and item["severity"] == target
                and item["ids_sha256"] == meta["ids_sha256"]
                and item["output"] == node,
                "Target provenance mismatch",
            )
            data[target][node] = item["values"]
    require(len(ids) == 1, "Different evaluation centers")
    rows1, rows2, rows4 = [], [], []
    for k, label in LABELS.items():
        rows1.append(dict(Method=label, **{col: data["general"][k][key] for col, key in FIELDS.items()}))
        rows2.append(dict(Method=label, **{q: data[q][k]["full"] for q in manifest.SEVERITIES}))
        rows4.append(dict(Method=label, **{col: data["Q30"][k][key] for col, key in DEPTH.items()}))
    for key, rows in (("I", rows1), ("II", rows2), ("IV", rows4)):
        write_table(out, "Table_" + key, rows)
    for level in ("pooled", "per_sequence"):
        combined = []
        for q in manifest.SEVERITIES:
            with (out / q / (level + "_gains.csv")).open() as f:
                combined.extend(csv.DictReader(f))
        write_csv(out / (level + "_block_gains.csv"), combined)
    _atomic_json(
        out / "tables.json",
        dict(
            checkpoint_sha256=expected_sha,
            ids_sha256=ids.pop(),
            values=data,
            inputs={k: sha256(out / k / "target.json") for k in TARGETS},
        ),
    )


def evaluate(root, out, cfg, model, device, audit, meta, groups, context, peaks, exclusive=None):
    from training.train_trcm_general import load_state

    selected = meta["winners"][METRIC]
    require(
        meta["early_stopping"]["stop_reason"]
        and sha256(root / "best_val_blind_psnr.pt") == selected["sha256"],
        "No verified final winner",
    )
    state = load_state(root, meta, METRIC)
    model.load_state_dict(state["model"], strict=True)
    check_state(model, audit["tensors"])
    del state
    for target in TARGETS:
        if exclusive:
            exclusive()
        require(sha256(root / "best_val_blind_psnr.pt") == selected["sha256"], "Winner changed")
        rows = groups[target]
        info = dict(
            **context,
            training_dataset="general",
            adaptation="none",
            severity=target,
            test_dataset="general" if target == "general" else "block_v1",
            checkpoint_sha256=selected["sha256"],
            epoch=selected["epoch"],
            selection_metric=METRIC,
            ids_sha256=manifest.digest(manifest.ids(rows)),
            frozen_sha256=audit["frozen_sha256"],
            variant="full",
        )
        with peaks.measure("inference"):
            target_scores(model, cfg, rows, target, device, out / target, info)
        require(frozen(model) == audit["frozen_sha256"], "Frozen state drift")
    tables(out, selected["sha256"])


def tables_general(out, expected_sha, manifest_sha):
    folder = out / "general"
    meta = read(folder / "target.json")
    require(
        meta["checkpoint_sha256"] == expected_sha
        and sha256(folder / "manifest.csv") == meta["manifest_sha256"]
        and meta["manifest_sha256"] == manifest_sha,
        "Unpaired General checkpoint or manifest",
    )
    values = {}
    for node in LABELS:
        file = folder / node / "summary.json"
        require(sha256(file) == meta["summaries"][node], "Changed summary")
        item = read(file)
        require(
            item["checkpoint_sha256"] == expected_sha
            and item["severity"] == "general"
            and item["ids_sha256"] == meta["ids_sha256"]
            and item["output"] == node,
            "General target provenance mismatch",
        )
        values[node] = item["values"]
    rows = [
        dict(Method=LABELS[node], **{col: values[node][key] for col, key in FIELDS.items()})
        for node in LABELS
    ]
    write_table_general(out, "Table_I_general", rows)
    _atomic_json(
        out / "tables_general.json",
        dict(
            checkpoint_sha256=expected_sha,
            ids_sha256=meta["ids_sha256"],
            manifest_sha256=manifest_sha,
            values=values,
            input_sha256=sha256(folder / "target.json"),
        ),
    )


def write_table_general(out, name, rows):
    write_csv(out / (name + "_raw.csv"), rows)
    display = []
    for row in rows:
        formatted = {"Method": row["Method"]}
        for k, v in list(row.items())[1:]:
            if v is None:
                formatted[k] = ""
            elif "OR@" in k:
                formatted[k] = f"{v:.2f}%"
            else:
                formatted[k] = format(v, ".4f" if k == "SSIM" else ".3f")
        display.append(formatted)
    write_csv(out / (name + ".csv"), display)


def evaluate_general(root, out, cfg, model, device, audit, meta, rows, context, peaks, exclusive=None):
    from training.train_general_aux_q import load_state

    selected = meta["winners"][METRIC]
    require(
        meta["early_stopping"]["stop_reason"]
        and sha256(root / "best_val_blind_psnr.pt") == selected["sha256"],
        "No verified final winner",
    )
    require(manifest.digest(manifest.ids(rows)) == "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e",
            "General test IDs digest mismatch")
    state = load_state(root, meta, METRIC)
    model.load_state_dict(state["model"], strict=True)
    check_state(model, audit["tensors"])
    del state
    require(sha256(root / "best_val_blind_psnr.pt") == selected["sha256"], "Winner changed")
    info = dict(
        **context,
        training_dataset="general",
        adaptation="none",
        severity="general",
        test_dataset="general",
        checkpoint_sha256=selected["sha256"],
        epoch=selected["epoch"],
        selection_metric=METRIC,
        ids_sha256=manifest.digest(manifest.ids(rows)),
        frozen_sha256=audit["frozen_sha256"],
        variant="full",
        precision="explicit FP32/TF32-off/deterministic - original_fp32",
        validation_precision=context.get("validation_precision"),
    )
    with peaks.measure("inference"):
        target_scores(model, cfg, rows, "general", device, out / "general", info)
    require(frozen(model) == audit["frozen_sha256"], "Frozen state drift")
    tables_general(out, selected["sha256"], sha256(out / "general" / "manifest.csv"))
    return out / "general"
