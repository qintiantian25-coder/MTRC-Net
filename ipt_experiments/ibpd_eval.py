"""IBPD detection evaluation for final AUX-Q on General 461 and Q30 461 centers.

Uses only the frozen center-frame Spatial Res + IBPD path (equivalent to
frame_probability).  Threshold 0.5 and paper_fill enclosed-hole filling are
fixed.  GT masks are used only for scoring after prediction.  Cross-checks the
center path against the full final-AUX-Q forward on fixed frames.
"""

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common.determinism import set_global_determinism
from ipt_experiments import aligned_fusion as af, manifest
from models.candidate_reliability import frame_probability
from ipt_experiments.evaluation import _ground_truth_blind_mask, _read_gray, write_csv
from ipt_experiments.phase4_data import Frames, GENERAL
from ipt_experiments.training import _atomic_json, sha256
from inference.mtrc_inference import infer_window

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
GENERAL_MANIFEST = Path("/root/Qtt/MTRC-IPT-Results/manifests/general/9eead46b7d37a17c9c791244925491cba38638a7f4b780be83fb9c36caca0e1c.csv")
GENERAL_MANIFEST_SHA = "82dff3d81174b0267e595d4d058e7511b3e229dae3880b3e81bb1f571a6e1111"
GENERAL_IDS_SHA = "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e"
Q30_MANIFEST = af.Q30_MANIFEST
Q30_MANIFEST_SHA = af.Q30_MANIFEST_SHA
Q30_DIGEST = af.Q30_MANIFEST_DIGEST


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_rows(target):
    if target == "general":
        require(sha256(GENERAL_MANIFEST) == GENERAL_MANIFEST_SHA, "General manifest changed")
        rows = list(csv.DictReader(GENERAL_MANIFEST.open(encoding="utf-8")))
        require(len(rows) == 461 and manifest.digest(manifest.ids(rows)) == GENERAL_IDS_SHA,
                "General manifest IDs mismatch")
        return rows
    require(sha256(Q30_MANIFEST) == Q30_MANIFEST_SHA, "Q30 manifest changed")
    rows = list(csv.DictReader(Q30_MANIFEST.open(encoding="utf-8")))
    require(len(rows) == 461 and hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == Q30_DIGEST,
            "Q30 manifest digest mismatch")
    return rows


def confusion(pred, gt):
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g).sum())
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / n if n else 0.0
    return dict(
        total_pixels=n, gt_pixels=tp + fn, pred_pixels=tp + fp,
        TP=tp, FP=fp, FN=fn, TN=tn,
        precision=precision, recall=recall, f1=f1, iou=iou,
        specificity=specificity, accuracy=accuracy,
    )


def aggregate(rows, key_mode):
    groups = {}
    for r in rows:
        key = (r["sequence"],) if key_mode == "sequence" else ("POOLED",)
        g = groups.setdefault(key, dict(TP=0, FP=0, FN=0, TN=0, total_pixels=0,
                                        gt_pixels=0, pred_pixels=0))
        for k in g:
            g[k] += r[k]
    out = []
    for key, g in sorted(groups.items()):
        tp, fp, fn, tn = g["TP"], g["FP"], g["FN"], g["TN"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r_ / (p + r_) if (p + r_) else 0.0
        out.append(dict(
            sequence=key[0],
            **g,
            precision=p, recall=r_, f1=f1,
            iou=tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
            specificity=tn / (tn + fp) if (tn + fp) else 0.0,
            accuracy=(tp + tn) / g["total_pixels"] if g["total_pixels"] else 0.0))
    return out


def main(device_name="cuda:0"):
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    out = PF / "ibpd"
    out.mkdir(parents=True, exist_ok=True)
    cfg, model, det = af.load_model(device)
    require(model.restoration_network.candidate_reliability == "aux_q", "Need final AUX-Q")
    rn = model.restoration_network
    results = {}
    for target in ("general", "q30"):
        rows = load_rows(target)
        frames = Frames(rows)
        cache = {}
        per_image = []
        masks_dir = out / "masks" / target
        masks_dir.mkdir(parents=True, exist_ok=True)
        full_checks = []
        times = []
        for i, row in enumerate(rows):
            x5, _, _, got = frames[i]
            require(got == row["image"], "Frame order mismatch")
            x5 = x5.unsqueeze(0).to(device)  # [1,1,5,H,W]
            t0 = time.perf_counter()
            with torch.inference_mode():
                prob = frame_probability(rn, x5[:, :, 2:3, :, :])
            times.append(time.perf_counter() - t0)
            require(prob.shape == (1, 1, 512, 640) and torch.isfinite(prob).all(),
                    f"Bad IBPD prob {target}/{row['image']}")
            b_pred = (prob[0, 0] >= 0.5).detach().cpu().numpy()
            m_b = model._fill_only_mask(torch.from_numpy(b_pred.astype(np.float32))[None, None].to(device))[0, 0]
            m_b = (m_b >= 0.5).detach().cpu().numpy()
            gt_img = _read_gray(Path(row["gt_path"]))
            blind = _ground_truth_blind_mask(
                Path(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"],
                *gt_img.shape, cache)
            raw_c = confusion(b_pred, blind)
            fill_c = confusion(m_b, blind)
            per_image.append(dict(
                target=target, image=row["image"], sequence=row["sequence"],
                raw=raw_c, fill=fill_c,
                **{f"raw_{k}": raw_c[k] for k in
                   ("TP", "FP", "FN", "TN", "precision", "recall", "f1", "iou",
                    "specificity", "accuracy", "total_pixels", "gt_pixels", "pred_pixels")},
                **{f"fill_{k}": fill_c[k] for k in
                   ("TP", "FP", "FN", "TN", "precision", "recall", "f1", "iou",
                    "specificity", "accuracy", "total_pixels", "gt_pixels", "pred_pixels")},
            ))
            # Save compact masks for visualization.
            mask_path = masks_dir / (row["image"] + ".npz")
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                mask_path,
                B_pred=b_pred.astype(np.uint8), M_b=m_b.astype(np.uint8),
                gt=blind.astype(np.uint8))
            # Cross-check center-only path vs full final-AUX-Q forward on fixed frames.
            if i in (0, 246):
                with torch.inference_mode():
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        pred_full = infer_window(model, x5, "original_fp32", cfg)
                b_full = (pred_full["blind_detect"][0, 0] >= 0.5).detach().cpu().numpy()
                m_full = (pred_full["M_b"][0, 0] >= 0.5).detach().cpu().numpy()
                full_checks.append(dict(
                    image=row["image"],
                    B_pred_equal=bool(np.array_equal(b_pred, b_full)),
                    M_b_equal=bool(np.array_equal(m_b, m_full)),
                ))
            if (i + 1) % 50 == 0:
                print(f"IBPD {target} {i+1}/{len(rows)}", flush=True)
        # Flatten per-image rows to CSV.
        flat_rows = []
        for r in per_image:
            row = dict(target=r["target"], image=r["image"], sequence=r["sequence"])
            for prefix, c in (("raw", r["raw"]), ("fill", r["fill"])):
                for k in ("total_pixels", "gt_pixels", "pred_pixels",
                          "TP", "FP", "FN", "TN", "precision", "recall",
                          "f1", "iou", "specificity", "accuracy"):
                    row[f"{prefix}_{k}"] = c[k]
            flat_rows.append(row)
        write_csv(out / f"per_image_{target}.csv", flat_rows)
        for prefix in ("raw", "fill"):
            rows_c = [{f"{prefix}_{k}" if k in ("total_pixels", "gt_pixels", "pred_pixels",
                                                "TP", "FP", "FN", "TN") else k: v
                       for k, v in c.items()} for c in []]
            # Recompute explicitly with prefixed confusion fields.
            seq_rows = aggregate([
                {**{"TP": r[f"{prefix}_TP"], "FP": r[f"{prefix}_FP"],
                    "FN": r[f"{prefix}_FN"], "TN": r[f"{prefix}_TN"],
                    "total_pixels": r[f"{prefix}_total_pixels"],
                    "gt_pixels": r[f"{prefix}_gt_pixels"],
                    "pred_pixels": r[f"{prefix}_pred_pixels"]},
                 "sequence": r["sequence"]} for r in flat_rows], "sequence")
            write_csv(out / f"per_sequence_{target}_{prefix}.csv", seq_rows)
        pooled = {}
        for prefix in ("raw", "fill"):
            c = dict(TP=sum(int(r[f"{prefix}_TP"]) for r in flat_rows),
                     FP=sum(int(r[f"{prefix}_FP"]) for r in flat_rows),
                     FN=sum(int(r[f"{prefix}_FN"]) for r in flat_rows),
                     TN=sum(int(r[f"{prefix}_TN"]) for r in flat_rows),
                     total_pixels=sum(int(r[f"{prefix}_total_pixels"]) for r in flat_rows),
                     gt_pixels=sum(int(r[f"{prefix}_gt_pixels"]) for r in flat_rows),
                     pred_pixels=sum(int(r[f"{prefix}_pred_pixels"]) for r in flat_rows))
            tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
            p = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            c.update(precision=p, recall=rec,
                     f1=2 * p * rec / (p + rec) if (p + rec) else 0.0,
                     iou=tp / (tp + fp + fn) if (tp + fp + fn) else 0.0,
                     specificity=tn / (tn + fp) if (tn + fp) else 0.0,
                     accuracy=(tp + tn) / c["total_pixels"] if c["total_pixels"] else 0.0)
            pooled[prefix] = c
        summary = dict(
            target=target, manifest=str(GENERAL_MANIFEST if target == "general" else Q30_MANIFEST),
            manifest_sha256=(GENERAL_MANIFEST_SHA if target == "general" else Q30_MANIFEST_SHA),
            centers=461, sequences=6, threshold=0.5,
            fill_rule="fill_enclosed_holes(1[IPBD>=0.5]); no area/depth gate",
            checkpoint_sha256=af.AUX_SHA,
            precision=dict(tf32_off=bool(not torch.backends.cudnn.allow_tf32),
                           deterministic=bool(torch.are_deterministic_algorithms_enabled())),
            pooled_raw=pooled["raw"], pooled_fill=pooled["fill"],
            full_model_cross_checks=full_checks,
            all_full_model_B_pred_equal=all(x["B_pred_equal"] for x in full_checks),
            all_full_model_M_b_equal=all(x["M_b_equal"] for x in full_checks),
            seconds=sum(times), ms_per_frame=1000.0 * sum(times) / len(times),
            files={
                f"per_image_{target}.csv": sha256(out / f"per_image_{target}.csv"),
                f"per_sequence_{target}_raw.csv": sha256(out / f"per_sequence_{target}_raw.csv"),
                f"per_sequence_{target}_fill.csv": sha256(out / f"per_sequence_{target}_fill.csv"),
            },
        )
        _atomic_json(out / f"summary_{target}.json", summary)
        results[target] = summary
        print(f"IBPD_{target.upper()}_OK", pooled["raw"]["f1"], pooled["fill"]["f1"], flush=True)
    _atomic_json(out / "summary.json", dict(results=results, determinism=det))
    print("IBPD_OK", flush=True)


if __name__ == "__main__":
    main()
