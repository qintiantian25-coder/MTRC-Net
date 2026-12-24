#!/usr/bin/env python3
"""Unified validation-only paired evaluation for Exp16-AUX-Q/AUX-V/F + baselines."""
import argparse
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(WS))
from ipt_experiments import exp16_aux as e16, gpu, manifest
from ipt_experiments.evaluation import _read_gray, write_csv
from ipt_experiments.paired_outputs import masks_for
from ipt_experiments.phase4_data import Frames
from inference.mtrc_inference import infer_window

VAL = Path("/root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val")
EXPECTED_VAL_SHA = "2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612"
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
PROTOCOL = "original_fp32, 512x640 full-frame, float64 SSE, pooled PSNR, no Test access"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def psnr(sse, n):
    if not n:
        return None
    return 10.0 * math.log10(255.0 ** 2 / max(float(sse) / int(n), 1e-12))


def region_sums8(pred, gt_raw, masks):
    err2 = np.square(pred.astype(np.float64) * 255.0 - gt_raw.astype(np.float64), dtype=np.float64)
    out = {}
    for reg in REGIONS:
        m = masks[reg]
        out[reg] = (int(m.sum()), float(err2[m].sum(dtype=np.float64)))
    return out


def load_baseline(method, rows, arch_pred07, arch_pred15):
    stats = []
    hashes = {}
    for row in rows:
        name = row["image"]
        seq = row["sequence"]
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        if method == "exp07":
            path = VAL / "exp07" / "float" / (name + ".npy")
            exp_sha = arch_pred07[name]["output"]
        elif method == "exp15":
            path = VAL / "exp15" / "float" / (name + ".npy")
            exp_sha = arch_pred15[name]["output"]
        elif method == "spatial_res":
            path = VAL / "spatial_res" / (name + ".npy")
            exp_sha = arch_pred07[name]["spatial_res"]
        else:
            raise ValueError(method)
        got = sha256_file(path)
        if got != exp_sha:
            raise RuntimeError(f"Archived {method} hash mismatch {name}")
        arr = np.load(path, allow_pickle=False)
        if arr.shape != gt.shape or arr.dtype != np.float32 or not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1:
            raise RuntimeError(f"Bad archived prediction {method}/{name}")
        mask_path = row["mask_path"]
        from ipt_experiments.evaluation import _ground_truth_blind_mask
        blind = _ground_truth_blind_mask(Path(mask_path).parents[1], Path(name),
                                         row["center_frame"], *gt.shape, BASELINE_MASK_CACHE)
        masks, _ = masks_for(blind)
        stats.append({"image": name, "sequence": seq, **region_sums8(arr, gt, masks)})
        hashes[name] = exp_sha
    return stats, hashes


BASELINE_MASK_CACHE = {}


def eval_new_model(exp_name, run_dir, rows, device, out_root, arch_pred07, arch_spatial):
    selected = read_json(run_dir / "selected.json")
    snapshot = read_json(run_dir / "config_snapshot.json")
    mode = snapshot["candidate_reliability"]
    conf_path = run_dir / "inference.cfg"
    weights = run_dir / "model_stage2" / e16.BEST
    if sha256_file(weights) != selected["sha256"]:
        raise RuntimeError(f"Selected checkpoint hash mismatch for {exp_name}")
    cfg, model = e16.load(str(conf_path), str(weights), selected["sha256"], mode)
    ident_start = e16.identity(model)
    for key in ("frozen_sha256", "res_sha256", "buffers_sha256"):
        expected = snapshot["archive"]["initial"][key]
        if ident_start[key] != expected:
            raise RuntimeError(f"Frozen/res/buffer identity differs from H0 for {exp_name}: {key}")
    model.eval()
    model.to(device)
    rn = model.restoration_network
    params = {
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "head_params": sum(p.numel() for p in rn.trc_head.parameters()),
    }
    out_dir = out_root / exp_name
    (out_dir / "float").mkdir(parents=True, exist_ok=True)
    frames = Frames(rows)
    timing = []
    pred_hashes = {}
    stats = []
    spatial_equal = 0
    mask_hash_equal = 0
    torch.cuda.reset_peak_memory_stats(device)
    for i, row in enumerate(rows):
        name, seq = row["image"], row["sequence"]
        x, _, mask_t, got_name = frames[i]
        if got_name != name:
            raise RuntimeError("Frames name mismatch")
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        pair = hashlib.sha256(x.numpy().tobytes())
        pair.update(mask_t.numpy().tobytes())
        pair.update(gt.tobytes())
        if pair.hexdigest() != arch_pred07[name]["window_gt_mask"]:
            raise RuntimeError(f"window_gt_mask mismatch {exp_name}/{name}")
        mask_hash_equal += 1
        xg = x.unsqueeze(0).to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                res = infer_window(model, xg, "original_fp32", cfg)
        torch.cuda.synchronize(device)
        timing.append(time.perf_counter() - t0)
        y = res["Y_final"][0, 0].cpu().numpy().astype(np.float32, copy=False)
        sp = res["Y_Res"][0, 0].cpu().numpy().astype(np.float32, copy=False)
        if y.shape != (512, 640) or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise RuntimeError(f"Invalid Y_final {exp_name}/{name}")
        if not np.array_equal(
            res["Y_final"], (res["Y_Res"] + res["M_b"] * res["delta_T"]).clamp(0, 1)
        ):
            raise RuntimeError("paper_fill identity failed")
        arch_sp = np.load(VAL / "spatial_res" / (name + ".npy"), allow_pickle=False)
        if not np.array_equal(sp, arch_sp):
            raise RuntimeError(f"Spatial Res mismatch {exp_name}/{name}")
        spatial_equal += 1
        path = out_dir / "float" / (name + ".npy")
        with open(path, "xb") as f:
            np.save(f, np.ascontiguousarray(y), allow_pickle=False)
        pred_hashes[name] = sha256_file(path)
        masks, _ = masks_for(mask_t[0].numpy())
        stats.append({"image": name, "sequence": seq, **region_sums8(y, gt, masks)})
        del res, xg, y, sp, arch_sp
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20
    peak_res = torch.cuda.max_memory_reserved(device) / 2**20
    ident_end = e16.identity(model)
    if ident_end != ident_start:
        raise RuntimeError(f"Model identity mutated during evaluation {exp_name}")
    write_csv(out_dir / "times.csv", [{"image": r["image"], "seconds": t} for r, t in zip(rows, timing)])
    (out_dir / "gpu.json").write_text(json.dumps({
        "peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_res, "device": str(device)
    }, indent=2) + "\n")
    (out_dir / "prediction_hashes.json").write_text(json.dumps(pred_hashes, indent=2) + "\n")
    (out_dir / "source.json").write_text(json.dumps({
        "experiment_id": exp_name, "run_dir": str(run_dir), "mode": mode,
        "selected": selected, "checkpoint_sha256": selected["sha256"],
        "identity": ident_end, "params": params,
        "frames": len(rows), "seconds": sum(timing),
        "ms_per_frame": 1000.0 * sum(timing) / len(rows),
        "peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_res,
        "spatial_res_equal_frames": spatial_equal,
        "window_gt_mask_matches": mask_hash_equal,
        "protocol": PROTOCOL,
    }, indent=2) + "\n")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return stats, pred_hashes, {
        "method": exp_name, **params, "checkpoint_sha256": selected["sha256"],
        "frames": len(rows), "seconds": sum(timing), "ms_per_frame": 1000.0 * sum(timing) / len(rows),
        "peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_res,
        "selected_epoch": selected["epoch"], "val_L_TRC": selected["val_L_TRC"],
        "spatial_res_equal_frames": spatial_equal, "window_gt_mask_matches": mask_hash_equal,
    }


def summarize(stats_by_method, rows, seq_names):
    def agg(items):
        out = {}
        for reg in REGIONS:
            n = sum(it[reg][0] for it in items[1])
            sse = sum(it[reg][1] for it in items[1])
            out[reg] = (n, sse, psnr(sse, n))
        return out

    images = []
    for i, row in enumerate(rows):
        per = {}
        for method, stats in stats_by_method.items():
            per[method] = {reg: stats[i][reg] for reg in REGIONS}
        images.append((row, per))
    sequences = {}
    for seq in seq_names:
        idx = [i for i, r in enumerate(rows) if r["sequence"] == seq]
        sequences[seq] = {
            method: {reg: (sum(stats[i][reg][0] for i in idx), sum(stats[i][reg][1] for i in idx))
                     for reg in REGIONS}
            for method, stats in stats_by_method.items()
        }
    pooled = {
        method: {reg: (sum(it[reg][0] for it in stats), sum(it[reg][1] for it in stats)) for reg in REGIONS}
        for method, stats in stats_by_method.items()
    }
    return images, sequences, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--experiments", nargs="+", default=["exp16_aux_q", "exp16_aux_v", "exp16_f"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    root = args.root.resolve()
    eval_dir = root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if sha256_file(VAL / "manifest.csv") != EXPECTED_VAL_SHA:
        raise RuntimeError("Validation manifest SHA mismatch")
    rows = read_csv(VAL / "manifest.csv")
    if len(rows) != 316 or {r["sequence"] for r in rows} != {"001", "002"}:
        raise RuntimeError("Unexpected validation manifest")
    seq_names = sorted({r["sequence"] for r in rows})
    arch_pred07 = read_json(VAL / "exp07" / "prediction_hashes.json")
    arch_pred15 = read_json(VAL / "exp15" / "prediction_hashes.json")
    ids_digest = manifest.digest(manifest.ids(rows))

    stats_by_method = {}
    costs = []
    for method in ("spatial_res", "exp07", "exp15"):
        st, hashes = load_baseline(method, rows, arch_pred07, arch_pred15)
        stats_by_method[method] = st
        costs.append({"method": method})
    completed = []
    for exp_name in args.experiments:
        run_dir = root / "runs" / exp_name
        if not (run_dir / "selected.json").is_file():
            print(f"[skip] {exp_name}: selected.json missing (not completed)")
            continue
        st, hashes, cost = eval_new_model(exp_name, run_dir, rows, device, eval_dir, arch_pred07, {})
        stats_by_method[exp_name] = st
        costs.append(cost)
        completed.append(exp_name)
        print(f"[eval] {exp_name} done: {cost}", flush=True)

    images, sequences, pooled = summarize(stats_by_method, rows, seq_names)
    methods = list(stats_by_method)
    # per image
    pi_rows = []
    for row, per in images:
        for method in methods:
            for reg in REGIONS:
                n, sse = per[method][reg]
                pi_rows.append({"method": method, "image": row["image"], "sequence": row["sequence"],
                                "region": reg, "pixels": n, "sse": sse,
                                "psnr": "" if psnr(sse, n) is None else psnr(sse, n)})
    write_csv(eval_dir / "per_image_metrics.csv", pi_rows)
    # per sequence
    ps_rows = []
    for seq in seq_names:
        for method in methods:
            for reg in REGIONS:
                n, sse = sequences[seq][method][reg]
                ps_rows.append({"sequence": seq, "method": method, "region": reg, "pixels": n,
                                "sse": sse, "mse": sse / n if n else "",
                                "psnr": "" if psnr(sse, n) is None else psnr(sse, n)})
    write_csv(eval_dir / "per_sequence_metrics.csv", ps_rows)
    # pooled
    pool_rows = []
    for method in methods:
        for reg in REGIONS:
            n, sse = pooled[method][reg]
            pool_rows.append({"method": method, "region": reg, "pixels": n, "sse": sse,
                              "mse": sse / n if n else "",
                              "psnr": "" if psnr(sse, n) is None else psnr(sse, n)})
    write_csv(eval_dir / "pooled_metrics.csv", pool_rows)
    # pairwise gains
    def pair_rows(container, seq_label=None):
        out = []
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                for reg in REGIONS:
                    if container is pooled:
                        na, sa = container[a][reg]; nb, sb = container[b][reg]
                    else:
                        na, sa = container[a][reg]; nb, sb = container[b][reg]
                    pa, pb = psnr(sa, na), psnr(sb, nb)
                    row = {}
                    if seq_label is not None:
                        row["sequence"] = seq_label
                    row.update({"a_method": a, "b_method": b, "region": reg, "pixels": na,
                                "psnr_a": "" if pa is None else pa,
                                "psnr_b": "" if pb is None else pb,
                                "gain_a_minus_b_db": "" if (pa is None or pb is None) else pa - pb,
                                "sse_b_minus_sse_a": "" if not na else sb - sa})
                    out.append(row)
        return out
    write_csv(eval_dir / "paired_gains_pooled.csv", pair_rows(pooled))
    psg = []
    for seq in seq_names:
        psg.extend(pair_rows(sequences[seq], seq_label=seq))
    write_csv(eval_dir / "paired_gains_per_sequence.csv", psg)
    # costs: enrich baselines from archive metadata where available
    baseline_cost_info = {}
    for meth, folder in (("exp07", VAL / "exp07"), ("exp15", VAL / "exp15")):
        times = read_csv(folder / "times.csv")
        g = read_json(folder / "gpu.json")
        src = read_json(folder / "source.json")
        baseline_cost_info[meth] = {
            "method": meth,
            "checkpoint_sha256": src["checkpoint_sha256"],
            "frames": len(times),
            "seconds": sum(float(r["seconds"]) for r in times),
            "ms_per_frame": 1000.0 * sum(float(r["seconds"]) for r in times) / len(times),
            "peak_allocated_mib": g["inference"]["peak_allocated_mib"],
            "peak_reserved_mib": g["inference"]["peak_reserved_mib"],
        }
    # parameter counts from geometry H0 model (no forward)
    geometry_counts = {}
    try:
        cfg_g, model_g = e16.load(
            str(e16.ARCHIVE / "inference.cfg"),
            str(e16.ARCHIVE / "model_stage2" / e16.BEST),
            read_json(e16.ARCHIVE / "stage3_hashes.json")[e16.BEST],
            "geometry_only",
        )
        geometry_counts = {
            "total_params": sum(p.numel() for p in model_g.parameters()),
            "trainable_params": sum(p.numel() for p in model_g.parameters() if p.requires_grad),
            "head_params": sum(p.numel() for p in model_g.restoration_network.trc_head.parameters()),
            "spatial_res_branch_params": sum(
                p.numel() for n, p in model_g.restoration_network.named_parameters()
                if n.split(".")[0] in {"feature_extractor", "SRB_blocks", "res_conv1", "res_conv2", "upsample"}
            ),
        }
        del model_g
    except Exception as exc:
        geometry_counts = {"error": str(exc)}
    cost_rows = []
    for c in costs:
        meth = c["method"]
        if meth == "spatial_res":
            base = dict(baseline_cost_info["exp07"])
            row = {"method": "spatial_res",
                   "checkpoint_sha256": baseline_cost_info["exp07"]["checkpoint_sha256"],
                   "frames": base["frames"], "seconds": base["seconds"], "ms_per_frame": base["ms_per_frame"],
                   "peak_allocated_mib": base["peak_allocated_mib"],
                   "peak_reserved_mib": base["peak_reserved_mib"],
                   "total_params": geometry_counts.get("spatial_res_branch_params"),
                   "trainable_params": geometry_counts.get("spatial_res_branch_params"),
                   "note": "Spatial Res branch params; timing/memory shared with Exp07 full inference"}
        elif meth in baseline_cost_info:
            row = dict(baseline_cost_info[meth])
            row.update(total_params=geometry_counts.get("total_params"),
                       trainable_params=geometry_counts.get("trainable_params"),
                       head_params=geometry_counts.get("head_params"))
        else:
            row = dict(c)
        cost_rows.append(row)
    # normalize cost rows fieldnames union
    fields = []
    for r in cost_rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    write_csv(eval_dir / "costs.csv", cost_rows, fields)
    summary = {
        "protocol": PROTOCOL,
        "validation_manifest": str(VAL / "manifest.csv"),
        "validation_manifest_sha256": EXPECTED_VAL_SHA,
        "ids_sha256": ids_digest,
        "n_centers": len(rows),
        "completed_new_experiments": completed,
        "methods": methods,
        "baseline_archived": {"exp07": str(VAL / "exp07"), "exp15": str(VAL / "exp15"),
                              "spatial_res": str(VAL / "spatial_res")},
        "pooled": {m: {reg: {"pixels": pooled[m][reg][0], "sse": pooled[m][reg][1],
                               "psnr": psnr(pooled[m][reg][1], pooled[m][reg][0])} for reg in REGIONS}
                   for m in methods},
        "costs": cost_rows,
        "geometry_counts": geometry_counts,
        "all_negative_results_preserved": True,
        "no_test_access": True,
    }
    (eval_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({"status": "EVAL_OK", "methods": methods, "completed": completed}, indent=2))


if __name__ == "__main__":
    main()
