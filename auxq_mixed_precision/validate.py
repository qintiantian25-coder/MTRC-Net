#!/usr/bin/env python3
"""Full 316-center Block-v1 validation for FP32-FAST and mixed policies C1/C2/C3.

Compares every policy against untouched original_fp32 on the same frames,
enforces the pre-registered gates, records diagnostics/efficiency, and writes
POLICY_LOCK.json.  Does not modify weights or sealed results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from auxq_mixed_precision import core
from evaluation import evaluate as formal_metrics
from ipt_experiments.evaluation import _ground_truth_blind_mask, _psnr_from_sse, _read_gray
from ipt_experiments.paired_outputs import masks_for
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
SMOKE_FRAMES = ("001/3.png", "002/3.png")
ACTIVE_KEYS = ("Y_final", "Y_Res", "delta_T", "B_pred", "M_b", "blind_detect", "res")
STAT_KEYS = ("D", "V", "Q", "neighbor_probs", "center_prob", "fx", "delta_scale",
             "warped_X", "trc_candidate", "head_out", "aux_input",
             "out_Y_Res", "out_delta_T", "out_Y_final", "out_B_pred", "out_M_b")
DIFF_KEYS = ("D", "V", "Q", "neighbor_probs", "center_prob", "fx", "delta_scale",
             "aux_input", "warped_X", "trc_candidate", "head_out",
             "out_Y_final", "out_Y_Res", "out_delta_T", "out_B_pred", "out_M_b",
             "out_blind_detect", "out_res")
PROTECTED_DTYPE_KEYS = ("D", "V", "Q", "neighbor_probs", "center_prob", "fx", "delta_scale",
                        "warped_X", "trc_candidate", "head_out", "out_Y_Res", "out_delta_T",
                        "out_Y_final", "out_M_b", "out_B_pred")
OUT_DIFF_BINS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.25, 0.5, 1.0]
GATE = dict(full_drop_max_db=0.01, region_drop_max_db=0.05, ssim_drop_max=1e-4,
            worst_frame_drop_max_db=0.05, det_smoke_max_diff=1e-6, mask_changed_pixels_max=0)


def sha_all_tree():
    base = core.WS / "auxq_mixed_precision"
    return {str(p.relative_to(base)): sha256(p) for p in sorted(base.rglob("*.py"))}


def jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    return v


def stack_capture_list(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        if not v:
            return None
        return torch.stack([x.float() for x in v], dim=0)
    return v


def tensor_stats_gpu(t):
    if t is None:
        return None
    tf = t.float()
    finite = bool(torch.isfinite(tf).all().item())
    abs_t = tf.abs()
    n = tf.numel()
    vals = torch.stack([
        tf.min(), tf.max(), abs_t.max(), abs_t.sum(), (tf * tf).sum(),
        (tf != 0).float().sum(),
    ]).detach().cpu().tolist()
    mn, mx, amax, sabs, ssq, nz = [float(x) for x in vals]
    return dict(n=n, finite=finite, dtype=str(t.dtype), min=mn, max=mx, abs_max=amax,
                mean_abs=sabs / n if n else 0.0, rms=math.sqrt(ssq / n) if n else 0.0,
                sum_abs=sabs, sum_sq=ssq, nonzero=nz, nonzero_fraction=nz / n if n else 0.0)


def diff_stats_gpu(a, b):
    if a is None and b is None:
        return dict(equal=True, max_abs_diff=0.0, mean_abs_diff=0.0, rms_diff=0.0,
                    rel_l2=0.0, n=0, finite=True, ref_dtype=None, cur_dtype=None)
    if a is None or b is None:
        return dict(equal=False, max_abs_diff=None, mean_abs_diff=None, rms_diff=None,
                    rel_l2=None, n=None, finite=False,
                    ref_dtype=None if a is None else str(a.dtype),
                    cur_dtype=None if b is None else str(b.dtype), missing=True)
    af = a.float(); bf = b.float()
    finite = bool(torch.isfinite(af).all().item() and torch.isfinite(bf).all().item())
    eq = bool(torch.equal(a, b))
    d = af - bf
    absd = d.abs()
    n = d.numel()
    vals = torch.stack([absd.max(), absd.sum(), (d * d).sum(), (bf * bf).sum()]).detach().cpu().tolist()
    mx, sabs, ssq, refsq = [float(x) for x in vals]
    rms = math.sqrt(ssq / n) if n else 0.0
    rel = math.sqrt(ssq) / max(math.sqrt(refsq), 1e-12)
    return dict(equal=eq, max_abs_diff=mx, mean_abs_diff=(sabs / n if n else 0.0),
                rms_diff=rms, rel_l2=rel, n=n, finite=finite,
                ref_dtype=str(a.dtype), cur_dtype=str(b.dtype))


def active_cpu(out):
    arr = {}
    for k in ACTIVE_KEYS:
        if out.get(k) is not None:
            arr[k] = out[k].detach().float().cpu().numpy().astype(np.float32)
    if out.get("fdf_output") is not None:
        arr["Y_candidate"] = out["fdf_output"].detach().float().cpu().numpy().astype(np.float32)
    elif out.get("Y_candidate") is not None:
        arr["Y_candidate"] = out["Y_candidate"].detach().float().cpu().numpy().astype(np.float32)
    return arr


def active_diff(a, b):
    if a is None or b is None:
        return dict(present=False)
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return dict(present=True, equal=bool(np.array_equal(a, b)),
                max_abs_diff=float(d.max()) if d.size else 0.0,
                mean_abs_diff=float(d.mean()) if d.size else 0.0,
                changed_pixels=int(np.count_nonzero(a != b)),
                ref_range=[float(a.min()), float(a.max())],
                cur_range=[float(b.min()), float(b.max())])


def metrics_for_prediction(arr, gt_u8, gt_f64, blind, masks):
    err = arr.astype(np.float64) * 255.0 - gt_f64
    err2 = np.square(err, dtype=np.float64)
    per_region = {}
    for reg in REGIONS:
        mk = masks[reg]
        n = int(mk.sum())
        sse = float(err2[mk].sum(dtype=np.float64)) if n else 0.0
        per_region[reg] = (n, sse, _psnr_from_sse(sse, n) if n else None)
    pred8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    ssim = float(formal_metrics.calculate_ssim(gt_u8, pred8))
    return per_region, ssim


def add_feature_stats(store, key, st):
    if st is None:
        return
    if key not in store:
        store[key] = dict(n=0, finite_all=True, dtypes=set(), min=math.inf, max=-math.inf,
                          abs_max=0.0, sum_abs=0.0, sum_sq=0.0, nonzero=0.0)
    a = store[key]
    a["n"] += st["n"]
    a["finite_all"] = a["finite_all"] and st["finite"]
    a["dtypes"].add(st["dtype"])
    a["min"] = min(a["min"], st["min"])
    a["max"] = max(a["max"], st["max"])
    a["abs_max"] = max(a["abs_max"], st["abs_max"])
    a["sum_abs"] += st["sum_abs"]
    a["sum_sq"] += st["sum_sq"]
    a["nonzero"] += st["nonzero"]


def finalize_feature_stats(store):
    out = {}
    for key, a in store.items():
        n = a["n"]
        out[key] = dict(n=n, finite_all=a["finite_all"], dtypes=sorted(a["dtypes"]),
                        min=a["min"], max=a["max"], abs_max=a["abs_max"],
                        mean_abs=a["sum_abs"] / n if n else 0.0,
                        rms=math.sqrt(a["sum_sq"] / n) if n else 0.0,
                        nonzero_fraction=a["nonzero"] / n if n else 0.0)
    return out


def add_diff_stats(store, key, st):
    if st is None:
        return
    if key not in store:
        store[key] = dict(n=0, equal_all=True, finite_all=True, dtypes=set(),
                          max_abs_diff=0.0, sum_abs_diff=0.0, sum_sq_diff=0.0,
                          rel_l2_max=0.0, frames=0, frames_nonzero=0,
                          ref_dtypes=set(), cur_dtypes=set())
    a = store[key]
    a["frames"] += 1
    a["equal_all"] = a["equal_all"] and st["equal"]
    a["finite_all"] = a["finite_all"] and st["finite"]
    a["dtypes"].add(st["cur_dtype"])
    a["ref_dtypes"].add(st["ref_dtype"])
    a["max_abs_diff"] = max(a["max_abs_diff"], st["max_abs_diff"] or 0.0)
    a["sum_abs_diff"] += st["mean_abs_diff"] * st["n"] if st["n"] else 0.0
    a["sum_sq_diff"] += (st["rms_diff"] ** 2) * st["n"] if st["n"] else 0.0
    a["rel_l2_max"] = max(a["rel_l2_max"], st["rel_l2"] or 0.0)
    a["n"] += st["n"] or 0
    if not st["equal"]:
        a["frames_nonzero"] += 1


def finalize_diff_stats(store):
    out = {}
    for key, a in store.items():
        n = a["n"]
        out[key] = dict(frames=a["frames"], frames_nonzero=a["frames_nonzero"],
                        equal_all=a["equal_all"], finite_all=a["finite_all"],
                        cur_dtypes=sorted(a["dtypes"]), ref_dtypes=sorted(a["ref_dtypes"]),
                        max_abs_diff=a["max_abs_diff"],
                        mean_abs_diff=a["sum_abs_diff"] / n if n else 0.0,
                        rms_diff=math.sqrt(a["sum_sq_diff"] / n) if n else 0.0,
                        rel_l2_max=a["rel_l2_max"], n=n)
    return out


def summarize_times(vals):
    a = np.asarray(vals, dtype=np.float64)
    return dict(count=int(a.size), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
                p95_ms=float(np.percentile(a, 95)), std_ms=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                min_ms=float(a.min()), max_ms=float(a.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "validation")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--frames-limit", type=int, default=None, help="debug only; final must be None")
    args = ap.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    require = core.require
    # prerequisites: CPU audit and fixed smoke must have passed
    audit_path = ROOT / "fp32_fast_audit" / "dependency_audit.json"
    smoke_path = ROOT / "smoke" / "smoke_summary.json"
    require(audit_path.is_file() and json.loads(audit_path.read_text())["all_checks_passed"],
            "FP32-FAST CPU audit missing/failed")
    require(smoke_path.is_file() and json.loads(smoke_path.read_text())["all_checks_passed"],
            "Fixed engineering smoke missing/failed")
    require(core.sha256_file(core.VAL_MANIFEST) == core.VAL_MANIFEST_SHA, "Validation manifest SHA changed")
    require(core.sha256_file(core.FINAL_CKPT) == core.FINAL_SHA, "Final checkpoint SHA changed")
    require(core.sha256_file(core.FINAL_CFG) == "562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579",
            "Final inference.cfg SHA changed")
    rows = list(csv.DictReader(open(core.VAL_MANIFEST, encoding="utf-8")))
    require(len(rows) == 316, "Validation manifest must have 316 centers")
    if args.frames_limit is not None:
        rows = rows[: args.frames_limit]
    cfg, model, st, ident = core.load_final_model(device)
    weights_before = sha256(core.FINAL_CKPT)
    state_before = core.state_tensor_hashes(model)
    pstate = core.precision_state()
    code_hashes_start = sha_all_tree()
    require(pstate["deterministic_algorithms"] and not pstate["cudnn_allow_tf32"]
            and not pstate["cuda_matmul_allow_tf32"] and pstate["float32_matmul_precision"] == "highest",
            "Precision state must be FP32/TF32-off/deterministic/highest")
    t_proc_start = time.time()
    rows_sel = rows
    frames = Frames(rows_sel)
    cache = {}
    # warmup: fixed 2 smoke frames x all policies (not scored/timed)
    warmup_rows = [next(r for r in rows if r["image"] == img) for img in SMOKE_FRAMES] if len(rows) == 316 else []
    warmup_frames = Frames(warmup_rows) if warmup_rows else None
    warmup_calls = 0
    for wi in range(len(warmup_rows)):
        x, _, _, _ = warmup_frames[wi]
        xg = x.unsqueeze(0).to(device)
        for policy in core.ALL_POLICIES:
            with torch.inference_mode():
                _ = core.infer_policy(model, xg, cfg, policy)
            warmup_calls += 1
        torch.cuda.synchronize(device)
    # accumulators
    pooled = {p: {r: [0, 0.0] for r in REGIONS} for p in core.ALL_POLICIES}
    ssim_sum = {p: 0.0 for p in core.ALL_POLICIES}
    per_frame_rows = []
    times = {p: [] for p in core.ALL_POLICIES}
    peak_alloc = {p: [] for p in core.ALL_POLICIES}
    peak_res = {p: [] for p in core.ALL_POLICIES}
    ref_frames = {}  # store reference per-frame metrics for comparisons
    feature_stats = {p: {} for p in core.ALL_POLICIES}
    diff_acc = {p: {} for p in core.ALL_POLICIES}
    dtype_sets = {p: {} for p in core.ALL_POLICIES}
    finite_frame_ok = {p: True for p in core.ALL_POLICIES}
    yres_exact_all = {p: True for p in core.ALL_POLICIES}
    bpred_changed_total = {p: 0 for p in core.ALL_POLICIES}
    mb_changed_total = {p: 0 for p in core.ALL_POLICIES}
    fp32fast_exact = True
    fp32fast_mismatches = []
    fp32fast_keys_checked = set()
    mixed_diff_hist = {p: dict(counts=[0] * (len(OUT_DIFF_BINS) - 1), total=0,
                               sum_abs=0.0, sum_sq=0.0, max_abs=0.0)
                       for p in core.MIXED_POLICIES}
    deltaT_diff_hist = {p: dict(counts=[0] * (len(OUT_DIFF_BINS) - 1), total=0,
                                sum_abs=0.0, sum_sq=0.0, max_abs=0.0)
                        for p in core.MIXED_POLICIES}
    worst = {p: dict(full_drop=dict(drop_db=-1e9, frame=None, ref_psnr=None, cand_psnr=None),
                     region_drop={r: dict(drop_db=-1e9, frame=None, ref_psnr=None, cand_psnr=None)
                                  for r in REGIONS},
                     max_output_diff=dict(max_abs_diff=0.0, frame=None),
                     max_d_v_q_diff=dict(max_abs_diff=0.0, frame=None, key=None))
             for p in core.MIXED_POLICIES}
    per_frame_fields = [
        "frame_index", "sequence", "image", "policy", "e2e_ms", "peak_allocated_mib",
        "peak_reserved_mib", "full_psnr", "blind_psnr", "interior_psnr", "depth_2_4_psnr",
        "depth_4_6_psnr", "depth_ge6_psnr", "boundary_psnr", "non_blind_psnr", "ssim",
        "finite", "output_max_abs_diff", "output_mean_abs_diff", "output_rms_diff",
        "deltaT_max_abs_diff", "yres_max_abs_diff", "bpred_changed_pixels", "mb_changed_pixels",
        "D_max_abs_diff", "D_mean_abs_diff", "D_rms_diff", "D_rel_l2",
        "V_max_abs_diff", "V_mean_abs_diff", "V_rms_diff", "V_rel_l2",
        "Q_max_abs_diff", "Q_mean_abs_diff", "Q_rms_diff", "Q_rel_l2",
        "neighbor_prob_max_abs_diff", "neighbor_prob_mean_abs_diff", "neighbor_prob_rms_diff",
        "neighbor_prob_rel_l2", "center_prob_max_abs_diff", "fx_max_abs_diff",
        "delta_scale_max_abs_diff", "warped_X_max_abs_diff", "trc_candidate_max_abs_diff",
        "head_out_max_abs_diff", "aux_input_max_abs_diff",
    ]
    perf_csv = out_dir / "validation_per_frame.csv"
    fcsv = open(perf_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fcsv, fieldnames=per_frame_fields)
    writer.writeheader()
    cap = core.Capture(model).__enter__()
    val_calls = 0
    try:
        for fi, row in enumerate(rows_sel):
            x, y, mask, name = frames[fi]
            require(name == row["image"], "Validation frame order mismatch")
            xg = x.unsqueeze(0).to(device)
            gt_u8 = _read_gray(Path(row["gt_path"]))
            gt_f64 = gt_u8.astype(np.float64)
            blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(name),
                                              row["center_frame"], *gt_u8.shape, cache)
            masks, _ = masks_for(blind)
            ref_out = None
            ref_arrs = None
            ref_caps = None
            frame_cache = {}
            for policy in core.ALL_POLICIES:
                cap.data = {}
                cap.probs = []
                cap.data["probs"] = cap.probs
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base_alloc = torch.cuda.memory_allocated(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = core.infer_policy(model, xg, cfg, policy)
                yv = out["Y_final"].float().clamp(0.0, 1.0)
                arr = yv[0, 0].detach().cpu().numpy().astype(np.float32)
                _u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
                torch.cuda.synchronize(device)
                ms = (time.perf_counter() - t0) * 1000.0
                pa = torch.cuda.max_memory_allocated(device) / 2**20
                pr = torch.cuda.max_memory_reserved(device) / 2**20
                val_calls += 1
                caps = cap.snapshot(out)
                arrs = active_cpu(out)
                reg_metrics, ssim = metrics_for_prediction(arr, gt_u8, gt_f64, blind, masks)
                for reg in REGIONS:
                    n, sse, _ = reg_metrics[reg]
                    pooled[policy][reg][0] += n
                    pooled[policy][reg][1] += sse
                ssim_sum[policy] += ssim
                times[policy].append(ms)
                peak_alloc[policy].append(pa)
                peak_res[policy].append(pr)
                # finite check on active outputs
                finite_ok = bool(np.isfinite(arr).all())
                for k, v in arrs.items():
                    finite_ok = finite_ok and bool(np.isfinite(v).all())
                # feature stats on GPU captures for selected keys (every policy)
                for key in STAT_KEYS:
                    t = caps.get(key)
                    if isinstance(t, (list, tuple)):
                        t = stack_capture_list(t)
                    if t is not None:
                        stt = tensor_stats_gpu(t)
                        add_feature_stats(feature_stats[policy], key, stt)
                        finite_ok = finite_ok and stt["finite"]
                        if key in PROTECTED_DTYPE_KEYS:
                            dtype_sets[policy].setdefault(key, set()).add(str(t.dtype))
                finite_frame_ok[policy] = finite_frame_ok[policy] and finite_ok
                row_base = dict(
                    frame_index=fi, sequence=row["sequence"], image=name, policy=policy,
                    e2e_ms=ms, peak_allocated_mib=pa, peak_reserved_mib=pr,
                    full_psnr=reg_metrics["full"][2], blind_psnr=reg_metrics["blind"][2],
                    interior_psnr=reg_metrics["interior"][2], depth_2_4_psnr=reg_metrics["depth_2_4"][2],
                    depth_4_6_psnr=reg_metrics["depth_4_6"][2], depth_ge6_psnr=reg_metrics["depth_ge6"][2],
                    boundary_psnr=reg_metrics["boundary"][2], non_blind_psnr=reg_metrics["non_blind"][2],
                    ssim=ssim, finite=finite_ok,
                )
                if policy == core.ORIGINAL:
                    ref_out, ref_arrs, ref_caps = out, arrs, caps
                    row_base.update(output_max_abs_diff=0.0, output_mean_abs_diff=0.0,
                                    output_rms_diff=0.0, deltaT_max_abs_diff=0.0,
                                    yres_max_abs_diff=0.0, bpred_changed_pixels=0,
                                    mb_changed_pixels=0)
                    # reference stats for all keys already added above; set per-frame ref metrics
                    ref_frames[fi] = dict(image=name, sequence=row["sequence"],
                                          full_psnr=reg_metrics["full"][2],
                                          region_psnr={r: reg_metrics[r][2] for r in REGIONS},
                                          ssim=ssim,
                                          max_abs_output=float(np.abs(arr).max()))
                    writer.writerow(row_base)
                    continue
                # Compare active CPU arrays against reference
                active_diffs = {}
                for k, a in arrs.items():
                    if k in ref_arrs:
                        active_diffs[k] = active_diff(a, ref_arrs[k])
                # Y_Res exact bitwise + mask changes
                if "Y_Res" in active_diffs:
                    yres_exact_all[policy] = yres_exact_all[policy] and active_diffs["Y_Res"]["equal"]
                if "B_pred" in active_diffs:
                    bpred_changed_total[policy] += active_diffs["B_pred"]["changed_pixels"]
                if "M_b" in active_diffs:
                    mb_changed_total[policy] += active_diffs["M_b"]["changed_pixels"]
                # Captured key diffs
                cap_diff = {}
                for key in DIFF_KEYS:
                    a = ref_caps.get(key)
                    b = caps.get(key)
                    if isinstance(a, (list, tuple)):
                        a = stack_capture_list(a)
                    if isinstance(b, (list, tuple)):
                        b = stack_capture_list(b)
                    if a is None and b is None:
                        continue
                    st = diff_stats_gpu(a, b)
                    add_diff_stats(diff_acc[policy], key, st)
                    cap_diff[key] = st
                    finite_frame_ok[policy] = finite_frame_ok[policy] and bool(st["finite"])
                # exactness check for FP32_FAST across every captured key available in both
                if policy == core.FP32_FAST:
                    for key in sorted(set(ref_caps) | set(caps)):
                        a = ref_caps.get(key)
                        b = caps.get(key)
                        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
                            aa = stack_capture_list(a) if isinstance(a, (list, tuple)) else a
                            bb = stack_capture_list(b) if isinstance(b, (list, tuple)) else b
                            eq = (a is None and b is None) or (len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b)))
                        elif a is None or b is None:
                            eq = a is None and b is None
                            aa, bb = None, None
                        else:
                            eq = bool(torch.equal(a, b))
                            aa, bb = a, b
                        fp32fast_keys_checked.add(key)
                        if not eq:
                            fp32fast_exact = False
                            md = None
                            if aa is not None and bb is not None:
                                md = float((aa.float() - bb.float()).abs().max())
                            fp32fast_mismatches.append(dict(frame=name, key=key, max_abs_diff=md))
                    for k in ACTIVE_KEYS:
                        if k in active_diffs:
                            fp32fast_keys_checked.add("active_" + k)
                            if not active_diffs[k]["equal"]:
                                fp32fast_exact = False
                                fp32fast_mismatches.append(dict(frame=name, key="active_" + k,
                                                                max_abs_diff=active_diffs[k]["max_abs_diff"]))
                # output diff distribution for mixed policies
                y_diff = np.abs(arr.astype(np.float64) - ref_arrs["Y_final"].astype(np.float64))
                if policy in mixed_diff_hist:
                    h = mixed_diff_hist[policy]
                    h["total"] += int(y_diff.size)
                    h["sum_abs"] += float(y_diff.sum())
                    h["sum_sq"] += float(np.square(y_diff).sum())
                    h["max_abs"] = max(h["max_abs"], float(y_diff.max()))
                    for bi in range(len(OUT_DIFF_BINS) - 1):
                        lo, hi = OUT_DIFF_BINS[bi], OUT_DIFF_BINS[bi + 1]
                        # half-open [lo, hi), last includes 1.0
                        if bi == len(OUT_DIFF_BINS) - 2:
                            cnt = int(((y_diff >= lo) & (y_diff <= hi)).sum())
                        else:
                            cnt = int(((y_diff >= lo) & (y_diff < hi)).sum())
                        h["counts"][bi] += cnt
                    dt_diff = np.abs(arrs["delta_T"].astype(np.float64) - ref_arrs["delta_T"].astype(np.float64))
                    hd = deltaT_diff_hist[policy]
                    hd["total"] += int(dt_diff.size)
                    hd["sum_abs"] += float(dt_diff.sum())
                    hd["sum_sq"] += float(np.square(dt_diff).sum())
                    hd["max_abs"] = max(hd["max_abs"], float(dt_diff.max()))
                    for bi in range(len(OUT_DIFF_BINS) - 1):
                        lo, hi = OUT_DIFF_BINS[bi], OUT_DIFF_BINS[bi + 1]
                        if bi == len(OUT_DIFF_BINS) - 2:
                            cnt = int(((dt_diff >= lo) & (dt_diff <= hi)).sum())
                        else:
                            cnt = int(((dt_diff >= lo) & (dt_diff < hi)).sum())
                        hd["counts"][bi] += cnt
                # worst tracking for mixed policies (and any non-original)
                if policy in worst and fi in ref_frames:
                    w = worst[policy]
                    ref_m = ref_frames[fi]
                    drop_full = float(ref_m["full_psnr"] - reg_metrics["full"][2]) if reg_metrics["full"][2] is not None else None
                    if drop_full is not None and drop_full > w["full_drop"]["drop_db"]:
                        w["full_drop"] = dict(drop_db=drop_full, frame=name, ref_psnr=ref_m["full_psnr"],
                                              cand_psnr=reg_metrics["full"][2])
                    for r in REGIONS:
                        if ref_m["region_psnr"][r] is None or reg_metrics[r][2] is None:
                            continue
                        dr = float(ref_m["region_psnr"][r] - reg_metrics[r][2])
                        if dr > w["region_drop"][r]["drop_db"]:
                            w["region_drop"][r] = dict(drop_db=dr, frame=name, ref_psnr=ref_m["region_psnr"][r],
                                                       cand_psnr=reg_metrics[r][2])
                    od = active_diffs.get("Y_final", {})
                    if od.get("present") and od["max_abs_diff"] > w["max_output_diff"]["max_abs_diff"]:
                        w["max_output_diff"] = dict(max_abs_diff=od["max_abs_diff"], frame=name)
                    for k in ("D", "V", "Q"):
                        st = cap_diff.get(k)
                        if st and st.get("max_abs_diff") is not None and st["max_abs_diff"] > w["max_d_v_q_diff"]["max_abs_diff"]:
                            w["max_d_v_q_diff"] = dict(max_abs_diff=st["max_abs_diff"], frame=name, key=k)
                # build row
                out_st = cap_diff.get("out_Y_final", {})
                dt_st = cap_diff.get("out_delta_T", {})
                yres_st = cap_diff.get("out_Y_Res", {})
                row_out = dict(row_base)
                row_out.update(
                    output_max_abs_diff=out_st.get("max_abs_diff"),
                    output_mean_abs_diff=out_st.get("mean_abs_diff"),
                    output_rms_diff=out_st.get("rms_diff"),
                    deltaT_max_abs_diff=dt_st.get("max_abs_diff"),
                    yres_max_abs_diff=yres_st.get("max_abs_diff"),
                    bpred_changed_pixels=active_diffs.get("B_pred", {}).get("changed_pixels", 0),
                    mb_changed_pixels=active_diffs.get("M_b", {}).get("changed_pixels", 0),
                )
                for k in ("D", "V", "Q"):
                    st = cap_diff.get(k, {})
                    row_out[f"{k}_max_abs_diff"] = st.get("max_abs_diff")
                    row_out[f"{k}_mean_abs_diff"] = st.get("mean_abs_diff")
                    row_out[f"{k}_rms_diff"] = st.get("rms_diff")
                    row_out[f"{k}_rel_l2"] = st.get("rel_l2")
                for key, prefix in (("neighbor_probs", "neighbor_prob"), ("center_prob", "center_prob"),
                                    ("fx", "fx"), ("delta_scale", "delta_scale"),
                                    ("warped_X", "warped_X"), ("trc_candidate", "trc_candidate"),
                                    ("head_out", "head_out")):
                    st = cap_diff.get(key, {})
                    if prefix == "neighbor_prob":
                        row_out["neighbor_prob_max_abs_diff"] = st.get("max_abs_diff")
                        row_out["neighbor_prob_mean_abs_diff"] = st.get("mean_abs_diff")
                        row_out["neighbor_prob_rms_diff"] = st.get("rms_diff")
                        row_out["neighbor_prob_rel_l2"] = st.get("rel_l2")
                    else:
                        row_out[f"{prefix}_max_abs_diff"] = st.get("max_abs_diff")
                row_out["aux_input_max_abs_diff"] = cap_diff.get("aux_input", {}).get("max_abs_diff")
                writer.writerow(row_out)
                per_frame_rows.append(row_out)
            # end policies
        fcsv.flush()
    finally:
        fcsv.close()
        cap.__exit__(None, None, None)
    # finalize
    weights_after = sha256(core.FINAL_CKPT)
    state_after = core.state_tensor_hashes(model)
    pstate_after = core.precision_state()
    checks_state = dict(
        checkpoint_sha_before=weights_before, checkpoint_sha_after=weights_after,
        checkpoint_unchanged=(weights_before == weights_after == core.FINAL_SHA),
        model_state_unchanged=(state_before == state_after),
        precision_state_before=pstate, precision_state_after=pstate_after,
        precision_state_unchanged=(pstate == pstate_after),
        code_hashes=sha_all_tree(), code_hashes_match_start=(sha_all_tree() == code_hashes_start),
    )
    # pooled metrics per policy
    pooled_out = {}
    for p in core.ALL_POLICIES:
        pooled_out[p] = {}
        for r in REGIONS:
            n, sse = pooled[p][r]
            pooled_out[p][r] = dict(pixels=n, sse=sse, psnr=_psnr_from_sse(sse, n) if n else None)
        pooled_out[p]["ssim_mean"] = ssim_sum[p] / len(rows_sel)
    ref_pooled = pooled_out[core.ORIGINAL]
    # gate results
    mixed_gates = {}
    for p in core.MIXED_POLICIES:
        full_drop = ref_pooled["full"]["psnr"] - pooled_out[p]["full"]["psnr"]
        region_drops = {r: ref_pooled[r]["psnr"] - pooled_out[p][r]["psnr"] for r in REGIONS}
        other_region_drops = {r: region_drops[r] for r in REGIONS if r != "full"}
        ssim_drop = ref_pooled["ssim_mean"] - pooled_out[p]["ssim_mean"]
        worst_frame_drop = worst[p]["full_drop"]["drop_db"]
        finite_ok = finite_frame_ok[p] and all(
            v["finite_all"] for v in finalize_feature_stats(feature_stats[p]).values())
        dtype_ok = all(
            dtype_sets[p].get(k) == {"torch.float32"} for k in PROTECTED_DTYPE_KEYS if k in dtype_sets[p])
        # ensure all protected keys were observed at least once
        dtype_obs = {k: sorted(dtype_sets[p].get(k, set())) for k in PROTECTED_DTYPE_KEYS}
        gates = dict(
            all_finite=bool(finite_ok),
            y_res_bitwise_equal=bool(yres_exact_all[p]),
            b_pred_changed_pixels=int(bpred_changed_total[p]),
            m_b_changed_pixels=int(mb_changed_total[p]),
            b_pred_m_b_zero_change=bool(bpred_changed_total[p] == 0 and mb_changed_total[p] == 0),
            full_psnr_drop_db=float(full_drop),
            full_psnr_drop_le_0p01=bool(full_drop <= GATE["full_drop_max_db"]),
            region_psnr_drops_db={r: float(region_drops[r]) for r in REGIONS},
            other_region_psnr_drop_le_0p05=bool(all(region_drops[r] <= GATE["region_drop_max_db"] for r in other_region_drops)),
            ssim_mean_drop=float(ssim_drop),
            ssim_drop_le_0p0001=bool(ssim_drop <= GATE["ssim_drop_max"]),
            worst_frame_full_psnr_drop_db=float(worst_frame_drop),
            worst_frame_drop_le_0p05=bool(worst_frame_drop <= GATE["worst_frame_drop_max_db"]),
            deterministic_smoke_max_diff=float(json.loads(smoke_path.read_text())["policy_summary"][p]["determinism_max_diff"]),
            deterministic_smoke_ok=bool(json.loads(smoke_path.read_text())["policy_summary"][p]["determinism_max_diff"] <= GATE["det_smoke_max_diff"]),
            protected_dtypes_float32=bool(dtype_ok and all(len(dtype_obs[k]) > 0 for k in PROTECTED_DTYPE_KEYS)),
            protected_dtypes_observed=dtype_obs,
            max_abs_output_change=float(worst[p]["max_output_diff"]["max_abs_diff"]),
            max_abs_output_change_warning_gt_0p10=bool(worst[p]["max_output_diff"]["max_abs_diff"] > 0.10),
            weights_and_identity_unchanged=bool(checks_state["checkpoint_unchanged"] and checks_state["model_state_unchanged"] and checks_state["precision_state_unchanged"]),
        )
        gates["passed"] = bool(all([
            gates["all_finite"], gates["y_res_bitwise_equal"], gates["b_pred_m_b_zero_change"],
            gates["full_psnr_drop_le_0p01"], gates["other_region_psnr_drop_le_0p05"],
            gates["ssim_drop_le_0p0001"], gates["worst_frame_drop_le_0p05"],
            gates["deterministic_smoke_ok"], gates["protected_dtypes_float32"],
            gates["weights_and_identity_unchanged"],
        ]))
        mixed_gates[p] = gates
    fp32fast_gate = dict(
        all_finite=bool(finite_frame_ok[core.FP32_FAST]),
        exact_all_active_and_captured=bool(fp32fast_exact),
        active_yres_equal=bool(yres_exact_all[core.FP32_FAST]),
        active_bpred_changed_pixels=int(bpred_changed_total[core.FP32_FAST]),
        active_mb_changed_pixels=int(mb_changed_total[core.FP32_FAST]),
        keys_checked=sorted(fp32fast_keys_checked),
        mismatches=fp32fast_mismatches[:20],
        mismatch_count=len(fp32fast_mismatches),
        weights_and_identity_unchanged=bool(checks_state["checkpoint_unchanged"] and checks_state["model_state_unchanged"] and checks_state["precision_state_unchanged"]),
    )
    fp32fast_gate["passed"] = bool(fp32fast_gate["all_finite"] and fp32fast_gate["exact_all_active_and_captured"]
                                    and fp32fast_gate["weights_and_identity_unchanged"])
    # efficiency summaries
    efficiency = {}
    for p in core.ALL_POLICIES:
        efficiency[p] = dict(
            e2e_times=summarize_times(times[p]),
            peak_allocated_mib=dict(max=float(max(peak_alloc[p])), mean=float(np.mean(peak_alloc[p])),
                                    min=float(min(peak_alloc[p]))),
            peak_reserved_mib=dict(max=float(max(peak_res[p])), mean=float(np.mean(peak_res[p])),
                                   min=float(min(peak_res[p]))),
        )
    # JSON-serializable diagnostic summaries
    feature_summary = {p: finalize_feature_stats(feature_stats[p]) for p in core.ALL_POLICIES}
    diff_summary = {p: finalize_diff_stats(diff_acc[p]) for p in core.ALL_POLICIES}
    mixed_gate_out = jsonable(mixed_gates)
    # output histogram summary
    def hist_out(h):
        return dict(bin_edges=OUT_DIFF_BINS,
                    counts=h["counts"], total=h["total"],
                    fractions=[c / h["total"] if h["total"] else None for c in h["counts"]],
                    mean_abs=h["sum_abs"] / h["total"] if h["total"] else 0.0,
                    rms=math.sqrt(h["sum_sq"] / h["total"]) if h["total"] else 0.0,
                    max_abs=h["max_abs"])
    # selection & lock
    passing_mixed = [p for p in core.MIXED_POLICIES if mixed_gates[p]["passed"]]
    selection = {}
    if passing_mixed:
        # choose fastest by unified validation mean end-to-end time
        means = {p: efficiency[p]["e2e_times"]["mean_ms"] for p in passing_mixed}
        min_mean = min(means.values())
        tied = [p for p in passing_mixed if means[p] == min_mean]
        if len(tied) > 1:
            # lower peak allocated (max across frames), then pre-registered order
            min_peak = min(efficiency[p]["peak_allocated_mib"]["max"] for p in tied)
            tied = [p for p in tied if efficiency[p]["peak_allocated_mib"]["max"] == min_peak]
        tied = sorted(tied, key=lambda p: core.MIXED_POLICIES.index(p))
        selected = tied[0]
        selection = dict(mode="fastest_passing_mixed_by_validation_mean_e2e", passing_mixed=passing_mixed,
                         validation_mean_ms=means, tie_resolution=tied, selected=selected)
    elif fp32fast_gate["passed"] and efficiency[core.FP32_FAST]["e2e_times"]["mean_ms"] < efficiency[core.ORIGINAL]["e2e_times"]["mean_ms"]:
        selected = core.FP32_FAST
        selection = dict(mode="fallback_fp32fast_exact_and_faster", passing_mixed=[], selected=selected,
                         validation_mean_ms=dict(FP32_FAST=efficiency[core.FP32_FAST]["e2e_times"]["mean_ms"],
                                                 original_fp32=efficiency[core.ORIGINAL]["e2e_times"]["mean_ms"]))
    else:
        selected = core.ORIGINAL
        selection = dict(mode="fallback_original_fp32", passing_mixed=[], selected=selected,
                         fp32fast_passed=fp32fast_gate["passed"],
                         fp32fast_faster=(efficiency[core.FP32_FAST]["e2e_times"]["mean_ms"] < efficiency[core.ORIGINAL]["e2e_times"]["mean_ms"]),
                         validation_mean_ms=dict(FP32_FAST=efficiency[core.FP32_FAST]["e2e_times"]["mean_ms"],
                                                 original_fp32=efficiency[core.ORIGINAL]["e2e_times"]["mean_ms"]))
    # write per-frame comparison already written; ensure columns keys present in all rows
    call_counts = dict(
        warmup_window_forwards=warmup_calls,
        validation_window_forwards=val_calls,
        validation_policies=len(core.ALL_POLICIES),
        validation_frames=len(rows_sel),
        total_window_forwards=warmup_calls + val_calls,
        head_calls=warmup_calls + val_calls,
        neighbor_probability_calls=4 * (warmup_calls + val_calls),
        center_detect_calls=warmup_calls + val_calls,
        note="One window forward includes 4 neighbor frame_probability calls + 1 center detect_net call; per candidate 316 validation windows; FP32-FAST adds 316 verification windows vs original plan.",
    )
    gpu_seconds = time.time() - t_proc_start
    summary = dict(
        stage="full_validation_316" if args.frames_limit is None else f"debug_validation_{args.frames_limit}",
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        validation_manifest=str(core.VAL_MANIFEST), validation_manifest_sha256=core.VAL_MANIFEST_SHA,
        frames=len(rows_sel), policies=list(core.ALL_POLICIES),
        policy_descriptions=core.POLICY_DESCRIPTIONS,
        gate_thresholds=GATE, checks_state=checks_state,
        fp32_fast_equivalence=fp32fast_gate,
        mixed_gates=mixed_gate_out,
        selection=selection,
        efficiency=efficiency,
        pooled_metrics=pooled_out,
        feature_stats=feature_summary,
        diff_stats=diff_summary,
        output_diff_histogram={p: hist_out(mixed_diff_hist[p]) for p in core.MIXED_POLICIES},
        delta_T_diff_histogram={p: hist_out(deltaT_diff_hist[p]) for p in core.MIXED_POLICIES},
        worst_frames={p: jsonable(worst[p]) for p in core.MIXED_POLICIES},
        call_counts=call_counts,
        gpu_seconds=gpu_seconds,
        smoke_summary_path=str(smoke_path), audit_path=str(audit_path),
        code_hashes=code_hashes_start,
        selected_policy=selected,
    )
    _atomic_json(out_dir / "validation_summary.json", summary)
    # pooled CSV
    with open(out_dir / "validation_pooled_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "region", "pixels", "sse", "psnr", "ssim_mean"])
        w.writeheader()
        for p in core.ALL_POLICIES:
            for r in REGIONS:
                row = dict(policy=p, region=r, **pooled_out[p][r], ssim_mean=pooled_out[p]["ssim_mean"])
                w.writerow(row)
    _atomic_json(out_dir / "FP32_FAST_EQUIVALENCE.json", dict(
        passed=fp32fast_gate["passed"], exact_all_active_and_captured=fp32fast_exact,
        frames=len(rows_sel), checks=fp32fast_gate, state_checks=checks_state,
        note="bitwise torch.equal/np.array_equal across every active output and captured key on every validation frame",
    ))
    # lock file (only after full validation and required prerequisites)
    lock = dict(
        locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        selected_policy=selected,
        selection=selection,
        policy_descriptions=core.POLICY_DESCRIPTIONS,
        checkpoint_sha256=core.FINAL_SHA, checkpoint_path=str(core.FINAL_CKPT),
        inference_cfg_path=str(core.FINAL_CFG),
        inference_cfg_sha256=core.sha256_file(core.FINAL_CFG),
        validation_manifest=str(core.VAL_MANIFEST), validation_manifest_sha256=core.VAL_MANIFEST_SHA,
        implementation_files_sha256=code_hashes_start,
        validation_summary_path=str(out_dir / "validation_summary.json"),
        validation_summary_sha256=sha256(out_dir / "validation_summary.json"),
        validation_per_frame_sha256=sha256(out_dir / "validation_per_frame.csv"),
        validation_pooled_sha256=sha256(out_dir / "validation_pooled_metrics.csv"),
        smoke_summary_sha256=sha256(smoke_path),
        audit_sha256=sha256(audit_path),
        precision_state=pstate,
        gate_thresholds=GATE,
        passing_mixed=passing_mixed,
        fp32fast_passed=fp32fast_gate["passed"],
    )
    if args.frames_limit is None:
        _atomic_json(ROOT / "POLICY_LOCK.json", lock)
    print("VALIDATION_OK", "selected", selected, "fp32fast", fp32fast_gate["passed"],
          "mixed", {p: mixed_gates[p]["passed"] for p in core.MIXED_POLICIES},
          "gpu_seconds", round(gpu_seconds, 1), "frames", len(rows_sel), flush=True)
    if not fp32fast_gate["passed"]:
        print("FP32_FAST_NOT_EQUIVALENT", fp32fast_gate["mismatch_count"], fp32fast_gate["mismatches"][:5])
    for p in core.MIXED_POLICIES:
        g = mixed_gates[p]
        print(p, "passed", g["passed"], "full_drop", g["full_psnr_drop_db"],
              "worst_frame", g["worst_frame_full_psnr_drop_db"], "ssim_drop", g["ssim_mean_drop"],
              "masks", g["b_pred_changed_pixels"], g["m_b_changed_pixels"],
              "regions_ok", g["other_region_psnr_drop_le_0p05"], "finite", g["all_finite"],
              "dtypes", g["protected_dtypes_float32"], "mean_ms", efficiency[p]["e2e_times"]["mean_ms"],
              flush=True)


if __name__ == "__main__":
    main()
