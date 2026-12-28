#!/usr/bin/env python3
"""Crash-resume completion of the 316-center Block-v1 validation.

A Windows host BSOD (0x50, suspected nvlddmkm.sys) abruptly terminated WSL and
the original validation process at 2026-12-27 19:00:41 CST (11:00:41 UTC)
after 245 complete frames (frames 0..244) plus a partial frame 245.  The
original partial CSV/log are preserved byte-identical under
ROOT/crash_incident/validation_partial.  This script:
  1. verifies the preserved partial site and code identity;
  2. re-runs the last completed frame (start-1) as a fresh-process determinism
     seam check against the preserved CSV;
  3. continues the identical validation protocol for frames start..315 using
     the frozen core/validate implementation (all policies, timing, captures,
     per-frame CSV, feature/diff stats, histograms, gates);
  4. replays preserved partial per-frame rows into the pooled/SSIM/worst/
     diff/FP32-FAST equivalence accumulators (reconstructed SSE from stored
     per-frame PSNR and CPU-region pixel counts; exact per-frame rows);
  5. writes the combined 316-frame CSV, summary/pooled/equivalence JSON and
     POLICY_LOCK.json.

Partial frames do not carry the raw in-memory feature-stat/histogram samples
(lost in the host BSOD); those two diagnostics are recorded for the resumed
frames (245..315) only and explicitly flagged in the summary/report.  All
accuracy gates, per-frame metrics, worst-frame/region, FP32-FAST equivalence
checks and timing/memory summaries cover all 316 centers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from auxq_mixed_precision import core
from auxq_mixed_precision import validate as V
from evaluation import evaluate as formal_metrics
from ipt_experiments.evaluation import _ground_truth_blind_mask, _psnr_from_sse, _read_gray
from ipt_experiments.paired_outputs import masks_for
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256

ROOT = V.ROOT
REGIONS = V.REGIONS
ACTIVE_KEYS = V.ACTIVE_KEYS
STAT_KEYS = V.STAT_KEYS
DIFF_KEYS = V.DIFF_KEYS
PROTECTED_DTYPE_KEYS = V.PROTECTED_DTYPE_KEYS
OUT_DIFF_BINS = V.OUT_DIFF_BINS
GATE = V.GATE
SMOKE_FRAMES = V.SMOKE_FRAMES
require = core.require
jsonable = V.jsonable

PSNR_COL = {"full": "full_psnr", "blind": "blind_psnr", "interior": "interior_psnr",
            "depth_2_4": "depth_2_4_psnr", "depth_4_6": "depth_4_6_psnr",
            "depth_ge6": "depth_ge6_psnr", "boundary": "boundary_psnr", "non_blind": "non_blind_psnr"}
FULL_DIFF_MAP = {
    "out_Y_final": ("output_max_abs_diff", "output_mean_abs_diff", "output_rms_diff", None),
    "D": ("D_max_abs_diff", "D_mean_abs_diff", "D_rms_diff", "D_rel_l2"),
    "V": ("V_max_abs_diff", "V_mean_abs_diff", "V_rms_diff", "V_rel_l2"),
    "Q": ("Q_max_abs_diff", "Q_mean_abs_diff", "Q_rms_diff", "Q_rel_l2"),
    "neighbor_probs": ("neighbor_prob_max_abs_diff", "neighbor_prob_mean_abs_diff",
                       "neighbor_prob_rms_diff", "neighbor_prob_rel_l2"),
}
MAX_DIFF_MAP = {
    "out_delta_T": "deltaT_max_abs_diff",
    "out_Y_Res": "yres_max_abs_diff",
    "center_prob": "center_prob_max_abs_diff",
    "fx": "fx_max_abs_diff",
    "delta_scale": "delta_scale_max_abs_diff",
    "warped_X": "warped_X_max_abs_diff",
    "trc_candidate": "trc_candidate_max_abs_diff",
    "head_out": "head_out_max_abs_diff",
    "aux_input": "aux_input_max_abs_diff",
}
FP32FAST_CSV_ZERO_COLS = [
    "output_max_abs_diff", "output_mean_abs_diff", "output_rms_diff",
    "deltaT_max_abs_diff", "yres_max_abs_diff", "bpred_changed_pixels",
    "mb_changed_pixels", "D_max_abs_diff", "D_mean_abs_diff", "D_rms_diff",
    "V_max_abs_diff", "V_mean_abs_diff", "V_rms_diff", "Q_max_abs_diff",
    "Q_mean_abs_diff", "Q_rms_diff", "neighbor_prob_max_abs_diff",
    "neighbor_prob_mean_abs_diff", "neighbor_prob_rms_diff",
    "center_prob_max_abs_diff", "fx_max_abs_diff", "delta_scale_max_abs_diff",
    "warped_X_max_abs_diff", "trc_candidate_max_abs_diff",
    "head_out_max_abs_diff", "aux_input_max_abs_diff",
]


def fnum(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "validation")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    incident_dir = ROOT / "crash_incident"
    partial_dir = incident_dir / "validation_partial"
    partial_csv = partial_dir / "validation_per_frame.csv"
    partial_log = incident_dir / "validation.log"
    require(partial_csv.is_file() and partial_log.is_file(), "Preserved partial site missing")
    partial_sha = sha256(partial_csv)
    log_sha = sha256(partial_log)
    require(partial_sha == "b4db13155df13f92ba0f2e5fc0de6af1be5ac4bb8a5052e4ff7326e5b96cac46",
            "Preserved partial CSV changed")
    require(log_sha == "6ed95bf64b201057e545e73f0ffed6065c8fcd532254c094932be0d6235bcea2",
            "Preserved partial log changed")
    # Prerequisites unchanged from validate.py.
    audit_path = ROOT / "fp32_fast_audit" / "dependency_audit.json"
    smoke_path = ROOT / "smoke" / "smoke_summary.json"
    smoke = json.loads(smoke_path.read_text())
    require(audit_path.is_file() and json.loads(audit_path.read_text())["all_checks_passed"],
            "FP32-FAST CPU audit missing/failed")
    require(smoke_path.is_file() and smoke["all_checks_passed"], "Fixed engineering smoke missing/failed")
    require(core.sha256_file(core.VAL_MANIFEST) == core.VAL_MANIFEST_SHA, "Validation manifest SHA changed")
    require(core.sha256_file(core.FINAL_CKPT) == core.FINAL_SHA, "Final checkpoint SHA changed")
    require(core.sha256_file(core.FINAL_CFG) == "562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579",
            "Final inference.cfg SHA changed")
    rows_all = list(csv.DictReader(open(core.VAL_MANIFEST, encoding="utf-8")))
    require(len(rows_all) == 316, "Validation manifest must have 316 centers")
    # Parse preserved partial CSV.
    with open(partial_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames)
        partial_rows_raw = list(reader)
    by_frame = defaultdict(dict)
    for r in partial_rows_raw:
        by_frame[int(r["frame_index"])][r["policy"]] = r
    complete = sorted(fi for fi, pols in by_frame.items() if set(pols) == set(core.ALL_POLICIES))
    require(complete == list(range(len(complete))), "Partial complete frames are not contiguous from 0")
    start = len(complete)
    require(0 < start < len(rows_all), "Nothing to resume or already complete")
    require(all(set(by_frame.get(fi, {})) == set(core.ALL_POLICIES) for fi in range(start)),
            "Partial replay set mismatch")
    partial_rows = [by_frame[fi][p] for fi in range(start) for p in core.ALL_POLICIES]
    partial_complete_sha = sha256(partial_csv)
    # CPU region pixel counts for partial frames (needed to reconstruct pooled SSE).
    region_n = {}
    cache = {}
    for fi in range(start):
        row = rows_all[fi]
        gt_u8 = _read_gray(Path(row["gt_path"]))
        blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(row["image"]),
                                         row["center_frame"], *gt_u8.shape, cache)
        masks, _ = masks_for(blind)
        region_n[fi] = {r: int(masks[r].sum()) for r in REGIONS}
    # Load model and verify state.
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    cfg, model, st, ident = core.load_final_model(device)
    weights_before = sha256(core.FINAL_CKPT)
    state_before = core.state_tensor_hashes(model)
    pstate = core.precision_state()
    code_hashes_start = V.sha_all_tree()
    require(pstate["deterministic_algorithms"] and not pstate["cudnn_allow_tf32"]
            and not pstate["cuda_matmul_allow_tf32"] and pstate["float32_matmul_precision"] == "highest",
            "Precision state must be FP32/TF32-off/deterministic/highest")
    t_proc_start = time.time()
    val_calls = 0
    warmup_calls = 0
    # Accumulators.
    pooled = {p: {r: [0, 0.0] for r in REGIONS} for p in core.ALL_POLICIES}
    ssim_sum = {p: 0.0 for p in core.ALL_POLICIES}
    times = {p: [] for p in core.ALL_POLICIES}
    peak_alloc = {p: [] for p in core.ALL_POLICIES}
    peak_res = {p: [] for p in core.ALL_POLICIES}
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
    fp32fast_partial_cols_verified = []
    mixed_diff_hist = {p: dict(counts=[0] * (len(OUT_DIFF_BINS) - 1), total=0,
                               sum_abs=0.0, sum_sq=0.0, max_abs=0.0) for p in core.MIXED_POLICIES}
    deltaT_diff_hist = {p: dict(counts=[0] * (len(OUT_DIFF_BINS) - 1), total=0,
                                sum_abs=0.0, sum_sq=0.0, max_abs=0.0) for p in core.MIXED_POLICIES}
    partial_max_extra = {p: {} for p in core.MIXED_POLICIES + (core.FP32_FAST,)}
    key_n = {p: {} for p in core.MIXED_POLICIES + (core.FP32_FAST,)}
    partial_roundtrip_err = 0.0
    # Replay partial per-frame metrics/timing/SSIM/masks/FP32-FAST CSV checks.
    for fi in range(start):
        nreg = region_n[fi]
        for policy in core.ALL_POLICIES:
            r = by_frame[fi][policy]
            for reg in REGIONS:
                n = nreg[reg]
                ps = fnum(r[PSNR_COL[reg]])
                if n > 0 and ps is not None and math.isfinite(ps):
                    sse_rec = n * (255.0 ** 2) * (10.0 ** (-ps / 10.0))
                    pooled[policy][reg][0] += n
                    pooled[policy][reg][1] += sse_rec
                    rt = abs(_psnr_from_sse(sse_rec, n) - ps)
                    partial_roundtrip_err = max(partial_roundtrip_err, rt)
            ssim_sum[policy] += float(r["ssim"])
            times[policy].append(float(r["e2e_ms"]))
            peak_alloc[policy].append(float(r["peak_allocated_mib"]))
            peak_res[policy].append(float(r["peak_reserved_mib"]))
            finite_frame_ok[policy] = finite_frame_ok[policy] and (str(r["finite"]) == "True")
            if policy == core.ORIGINAL:
                continue
            yres_exact_all[policy] = yres_exact_all[policy] and (float(r["yres_max_abs_diff"]) == 0.0)
            bpred_changed_total[policy] += int(float(r["bpred_changed_pixels"] or 0))
            mb_changed_total[policy] += int(float(r["mb_changed_pixels"] or 0))
            if policy in partial_max_extra:
                for key, col in MAX_DIFF_MAP.items():
                    v = float(r[col] or 0.0)
                    e = partial_max_extra[policy].setdefault(
                        key, dict(frames=0, frames_nonzero=0, max_abs_diff=0.0, equal_all=True))
                    e["frames"] += 1
                    e["max_abs_diff"] = max(e["max_abs_diff"], v)
                    if v > 0:
                        e["frames_nonzero"] += 1
                        e["equal_all"] = False
                for key in ("D", "V", "Q", "neighbor_probs", "out_Y_final"):
                    pass  # handled after continuation via full stats
            if policy == core.FP32_FAST:
                bad = []
                for col in FP32FAST_CSV_ZERO_COLS:
                    v = float(r[col] or 0.0)
                    if v != 0.0:
                        bad.append(dict(frame=r["image"], column=col, value=v))
                if bad:
                    fp32fast_exact = False
                    fp32fast_mismatches.extend(bad[:5])
                else:
                    fp32fast_keys_checked.update("partial_csv_" + c for c in FP32FAST_CSV_ZERO_COLS)
                    fp32fast_partial_cols_verified = list(FP32FAST_CSV_ZERO_COLS)
    print(f"[RESUME] replayed {start} partial frames; reconstruction PSNR roundtrip max err {partial_roundtrip_err:.3e}", flush=True)
    # Frame loader for continuation.
    frames = Frames(rows_all)
    # Warmup identical to original validation (2 smoke frames x 5 policies = 10).
    warmup_rows = [next(r for r in rows_all if r["image"] == img) for img in SMOKE_FRAMES]
    warmup_frames = Frames(warmup_rows)
    for wi in range(len(warmup_rows)):
        x, _, _, _ = warmup_frames[wi]
        xg = x.unsqueeze(0).to(device)
        for policy in core.ALL_POLICIES:
            with torch.inference_mode():
                _ = core.infer_policy(model, xg, cfg, policy)
            warmup_calls += 1
        torch.cuda.synchronize(device)
    print(f"[RESUME] warmup calls {warmup_calls}", flush=True)
    cap = core.Capture(model).__enter__()
    # Helper to run one frame and return row dicts + internal per-policy info.
    def run_frame(fi, update_state=True):
        nonlocal val_calls
        row = rows_all[fi]
        x, y, mask, name = frames[fi]
        require(name == row["image"], "Validation frame order mismatch")
        xg = x.unsqueeze(0).to(device)
        gt_u8 = _read_gray(Path(row["gt_path"]))
        gt_f64 = gt_u8.astype(np.float64)
        blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(name),
                                          row["center_frame"], *gt_u8.shape, cache)
        masks, _ = masks_for(blind)
        ref_out = ref_arrs = ref_caps = None
        out_rows = []
        infos = {}
        for policy in core.ALL_POLICIES:
            cap.data = {}
            cap.probs = []
            cap.data["probs"] = cap.probs
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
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
            arrs = V.active_cpu(out)
            reg_metrics, ssim = V.metrics_for_prediction(arr, gt_u8, gt_f64, blind, masks)
            finite_ok = bool(np.isfinite(arr).all())
            for k, v in arrs.items():
                finite_ok = finite_ok and bool(np.isfinite(v).all())
            row_base = dict(
                frame_index=fi, sequence=row["sequence"], image=name, policy=policy,
                e2e_ms=ms, peak_allocated_mib=pa, peak_reserved_mib=pr,
                full_psnr=reg_metrics["full"][2], blind_psnr=reg_metrics["blind"][2],
                interior_psnr=reg_metrics["interior"][2], depth_2_4_psnr=reg_metrics["depth_2_4"][2],
                depth_4_6_psnr=reg_metrics["depth_4_6"][2], depth_ge6_psnr=reg_metrics["depth_ge6"][2],
                boundary_psnr=reg_metrics["boundary"][2], non_blind_psnr=reg_metrics["non_blind"][2],
                ssim=ssim, finite=finite_ok)
            if policy == core.ORIGINAL:
                ref_out, ref_arrs, ref_caps = out, arrs, caps
                row_base.update(output_max_abs_diff=0.0, output_mean_abs_diff=0.0,
                                output_rms_diff=0.0, deltaT_max_abs_diff=0.0,
                                yres_max_abs_diff=0.0, bpred_changed_pixels=0,
                                mb_changed_pixels=0)
                out_rows.append(row_base)
                infos[policy] = dict(caps=caps, arrs=arrs, reg_metrics=reg_metrics, ssim=ssim,
                                     ms=ms, pa=pa, pr=pr, finite_ok=finite_ok, row=row_base,
                                     arr=arr, name=name, fi=fi)
                continue
            active_diffs = {}
            for k, a in arrs.items():
                if k in ref_arrs:
                    active_diffs[k] = V.active_diff(a, ref_arrs[k])
            cap_diff = {}
            for key in DIFF_KEYS:
                a = ref_caps.get(key)
                b = caps.get(key)
                if isinstance(a, (list, tuple)):
                    a = V.stack_capture_list(a)
                if isinstance(b, (list, tuple)):
                    b = V.stack_capture_list(b)
                if a is None and b is None:
                    continue
                st = V.diff_stats_gpu(a, b)
                cap_diff[key] = st
                finite_ok = finite_ok and bool(st["finite"])
            row_base["finite"] = finite_ok
            row_out = dict(row_base)
            out_st = cap_diff.get("out_Y_final", {})
            dt_st = cap_diff.get("out_delta_T", {})
            yres_st = cap_diff.get("out_Y_Res", {})
            row_out.update(
                output_max_abs_diff=out_st.get("max_abs_diff"),
                output_mean_abs_diff=out_st.get("mean_abs_diff"),
                output_rms_diff=out_st.get("rms_diff"),
                deltaT_max_abs_diff=dt_st.get("max_abs_diff"),
                yres_max_abs_diff=yres_st.get("max_abs_diff"),
                bpred_changed_pixels=active_diffs.get("B_pred", {}).get("changed_pixels", 0),
                mb_changed_pixels=active_diffs.get("M_b", {}).get("changed_pixels", 0))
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
            out_rows.append(row_out)
            infos[policy] = dict(caps=caps, arrs=arrs, reg_metrics=reg_metrics, ssim=ssim,
                                 ms=ms, pa=pa, pr=pr, finite_ok=finite_ok, row=row_out,
                                 active_diffs=active_diffs, cap_diff=cap_diff, arr=arr,
                                 name=name, fi=fi)
        return out_rows, infos, masks
    # Seam check: re-run last complete frame (start-1) in fresh process and compare to preserved CSV.
    seam_rows, seam_infos, _ = run_frame(start - 1, update_state=False)
    seam_mismatches = []
    seam_fields_checked = ["full_psnr", "blind_psnr", "interior_psnr", "depth_2_4_psnr",
                           "depth_4_6_psnr", "depth_ge6_psnr", "boundary_psnr", "non_blind_psnr", "ssim"]
    seam_diff_fields = ["output_max_abs_diff", "output_mean_abs_diff", "output_rms_diff",
                        "deltaT_max_abs_diff", "yres_max_abs_diff", "bpred_changed_pixels",
                        "mb_changed_pixels", "D_max_abs_diff", "D_mean_abs_diff", "D_rms_diff",
                        "D_rel_l2", "V_max_abs_diff", "V_mean_abs_diff", "V_rms_diff", "V_rel_l2",
                        "Q_max_abs_diff", "Q_mean_abs_diff", "Q_rms_diff", "Q_rel_l2",
                        "neighbor_prob_max_abs_diff", "neighbor_prob_mean_abs_diff",
                        "neighbor_prob_rms_diff", "neighbor_prob_rel_l2",
                        "center_prob_max_abs_diff", "fx_max_abs_diff", "delta_scale_max_abs_diff",
                        "warped_X_max_abs_diff", "trc_candidate_max_abs_diff",
                        "head_out_max_abs_diff", "aux_input_max_abs_diff"]
    max_seam_diff = 0.0
    for row_out in seam_rows:
        fi = int(row_out["frame_index"])
        policy = row_out["policy"]
        ref = by_frame[fi][policy]
        for fld in seam_fields_checked + (seam_diff_fields if policy != core.ORIGINAL else []):
            a = fnum(row_out.get(fld))
            b = fnum(ref.get(fld))
            if a is None and b is None:
                continue
            if a is None or b is None:
                seam_mismatches.append(dict(frame=fi, policy=policy, field=fld, new=a, old=b))
                continue
            d = abs(a - b)
            max_seam_diff = max(max_seam_diff, d)
            if d > 1e-9 * max(1.0, abs(b)):
                seam_mismatches.append(dict(frame=fi, policy=policy, field=fld, new=a, old=b, diff=d))
    seam_ok = len(seam_mismatches) == 0
    print(f"[RESUME] seam check frame {start-1}: ok={seam_ok} max_abs_diff={max_seam_diff:.3e} mismatches={len(seam_mismatches)}", flush=True)
    _atomic_json(incident_dir / "SEAM_CHECK.json", dict(
        frame_index=start - 1, image=rows_all[start - 1]["image"], ok=seam_ok,
        max_abs_diff=max_seam_diff, mismatches=seam_mismatches[:20], mismatch_count=len(seam_mismatches),
        fields_checked=seam_fields_checked, diff_fields_checked=seam_diff_fields,
        note="Fresh-process re-run of last preserved complete frame vs preserved per-frame CSV; same implementation path; tolerance 1e-9 relative."))
    if not seam_ok:
        raise ValueError("Determinism seam check failed; stopping and preserving site")
    seam_calls = val_calls
    val_calls = 0
    # Continuation loop frames start..315 with full protocol and accumulators.
    perf_csv = out_dir / "validation_per_frame.csv"
    fcsv = open(perf_csv, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fcsv, fieldnames=header)
    writer.writeheader()
    for r in partial_rows:
        writer.writerow(r)
    new_rows = []
    try:
        for fi in range(start, len(rows_all)):
            out_rows, infos, masks = run_frame(fi, update_state=True)
            ref_info = infos[core.ORIGINAL]
            ref_arrs = ref_info["arrs"]
            ref_caps = ref_info["caps"]
            ref_row = ref_info["row"]
            for policy in core.ALL_POLICIES:
                info = infos[policy]
                caps = info["caps"]
                arrs = info["arrs"]
                reg_metrics = info["reg_metrics"]
                ssim = info["ssim"]
                for reg in REGIONS:
                    n, sse, _ = reg_metrics[reg]
                    pooled[policy][reg][0] += n
                    pooled[policy][reg][1] += sse
                ssim_sum[policy] += ssim
                times[policy].append(info["ms"])
                peak_alloc[policy].append(info["pa"])
                peak_res[policy].append(info["pr"])
                finite_ok = info["finite_ok"]
                for key in STAT_KEYS:
                    t = caps.get(key)
                    if isinstance(t, (list, tuple)):
                        t = V.stack_capture_list(t)
                    if t is not None:
                        stt = V.tensor_stats_gpu(t)
                        V.add_feature_stats(feature_stats[policy], key, stt)
                        finite_ok = finite_ok and stt["finite"]
                        if key in PROTECTED_DTYPE_KEYS:
                            dtype_sets[policy].setdefault(key, set()).add(str(t.dtype))
                finite_frame_ok[policy] = finite_frame_ok[policy] and finite_ok
                info["row"]["finite"] = finite_ok
                if policy == core.ORIGINAL:
                    continue
                active_diffs = info["active_diffs"]
                if "Y_Res" in active_diffs:
                    yres_exact_all[policy] = yres_exact_all[policy] and active_diffs["Y_Res"]["equal"]
                if "B_pred" in active_diffs:
                    bpred_changed_total[policy] += active_diffs["B_pred"]["changed_pixels"]
                if "M_b" in active_diffs:
                    mb_changed_total[policy] += active_diffs["M_b"]["changed_pixels"]
                cap_diff = info["cap_diff"]
                for key in DIFF_KEYS:
                    st = cap_diff.get(key)
                    if st is None:
                        continue
                    V.add_diff_stats(diff_acc[policy], key, st)
                    if st.get("n"):
                        prev = key_n[policy].get(key)
                        if prev is None:
                            key_n[policy][key] = st["n"]
                        elif prev != st["n"]:
                            raise ValueError(f"Inconsistent key n for {policy}/{key}: {prev} vs {st['n']}")
                    finite_frame_ok[policy] = finite_frame_ok[policy] and bool(st["finite"])
                if policy == core.FP32_FAST:
                    for key in sorted(set(ref_caps) | set(caps)):
                        a = ref_caps.get(key)
                        b = caps.get(key)
                        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
                            aa = V.stack_capture_list(a) if isinstance(a, (list, tuple)) else a
                            bb = V.stack_capture_list(b) if isinstance(b, (list, tuple)) else b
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
                            fp32fast_mismatches.append(dict(frame=info["name"], key=key, max_abs_diff=md))
                    for k in ACTIVE_KEYS:
                        if k in active_diffs:
                            fp32fast_keys_checked.add("active_" + k)
                            if not active_diffs[k]["equal"]:
                                fp32fast_exact = False
                                fp32fast_mismatches.append(dict(frame=info["name"], key="active_" + k,
                                                                max_abs_diff=active_diffs[k]["max_abs_diff"]))
                if policy in mixed_diff_hist:
                    y_diff = np.abs(info["arr"].astype(np.float64) - ref_info["arr"].astype(np.float64))
                    h = mixed_diff_hist[policy]
                    h["total"] += int(y_diff.size)
                    h["sum_abs"] += float(y_diff.sum())
                    h["sum_sq"] += float(np.square(y_diff).sum())
                    h["max_abs"] = max(h["max_abs"], float(y_diff.max()))
                    for bi in range(len(OUT_DIFF_BINS) - 1):
                        lo, hi = OUT_DIFF_BINS[bi], OUT_DIFF_BINS[bi + 1]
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
            for row_out in out_rows:
                writer.writerow(row_out)
                new_rows.append(row_out)
            fcsv.flush()
            done = fi + 1
            if (done - start) % 5 == 0 or done == len(rows_all):
                print(f"[RESUME] frame {done}/{len(rows_all)} elapsed {time.time()-t_proc_start:.1f}s", flush=True)
    finally:
        fcsv.close()
        cap.__exit__(None, None, None)
    # Combine partial replay into diff_acc.
    for policy in core.MIXED_POLICIES + (core.FP32_FAST,):
        for fi in range(start):
            r = by_frame[fi][policy]
            for key, (cmax, cmean, crms, crel) in FULL_DIFF_MAP.items():
                if policy not in key_n or key not in key_n[policy]:
                    continue
                mx = float(r[cmax] or 0.0)
                st = dict(equal=(mx == 0.0), finite=True, max_abs_diff=mx,
                          mean_abs_diff=float(r[cmean] or 0.0), rms_diff=float(r[crms] or 0.0),
                          rel_l2=(float(r[crel]) if crel and r[crel] not in (None, "") else None),
                          n=key_n[policy][key], ref_dtype="torch.float32", cur_dtype="torch.float32")
                V.add_diff_stats(diff_acc[policy], key, st)
            for key, col in MAX_DIFF_MAP.items():
                # already accumulated in partial_max_extra for all non-original; for FP32_FAST too
                pass
            if policy in core.MIXED_POLICIES or policy == core.FP32_FAST:
                # masks combined via synthetic diff stats
                for key, col in (("out_B_pred", "bpred_changed_pixels"), ("out_M_b", "mb_changed_pixels")):
                    if policy not in key_n or key not in key_n[policy]:
                        continue
                    ch = int(float(r[col] or 0))
                    n = key_n[policy][key]
                    st = dict(equal=(ch == 0), finite=True,
                              max_abs_diff=(1.0 if ch > 0 else 0.0),
                              mean_abs_diff=ch / n if n else 0.0,
                              rms_diff=math.sqrt(ch / n) if n else 0.0,
                              rel_l2=None, n=n, ref_dtype="torch.bool", cur_dtype="torch.bool")
                    V.add_diff_stats(diff_acc[policy], key, st)
    # Finalize diff summary and merge max-only partial stats.
    diff_summary = {p: {} for p in core.ALL_POLICIES}
    for p in core.ALL_POLICIES:
        ds = V.finalize_diff_stats(diff_acc[p])
        if p in partial_max_extra:
            for key, e in partial_max_extra[p].items():
                if key in ds:
                    d = ds[key]
                    d["max_abs_diff"] = max(d["max_abs_diff"], e["max_abs_diff"])
                    d["frames"] += e["frames"]
                    d["frames_nonzero"] += e["frames_nonzero"]
                    d["equal_all"] = d["equal_all"] and e["equal_all"]
                    d["partial_max_only_merged"] = True
                    d["mean_rms_scope"] = "resumed_frames_only"
                else:
                    ds[key] = dict(frames=e["frames"], frames_nonzero=e["frames_nonzero"],
                                   equal_all=e["equal_all"], finite_all=True,
                                   cur_dtypes=[], ref_dtypes=[],
                                   max_abs_diff=e["max_abs_diff"], mean_abs_diff=None,
                                   rms_diff=None, rel_l2_max=None, n=None,
                                   partial_max_only_merged=True,
                                   mean_rms_scope="unavailable_partial_and_absent_resumed")
            for key in ("out_blind_detect", "out_res"):
                if key in ds:
                    ds[key]["partial_frames_missing"] = start
        diff_summary[p] = ds
    # Worst frames/regions from combined per-frame rows (all 316).
    combined_rows = partial_rows + new_rows
    require(len(combined_rows) == len(rows_all) * len(core.ALL_POLICIES), "Combined per-frame row count mismatch")
    row_map = {}
    for r in combined_rows:
        fi = int(r["frame_index"])
        row_map.setdefault(fi, {})[r["policy"]] = r
    worst = {}
    for p in core.MIXED_POLICIES:
        w = dict(full_drop=dict(drop_db=-1e9, frame=None, ref_psnr=None, cand_psnr=None),
                 region_drop={r: dict(drop_db=-1e9, frame=None, ref_psnr=None, cand_psnr=None) for r in REGIONS},
                 max_output_diff=dict(max_abs_diff=0.0, frame=None),
                 max_d_v_q_diff=dict(max_abs_diff=0.0, frame=None, key=None))
        for fi in range(len(rows_all)):
            ref = row_map[fi][core.ORIGINAL]
            cand = row_map[fi][p]
            name = ref["image"]
            rf = fnum(ref["full_psnr"]); cf = fnum(cand["full_psnr"])
            if rf is not None and cf is not None:
                drop = rf - cf
                if drop > w["full_drop"]["drop_db"]:
                    w["full_drop"] = dict(drop_db=drop, frame=name, ref_psnr=rf, cand_psnr=cf)
            for reg in REGIONS:
                a = fnum(ref[PSNR_COL[reg]]); b = fnum(cand[PSNR_COL[reg]])
                if a is None or b is None:
                    continue
                dr = a - b
                if dr > w["region_drop"][reg]["drop_db"]:
                    w["region_drop"][reg] = dict(drop_db=dr, frame=name, ref_psnr=a, cand_psnr=b)
            od = fnum(cand.get("output_max_abs_diff"))
            if od is not None and od > w["max_output_diff"]["max_abs_diff"]:
                w["max_output_diff"] = dict(max_abs_diff=od, frame=name)
            for k in ("D", "V", "Q"):
                v = fnum(cand.get(f"{k}_max_abs_diff"))
                if v is not None and v > w["max_d_v_q_diff"]["max_abs_diff"]:
                    w["max_d_v_q_diff"] = dict(max_abs_diff=v, frame=name, key=k)
        worst[p] = w
    # Final state checks.
    weights_after = sha256(core.FINAL_CKPT)
    state_after = core.state_tensor_hashes(model)
    pstate_after = core.precision_state()
    checks_state = dict(
        checkpoint_sha_before=weights_before, checkpoint_sha_after=weights_after,
        checkpoint_unchanged=(weights_before == weights_after == core.FINAL_SHA),
        model_state_unchanged=(state_before == state_after),
        precision_state_before=pstate, precision_state_after=pstate_after,
        precision_state_unchanged=(pstate == pstate_after),
        code_hashes=V.sha_all_tree(), code_hashes_match_start=(V.sha_all_tree() == code_hashes_start))
    pooled_out = {}
    for p in core.ALL_POLICIES:
        pooled_out[p] = {}
        for r in REGIONS:
            n, sse = pooled[p][r]
            pooled_out[p][r] = dict(pixels=n, sse=sse, psnr=_psnr_from_sse(sse, n) if n else None)
        pooled_out[p]["ssim_mean"] = ssim_sum[p] / len(rows_all)
    ref_pooled = pooled_out[core.ORIGINAL]
    feature_summary = {p: V.finalize_feature_stats(feature_stats[p]) for p in core.ALL_POLICIES}
    mixed_gates = {}
    for p in core.MIXED_POLICIES:
        full_drop = ref_pooled["full"]["psnr"] - pooled_out[p]["full"]["psnr"]
        region_drops = {r: ref_pooled[r]["psnr"] - pooled_out[p][r]["psnr"] for r in REGIONS}
        other_region_drops = {r: region_drops[r] for r in REGIONS if r != "full"}
        ssim_drop = ref_pooled["ssim_mean"] - pooled_out[p]["ssim_mean"]
        worst_frame_drop = worst[p]["full_drop"]["drop_db"]
        finite_ok = finite_frame_ok[p] and all(v["finite_all"] for v in feature_summary[p].values())
        dtype_ok = all(dtype_sets[p].get(k) == {"torch.float32"} for k in PROTECTED_DTYPE_KEYS if k in dtype_sets[p])
        dtype_obs = {k: sorted(dtype_sets[p].get(k, set())) for k in PROTECTED_DTYPE_KEYS}
        gates = dict(
            all_finite=bool(finite_ok), y_res_bitwise_equal=bool(yres_exact_all[p]),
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
            deterministic_smoke_max_diff=float(smoke["policy_summary"][p]["determinism_max_diff"]),
            deterministic_smoke_ok=bool(smoke["policy_summary"][p]["determinism_max_diff"] <= GATE["det_smoke_max_diff"]),
            protected_dtypes_float32=bool(dtype_ok and all(len(dtype_obs[k]) > 0 for k in PROTECTED_DTYPE_KEYS)),
            protected_dtypes_observed=dtype_obs,
            protected_dtypes_scope="resumed_frames_245_315_only",
            max_abs_output_change=float(worst[p]["max_output_diff"]["max_abs_diff"]),
            max_abs_output_change_warning_gt_0p10=bool(worst[p]["max_output_diff"]["max_abs_diff"] > 0.10),
            weights_and_identity_unchanged=bool(checks_state["checkpoint_unchanged"] and checks_state["model_state_unchanged"] and checks_state["precision_state_unchanged"]),
        )
        gates["passed"] = bool(all([
            gates["all_finite"], gates["y_res_bitwise_equal"], gates["b_pred_m_b_zero_change"],
            gates["full_psnr_drop_le_0p01"], gates["other_region_psnr_drop_le_0p05"],
            gates["ssim_drop_le_0p0001"], gates["worst_frame_drop_le_0p05"],
            gates["deterministic_smoke_ok"], gates["protected_dtypes_float32"],
            gates["weights_and_identity_unchanged"]]))
        mixed_gates[p] = gates
    fp32fast_gate = dict(
        all_finite=bool(finite_frame_ok[core.FP32_FAST]),
        exact_all_active_and_captured=bool(fp32fast_exact),
        active_yres_equal=bool(yres_exact_all[core.FP32_FAST]),
        active_bpred_changed_pixels=int(bpred_changed_total[core.FP32_FAST]),
        active_mb_changed_pixels=int(mb_changed_total[core.FP32_FAST]),
        keys_checked=sorted(fp32fast_keys_checked),
        mismatches=fp32fast_mismatches[:20], mismatch_count=len(fp32fast_mismatches),
        weights_and_identity_unchanged=bool(checks_state["checkpoint_unchanged"] and checks_state["model_state_unchanged"] and checks_state["precision_state_unchanged"]),
        partial_csv_columns_verified=FP32FAST_CSV_ZERO_COLS,
        partial_frames_verified=start, resumed_frames_verified=len(rows_all) - start,
        note="Resumed frames checked with torch.equal on every active output and captured key; preserved frames 0..244 verified bitwise zero across all stored CSV diffs (Y_final, Y_Res, delta_T, B_pred/M_b changed pixels, D,V,Q, neighbor/center probs, fx, delta_scale, warped_X, trc_candidate, head_out, aux_input).",
    )
    fp32fast_gate["passed"] = bool(fp32fast_gate["all_finite"] and fp32fast_gate["exact_all_active_and_captured"]
                                    and fp32fast_gate["weights_and_identity_unchanged"])
    efficiency = {}
    for p in core.ALL_POLICIES:
        efficiency[p] = dict(
            e2e_times=V.summarize_times(times[p]),
            peak_allocated_mib=dict(max=float(max(peak_alloc[p])), mean=float(np.mean(peak_alloc[p])), min=float(min(peak_alloc[p]))),
            peak_reserved_mib=dict(max=float(max(peak_res[p])), mean=float(np.mean(peak_res[p])), min=float(min(peak_res[p]))))
        require(len(times[p]) == len(rows_all), f"Timing count mismatch for {p}")
    passing_mixed = [p for p in core.MIXED_POLICIES if mixed_gates[p]["passed"]]
    selection = {}
    if passing_mixed:
        means = {p: efficiency[p]["e2e_times"]["mean_ms"] for p in passing_mixed}
        min_mean = min(means.values())
        tied = [p for p in passing_mixed if means[p] == min_mean]
        if len(tied) > 1:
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
                         validation_mean_ms=dict(FP32_FAST=efficiency[core.FP32_FAST]["e2e_times"]["mean_ms"],
                                                 original_fp32=efficiency[core.ORIGINAL]["e2e_times"]["mean_ms"]))
    mixed_gate_out = jsonable(mixed_gates)
    def hist_out(h):
        return dict(bin_edges=OUT_DIFF_BINS, counts=h["counts"], total=h["total"],
                    fractions=[c / h["total"] if h["total"] else None for c in h["counts"]],
                    mean_abs=h["sum_abs"] / h["total"] if h["total"] else 0.0,
                    rms=math.sqrt(h["sum_sq"] / h["total"]) if h["total"] else 0.0,
                    max_abs=h["max_abs"])
    # Per-frame output diff distribution over all 316 from CSV/new rows.
    per_frame_dist = {}
    for p in core.MIXED_POLICIES:
        means = [fnum(row_map[fi][p]["output_mean_abs_diff"]) for fi in range(len(rows_all))]
        rms = [fnum(row_map[fi][p]["output_rms_diff"]) for fi in range(len(rows_all))]
        mx = [fnum(row_map[fi][p]["output_max_abs_diff"]) for fi in range(len(rows_all))]
        means = [x for x in means if x is not None]; rms = [x for x in rms if x is not None]; mx = [x for x in mx if x is not None]
        def qs(arr):
            a = np.asarray(arr, dtype=np.float64)
            return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))
        per_frame_dist[p] = dict(frames=len(rows_all), frame_mean_abs_diff=qs(means),
                                 frame_rms_diff=qs(rms), frame_max_abs_diff=qs(mx))
    crash_resume = dict(
        incident="Windows host BSOD 0x50 suspected nvlddmkm.sys terminated WSL at 2026-12-27 19:00:41 CST (11:00:41 UTC)",
        partial_partial_dir=str(partial_dir), partial_csv_sha256=partial_complete_sha,
        partial_log_sha256=log_sha,
        preserved_complete_frames=start, resumed_frames=len(rows_all) - start,
        resumed_frame_range=[start, len(rows_all) - 1],
        seam_check_ok=seam_ok, seam_max_abs_diff=max_seam_diff,
        partial_reconstruction=dict(
            pooled_sse="Reconstructed from preserved per-frame PSNR and CPU region pixel counts: sse=n*255^2*10^(-psnr/10); max roundtrip PSNR error %.3e dB" % partial_roundtrip_err,
            per_frame_rows="Preserved exact rows reused verbatim for frames 0..%d" % (start - 1),
            diff_stats="D,V,Q,neighbor_probs,out_Y_final full stats replayed for all 316; max-only keys replayed for max/frames/equal over all 316, mean/rms continuation-only; out_blind_detect/out_res continuation-only",
            feature_stats_scope=dict(resumed_frames=len(rows_all) - start, unavailable_partial_frames=start,
                                     note="raw feature dynamic-range samples for frames 0..%d were in-memory only and lost in host BSOD; per-frame diff stats cover all 316" % (start - 1)),
            histogram_scope=dict(resumed_frames=len(rows_all) - start, unavailable_partial_frames=start,
                                 note="exact output/delta_T diff histograms computed on resumed frames 245..315; per-frame output-diff distribution covers all 316 frames"),
            protected_dtypes_scope="resumed_frames_245_315_only",
            fp32fast_equivalence="Resumed frames full torch.equal; preserved frames verified zero across all stored per-frame CSV diff columns (required outputs and key candidate representations)"))
    summary = dict(
        stage="full_validation_316_resumed_after_wsl_host_bsod",
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        validation_manifest=str(core.VAL_MANIFEST), validation_manifest_sha256=core.VAL_MANIFEST_SHA,
        frames=len(rows_all), policies=list(core.ALL_POLICIES),
        policy_descriptions=core.POLICY_DESCRIPTIONS,
        gate_thresholds=GATE, checks_state=checks_state,
        fp32_fast_equivalence=fp32fast_gate,
        mixed_gates=mixed_gate_out,
        selection=selection, efficiency=efficiency, pooled_metrics=pooled_out,
        feature_stats=feature_summary, feature_stats_scope=crash_resume["partial_reconstruction"]["feature_stats_scope"],
        diff_stats=diff_summary,
        output_diff_histogram={p: hist_out(mixed_diff_hist[p]) for p in core.MIXED_POLICIES},
        delta_T_diff_histogram={p: hist_out(deltaT_diff_hist[p]) for p in core.MIXED_POLICIES},
        histogram_scope=crash_resume["partial_reconstruction"]["histogram_scope"],
        output_diff_per_frame_distribution=per_frame_dist,
        worst_frames={p: jsonable(worst[p]) for p in core.MIXED_POLICIES},
        call_counts=dict(
            warmup_window_forwards=warmup_calls, seam_check_window_forwards=len(core.ALL_POLICIES),
            resumed_validation_window_forwards=val_calls,
            preserved_validation_window_forwards=start * len(core.ALL_POLICIES),
            validation_window_forwards_total=len(rows_all) * len(core.ALL_POLICIES),
            validation_frames=len(rows_all), validation_policies=len(core.ALL_POLICIES),
            head_calls=warmup_calls + len(core.ALL_POLICIES) + val_calls + start * len(core.ALL_POLICIES),
            neighbor_probability_calls=4 * (warmup_calls + len(core.ALL_POLICIES) + val_calls + start * len(core.ALL_POLICIES)),
            center_detect_calls=warmup_calls + len(core.ALL_POLICIES) + val_calls + start * len(core.ALL_POLICIES),
            note="Original partial run performed 1229 window forwards (245 complete frames + 4 policies of frame 245) before host BSOD; preserved site; resume re-ran frame 244 seam + frames 245..315 (71 frames x 5 policies=355) plus warmup 10."),
        gpu_seconds_this_resume_process=time.time() - t_proc_start,
        preserved_partial_gpu_seconds_estimate=4062.0,
        crash_resume=crash_resume,
        smoke_summary_path=str(smoke_path), audit_path=str(audit_path),
        code_hashes=code_hashes_start, selected_policy=selected)
    _atomic_json(out_dir / "validation_summary.json", summary)
    with open(out_dir / "validation_pooled_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "region", "pixels", "sse", "psnr", "ssim_mean"])
        w.writeheader()
        for p in core.ALL_POLICIES:
            for r in REGIONS:
                w.writerow(dict(policy=p, region=r, **pooled_out[p][r], ssim_mean=pooled_out[p]["ssim_mean"]))
    _atomic_json(out_dir / "FP32_FAST_EQUIVALENCE.json", dict(
        passed=fp32fast_gate["passed"], exact_all_active_and_captured=fp32fast_exact,
        frames=len(rows_all), checks=fp32fast_gate, state_checks=checks_state,
        crash_resume=crash_resume["partial_reconstruction"],
        note="Resumed frames bitwise torch.equal/np.array_equal; preserved frames verified zero across all stored per-frame CSV diff columns."))
    # Sanity: combined CSV row count and fields.
    require(len(new_rows) == (len(rows_all) - start) * len(core.ALL_POLICIES), "New rows incomplete")
    lock = dict(
        locked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        selected_policy=selected, selection=selection, policy_descriptions=core.POLICY_DESCRIPTIONS,
        checkpoint_sha256=core.FINAL_SHA, checkpoint_path=str(core.FINAL_CKPT),
        inference_cfg_path=str(core.FINAL_CFG), inference_cfg_sha256=core.sha256_file(core.FINAL_CFG),
        validation_manifest=str(core.VAL_MANIFEST), validation_manifest_sha256=core.VAL_MANIFEST_SHA,
        implementation_files_sha256=code_hashes_start,
        validation_summary_path=str(out_dir / "validation_summary.json"),
        validation_summary_sha256=sha256(out_dir / "validation_summary.json"),
        validation_per_frame_sha256=sha256(out_dir / "validation_per_frame.csv"),
        validation_pooled_sha256=sha256(out_dir / "validation_pooled_metrics.csv"),
        smoke_summary_sha256=sha256(smoke_path), audit_sha256=sha256(audit_path),
        precision_state=pstate, gate_thresholds=GATE, passing_mixed=passing_mixed,
        fp32fast_passed=fp32fast_gate["passed"],
        crash_resume=dict(reason=crash_resume["incident"], partial_csv_sha256=partial_complete_sha,
                          partial_log_sha256=log_sha, preserved_frames=start,
                          resumed_frames=len(rows_all) - start, seam_check_ok=seam_ok,
                          seam_max_abs_diff=max_seam_diff,
                          feature_stats_scope="resumed_frames_only",
                          histogram_scope="resumed_frames_only",
                          protected_dtypes_scope="resumed_frames_only"))
    _atomic_json(ROOT / "POLICY_LOCK.json", lock)
    _atomic_json(incident_dir / "VALIDATION_RESUME.json", dict(
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        selected=selected, passing_mixed=passing_mixed, fp32fast_passed=fp32fast_gate["passed"],
        resume_gpu_seconds=summary["gpu_seconds_this_resume_process"],
        partial_csv_sha256=partial_complete_sha, partial_log_sha256=log_sha,
        seam_check_ok=seam_ok, seam_max_abs_diff=max_seam_diff,
        summary=summary))
    print("RESUME_VALIDATION_OK", "selected", selected, "fp32fast", fp32fast_gate["passed"],
          "mixed", {p: mixed_gates[p]["passed"] for p in core.MIXED_POLICIES},
          "gpu_seconds", round(summary["gpu_seconds_this_resume_process"], 1), flush=True)
    for p in core.MIXED_POLICIES:
        g = mixed_gates[p]
        print(p, "passed", g["passed"], "full_drop", g["full_psnr_drop_db"],
              "worst_frame", g["worst_frame_full_psnr_drop_db"], "ssim_drop", g["ssim_mean_drop"],
              "masks", g["b_pred_changed_pixels"], g["m_b_changed_pixels"],
              "mean_ms", efficiency[p]["e2e_times"]["mean_ms"], flush=True)


if __name__ == "__main__":
    main()
