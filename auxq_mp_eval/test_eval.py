#!/usr/bin/env python3
"""Single Q30 461-center formal Test of the locked AUX-Q inference policy.

Reuses sealed FP32 Q30 predictions as accuracy reference (plus archived
Spatial Res floats for Y_Res and IBPD masks for B_pred/M_b); never modifies
sealed results or weights.  Runs only once after POLICY_LOCK.json exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from auxq_mixed_precision import core
from evaluation import evaluate as formal_metrics
from ipt_experiments import manifest as imanifest
from ipt_experiments.evaluation import _ground_truth_blind_mask, _psnr_from_sse, _read_gray
from ipt_experiments.paired_outputs import masks_for
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
SEALED = Path("/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64")
SEALED_Q30_FLOAT = SEALED / "evaluation/predictions/exp16_aux_q/Q30/float"
ARCH_SPATIAL = Path(
    "/root/Qtt/MTRC-IPT-Results/evaluation/exp07_trcm_full/trcm/block_v1/full/"
    "ipt-phase2-20261222T041033Z-6cf760e/block_v1/Q30/best-be021b9617cf0641/test/40a0e60d6c750574/spatial_res/float")
IBPD_MASKS_Q30 = PF / "ibpd/masks/q30"
SEALED_SUMMARY = SEALED / "evaluation/evaluation_summary.json"
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
GATE = dict(full_drop_max_db=0.01, region_drop_max_db=0.05, ssim_drop_max=1e-4,
            worst_frame_drop_max_db=0.05, mask_changed_pixels_max=0)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_lock(root: Path):
    lp = root / "POLICY_LOCK.json"
    require(lp.is_file(), "POLICY_LOCK.json missing; validation/lock required before Test")
    lock = json.loads(lp.read_text())
    require(lock.get("selected_policy") in core.ALL_POLICIES, "Invalid locked policy")
    require(lock["checkpoint_sha256"] == core.FINAL_SHA, "Locked checkpoint SHA mismatch")
    require(sha256(root / "validation/validation_summary.json") == lock["validation_summary_sha256"],
            "Validation summary changed after lock")
    require(sha256(root / "validation/validation_per_frame.csv") == lock["validation_per_frame_sha256"],
            "Validation per-frame changed after lock")
    require(sha256(root / "validation/validation_pooled_metrics.csv") == lock["validation_pooled_sha256"],
            "Validation pooled changed after lock")
    require(sha256(root / "smoke/smoke_summary.json") == lock["smoke_summary_sha256"], "Smoke changed after lock")
    require(sha256(root / "fp32_fast_audit/dependency_audit.json") == lock["audit_sha256"],
            "CPU audit changed after lock")
    for rel, h in lock["implementation_files_sha256"].items():
        p = core.WS / "auxq_mixed_precision" / rel
        require(p.is_file() and sha256(p) == h, f"Implementation file changed after lock: {rel}")
    return lock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    root = args.root
    lock = verify_lock(root)
    policy = lock["selected_policy"]
    out_root = args.out or (root / "test_q30" / policy)
    out_root.mkdir(parents=True, exist_ok=True)
    float_root = out_root / "float"
    pred_root = out_root / "predictions"
    float_root.mkdir(parents=True, exist_ok=True)
    pred_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    require(sha256(core.Q30_MANIFEST) == core.Q30_MANIFEST_SHA, "Q30 canonical manifest SHA changed")
    rows = list(csv.DictReader(open(core.Q30_MANIFEST, encoding="utf-8")))
    require(len(rows) == 461 and len({r["sequence"] for r in rows}) == 6, "Q30 manifest count/sequences")
    require(imanifest.digest(rows) == core.Q30_MANIFEST_DIGEST, "Q30 manifest digest mismatch")
    require(imanifest.digest(imanifest.ids(rows)) == "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e",
            "Q30 IDs digest mismatch")
    # Sealed FP32 reference verification
    src = json.loads((SEALED / "evaluation/predictions/exp16_aux_q/Q30/source.json").read_text())
    require(src["checkpoint_sha256"] == core.FINAL_SHA, "Sealed source checkpoint mismatch")
    require(src["frames"] == 461 and src["manifest_digest"] == core.Q30_MANIFEST_DIGEST
            and src["manifest_sha256"] == core.Q30_MANIFEST_SHA, "Sealed source manifest mismatch")
    pred_hash_file = SEALED / "evaluation/predictions/exp16_aux_q/Q30/prediction_hashes.json"
    require(sha256(pred_hash_file) == src["prediction_hashes_sha256"], "Sealed prediction hash manifest changed")
    ref_hashes = json.loads(pred_hash_file.read_text())
    require(set(ref_hashes) == {r["image"] for r in rows}, "Sealed prediction hash keys mismatch")
    require(sum(1 for p in SEALED_Q30_FLOAT.glob("**/*.npy")) == 461, "Sealed float count mismatch")
    require(sum(1 for p in ARCH_SPATIAL.glob("**/*.npy")) == 461, "Archived spatial res float count mismatch")
    require(sum(1 for p in IBPD_MASKS_Q30.glob("**/*.npz")) == 461, "IBPD Q30 masks count mismatch")
    sealed_summary = json.loads(SEALED_SUMMARY.read_text())
    sealed_ref = sealed_summary["pooled"]["Q30"]["exp16_aux_q"]
    sealed_ref_labels = sealed_summary["labels"]
    require(sealed_ref_labels.get("exp16_aux_q") == "Exp16-AUX-Q", "Sealed label mismatch")
    # Model load and identity
    cfg, model, st, ident = core.load_final_model(device)
    weights_before = sha256(core.FINAL_CKPT)
    state_before = core.state_tensor_hashes(model)
    pstate = core.precision_state()
    require(pstate["deterministic_algorithms"] and not pstate["cudnn_allow_tf32"]
            and not pstate["cuda_matmul_allow_tf32"], "Precision state not FP32/TF32-off/deterministic")
    frames = Frames(rows)
    cache = {}
    pooled = {p: {r: [0, 0.0] for r in REGIONS} for p in ("reference_fp32", "test")}
    ssim_sum = {"reference_fp32": 0.0, "test": 0.0}
    per_image_long = []
    per_image_summary = []
    per_seq = {p: {} for p in ("reference_fp32", "test")}
    pred_hashes = []
    times = []
    peak_allocs = []
    peak_res = []
    finite_ok = True
    yres_exact_all = True
    yres_mismatch = 0
    bpred_changed_total = 0
    mb_changed_total = 0
    yfinal_exact_all = True
    yfinal_mismatch_frames = 0
    max_output_diff = 0.0
    mean_output_diff_sum = 0.0
    rms_output_diff_sq = 0.0
    total_pixels = 0
    worst = dict(full_drop=dict(drop_db=-1e9, frame=None, ref_psnr=None, test_psnr=None),
                 region_drop={r: dict(drop_db=-1e9, frame=None, ref_psnr=None, test_psnr=None) for r in REGIONS},
                 max_output_diff=dict(max_abs_diff=0.0, frame=None))
    ref_pooled_check = []
    t_start = time.time()
    n_calls = dict(window_forwards=0, head_calls=0, neighbor_probability_calls=0, center_detect_calls=0)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            name, seq = row["image"], row["sequence"]
            x, y, mask, got = frames[i]
            require(got == name and tuple(x.shape) == (1, 5, 512, 640), "Frame order/shape mismatch")
            gt_u8 = _read_gray(Path(row["gt_path"]))
            gt_f64 = gt_u8.astype(np.float64)
            blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(name),
                                              row["center_frame"], *gt_u8.shape, cache)
            masks, _ = masks_for(blind)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            xg = x.unsqueeze(0).to(device)
            out = core.infer_policy(model, xg, cfg, policy)
            yv = out["Y_final"].float().clamp(0.0, 1.0)
            arr = yv[0, 0].detach().cpu().numpy().astype(np.float32)
            u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0
            pa = torch.cuda.max_memory_allocated(device) / 2**20
            pr = torch.cuda.max_memory_reserved(device) / 2**20
            n_calls["window_forwards"] += 1
            n_calls["head_calls"] += 1
            n_calls["neighbor_probability_calls"] += 4
            n_calls["center_detect_calls"] += 1
            times.append(ms)
            peak_allocs.append(pa)
            peak_res.append(pr)
            # save prediction float/PNG
            fp = float_root / (name + ".npy")
            fp.parent.mkdir(parents=True, exist_ok=True)
            with fp.open("xb") as stream:
                np.save(stream, np.ascontiguousarray(arr), allow_pickle=False)
            png = pred_root / name
            png.parent.mkdir(parents=True, exist_ok=True)
            require(cv2.imwrite(str(png), u8), f"PNG write failed {name}")
            pred_hashes.append(dict(image=name, float_sha256=sha256(fp), png_sha256=sha256(png)))
            # reference floats
            ref_path = SEALED_Q30_FLOAT / (name + ".npy")
            require(sha256(ref_path) == ref_hashes[name], f"Sealed reference float hash mismatch {name}")
            ref = np.load(ref_path, allow_pickle=False)
            require(ref.shape == gt_u8.shape and ref.dtype == np.float32 and np.isfinite(ref).all(),
                    f"Bad reference float {name}")
            # Y_Res vs archived spatial res
            sp = np.load(ARCH_SPATIAL / (name + ".npy"), allow_pickle=False)
            yres = out["Y_Res"][0, 0].detach().float().cpu().numpy().astype(np.float32)
            if yres.shape != sp.shape or not np.array_equal(yres, sp):
                yres_exact_all = False
                yres_mismatch += 1
            # masks vs IBPD Q30 mask reference (same final FP32 model center path)
            mz = np.load(IBPD_MASKS_Q30 / (name + ".npz"), allow_pickle=False)
            b_ref = mz["B_pred"].astype(np.uint8)
            m_ref = mz["M_b"].astype(np.uint8)
            b_cur = (out["B_pred"][0, 0].detach().float().cpu().numpy() >= 0.5).astype(np.uint8)
            m_cur = (out["M_b"][0, 0].detach().float().cpu().numpy() >= 0.5).astype(np.uint8)
            bpred_changed_total += int((b_cur != b_ref).sum())
            mb_changed_total += int((m_cur != m_ref).sum())
            # GT mask reference check
            if "gt" in mz:
                gt_mask_ref = mz["gt"].astype(np.uint8)
                if not np.array_equal(gt_mask_ref, blind.astype(np.uint8)):
                    raise ValueError(f"IBPD GT blind mask mismatch vs canonical evaluation mask: {name}")
            # metrics test and reference
            preds = dict(reference_fp32=ref, test=arr)
            per_frame_psnr = {}
            per_frame_ssim = {}
            for key, pred in preds.items():
                err = pred.astype(np.float64) * 255.0 - gt_f64
                err2 = np.square(err, dtype=np.float64)
                row_psnr = {}
                for reg in REGIONS:
                    mk = masks[reg]
                    n = int(mk.sum())
                    sse = float(err2[mk].sum(dtype=np.float64)) if n else 0.0
                    ps = _psnr_from_sse(sse, n) if n else None
                    pooled[key][reg][0] += n
                    pooled[key][reg][1] += sse
                    if key == "test":
                        per_image_long.append(dict(arm=policy, image=name, sequence=seq, region=reg,
                                                   pixels=n, sse=sse, psnr=ps))
                        per_seq[key].setdefault(seq, {r: [0, 0.0] for r in REGIONS})
                        per_seq[key][seq][reg][0] += n
                        per_seq[key][seq][reg][1] += sse
                    row_psnr[reg] = ps
                pred8 = np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)
                ssim = float(formal_metrics.calculate_ssim(gt_u8, pred8))
                ssim_sum[key] += ssim
                per_frame_psnr[key] = row_psnr
                per_frame_ssim[key] = ssim
            per_image_summary.append(dict(
                arm=policy, image=name, sequence=seq,
                full_psnr=per_frame_psnr["test"]["full"], blind_psnr=per_frame_psnr["test"]["blind"],
                interior_psnr=per_frame_psnr["test"]["interior"],
                depth_2_4_psnr=per_frame_psnr["test"]["depth_2_4"],
                depth_4_6_psnr=per_frame_psnr["test"]["depth_4_6"],
                depth_ge6_psnr=per_frame_psnr["test"]["depth_ge6"],
                boundary_psnr=per_frame_psnr["test"]["boundary"],
                non_blind_psnr=per_frame_psnr["test"]["non_blind"],
                ssim=per_frame_ssim["test"],
                ref_full_psnr=per_frame_psnr["reference_fp32"]["full"],
                ref_ssim=per_frame_ssim["reference_fp32"],
                full_psnr_drop=per_frame_psnr["reference_fp32"]["full"] - per_frame_psnr["test"]["full"],
            ))
            # Y_final diff / distribution
            finite_ok = finite_ok and bool(np.isfinite(arr).all() and float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0)
            if not np.array_equal(arr, ref):
                yfinal_exact_all = False
                yfinal_mismatch_frames += 1
            d = np.abs(arr.astype(np.float64) - ref.astype(np.float64))
            if not np.isfinite(d).all():
                finite_ok = False
            md = float(d.max()) if d.size else 0.0
            max_output_diff = max(max_output_diff, md)
            mean_output_diff_sum += float(d.sum())
            rms_output_diff_sq += float(np.square(d).sum())
            total_pixels += int(d.size)
            # worst frame/region
            drop_full = per_frame_psnr["reference_fp32"]["full"] - per_frame_psnr["test"]["full"]
            if drop_full > worst["full_drop"]["drop_db"]:
                worst["full_drop"] = dict(drop_db=drop_full, frame=name,
                                          ref_psnr=per_frame_psnr["reference_fp32"]["full"],
                                          test_psnr=per_frame_psnr["test"]["full"])
            for r in REGIONS:
                dr = per_frame_psnr["reference_fp32"][r] - per_frame_psnr["test"][r]
                if dr > worst["region_drop"][r]["drop_db"]:
                    worst["region_drop"][r] = dict(drop_db=dr, frame=name,
                                                   ref_psnr=per_frame_psnr["reference_fp32"][r],
                                                   test_psnr=per_frame_psnr["test"][r])
            if md > worst["max_output_diff"]["max_abs_diff"]:
                worst["max_output_diff"] = dict(max_abs_diff=md, frame=name)
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                print(f"TEST {policy} {i+1}/{len(rows)} ms={ms:.1f}", flush=True)
    weights_after = sha256(core.FINAL_CKPT)
    state_after = core.state_tensor_hashes(model)
    pstate_after = core.precision_state()
    # pool metrics
    pooled_out = {}
    for key in ("reference_fp32", "test"):
        pooled_out[key] = {}
        for r in REGIONS:
            n, sse = pooled[key][r]
            pooled_out[key][r] = dict(pixels=n, sse=sse, psnr=_psnr_from_sse(sse, n) if n else None)
        pooled_out[key]["ssim_mean"] = ssim_sum[key] / len(rows)
    # reference pooled cross-check vs sealed summary
    ref_check = {}
    max_abs_ref_metric_diff = 0.0
    for r in REGIONS:
        exp_v = float(sealed_ref[r]["psnr"])
        got_v = pooled_out["reference_fp32"][r]["psnr"]
        diff = abs(exp_v - got_v)
        max_abs_ref_metric_diff = max(max_abs_ref_metric_diff, diff)
        ref_check[r] = dict(sealed=exp_v, recomputed=got_v, abs_diff=diff)
    # pooled test long / seq
    pooled_rows = []
    for r in REGIONS:
        n, sse = pooled["test"][r]
        pooled_rows.append(dict(arm=policy, region=r, pixels=n, sse=sse,
                                mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
    seq_rows = []
    for seq in sorted(per_seq["test"]):
        for r in REGIONS:
            n, sse = per_seq["test"][seq][r]
            seq_rows.append(dict(arm=policy, sequence=seq, region=r, pixels=n, sse=sse,
                                 mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
    # write CSVs
    def write_csv(path, rows_, fields=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = fields or list(rows_[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows_)
    write_csv(out_root / "per_image_metrics.csv", per_image_long)
    write_csv(out_root / "per_image_summary.csv", per_image_summary)
    write_csv(out_root / "per_sequence_metrics.csv", seq_rows)
    write_csv(out_root / "pooled_metrics.csv", pooled_rows)
    write_csv(out_root / "prediction_hashes.csv", pred_hashes)
    # gates
    full_drop = pooled_out["reference_fp32"]["full"]["psnr"] - pooled_out["test"]["full"]["psnr"]
    region_drops = {r: pooled_out["reference_fp32"][r]["psnr"] - pooled_out["test"][r]["psnr"] for r in REGIONS}
    ssim_drop = pooled_out["reference_fp32"]["ssim_mean"] - pooled_out["test"]["ssim_mean"]
    worst_frame_drop = worst["full_drop"]["drop_db"]
    std_gates = dict(
        all_finite=bool(finite_ok),
        output_range_ok=bool(finite_ok),
        full_psnr_drop_db=float(full_drop),
        full_psnr_drop_le_0p01=bool(full_drop <= GATE["full_drop_max_db"]),
        region_psnr_drops_db={r: float(region_drops[r]) for r in REGIONS},
        other_region_psnr_drop_le_0p05=bool(all(region_drops[r] <= GATE["region_drop_max_db"] for r in REGIONS if r != "full")),
        ssim_mean_drop=float(ssim_drop),
        ssim_drop_le_0p0001=bool(ssim_drop <= GATE["ssim_drop_max"]),
        worst_frame_full_psnr_drop_db=float(worst_frame_drop),
        worst_frame_drop_le_0p05=bool(worst_frame_drop <= GATE["worst_frame_drop_max_db"]),
        y_res_bitwise_equal_archived_spatial_res_all=bool(yres_exact_all),
        y_res_mismatch_frames=int(yres_mismatch),
        b_pred_changed_pixels=int(bpred_changed_total),
        m_b_changed_pixels=int(mb_changed_total),
        b_pred_m_b_zero_change=bool(bpred_changed_total == 0 and mb_changed_total == 0),
        weights_and_identity_unchanged=bool(weights_before == weights_after == core.FINAL_SHA
                                            and state_before == state_after and pstate == pstate_after),
    )
    std_gates["accuracy_gates_passed"] = bool(all([
        std_gates["all_finite"], std_gates["full_psnr_drop_le_0p01"],
        std_gates["other_region_psnr_drop_le_0p05"], std_gates["ssim_drop_le_0p0001"],
        std_gates["worst_frame_drop_le_0p05"], std_gates["y_res_bitwise_equal_archived_spatial_res_all"],
        std_gates["b_pred_m_b_zero_change"], std_gates["weights_and_identity_unchanged"],
    ]))
    exact_required = policy in (core.ORIGINAL, core.FP32_FAST)
    exact_gate = dict(exact_required=exact_required, y_final_exact_all_frames=bool(yfinal_exact_all),
                      y_final_mismatch_frames=int(yfinal_mismatch_frames),
                      max_abs_output_diff=float(max_output_diff),
                      mean_abs_output_diff=mean_output_diff_sum / total_pixels if total_pixels else 0.0,
                      rms_output_diff=math.sqrt(rms_output_diff_sq / total_pixels) if total_pixels else 0.0,
                      passed=(not exact_required) or bool(yfinal_exact_all))
    test_passed = bool(std_gates["accuracy_gates_passed"] and exact_gate["passed"]
                       and max_abs_ref_metric_diff <= 1e-9)
    # official fallback if Test fails
    official = policy
    fallback_reason = None
    if not test_passed:
        lock_val = json.loads((root / "validation/validation_summary.json").read_text())
        eff = lock_val["efficiency"]
        fp32fast_passed = lock.get("fp32fast_passed", False)
        faster = eff[core.FP32_FAST]["e2e_times"]["mean_ms"] < eff[core.ORIGINAL]["e2e_times"]["mean_ms"]
        if policy != core.ORIGINAL:
            if fp32fast_passed and faster:
                official = core.FP32_FAST
                fallback_reason = "Test did not pass pre-registered gates; retain proven-exact faster FP32-FAST for paper"
            else:
                official = core.ORIGINAL
                fallback_reason = "Test did not pass pre-registered gates; retain original FP32 for paper"
        else:
            official = core.ORIGINAL
            fallback_reason = "Original FP32 reproduction Test did not match sealed reference; paper uses sealed FP32 results"
    status = dict(
        locked_policy=policy, test_passed=test_passed, accuracy_gates=std_gates,
        exact_gate=exact_gate, official_paper_policy=official, fallback_reason=fallback_reason,
        reference_pooled_crosscheck=ref_check, reference_pooled_max_abs_diff=max_abs_ref_metric_diff,
        test_pooled_metrics=pooled_out["test"], reference_pooled_metrics=pooled_out["reference_fp32"],
        worst=worst, timings_ms=dict(
            count=len(times), mean=float(np.mean(times)), median=float(np.median(times)),
            p95=float(np.percentile(times, 95)), std=float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
            min=float(np.min(times)), max=float(np.max(times))),
        peak_allocated_mib=dict(max=float(max(peak_allocs)), mean=float(np.mean(peak_allocs))),
        peak_reserved_mib=dict(max=float(max(peak_res)), mean=float(np.mean(peak_res))),
        calls=n_calls, gpu_seconds=time.time() - t_start,
        state=dict(weights_before=weights_before, weights_after=weights_after,
                   state_unchanged=state_before == state_after, precision_state_before=pstate,
                   precision_state_after=pstate_after, identity=ident),
        output_dir=str(out_root), float_dir=str(float_root), predictions_dir=str(pred_root),
        reference_sources=dict(
            sealed_float_dir=str(SEALED_Q30_FLOAT),
            sealed_prediction_hashes_sha256=src["prediction_hashes_sha256"],
            sealed_source_sha256=sha256(SEALED / "evaluation/predictions/exp16_aux_q/Q30/source.json"),
            archived_spatial_res_dir=str(ARCH_SPATIAL),
            ibpd_q30_masks_dir=str(IBPD_MASKS_Q30),
            canonical_q30_manifest=str(core.Q30_MANIFEST),
            canonical_q30_manifest_sha256=core.Q30_MANIFEST_SHA,
            canonical_q30_manifest_digest=core.Q30_MANIFEST_DIGEST,
            sealed_evaluation_summary_sha256=sha256(SEALED_SUMMARY),
        ),
        lock_sha256=sha256(root / "POLICY_LOCK.json"),
        script_path=str(Path(__file__).resolve()),
        script_sha256=sha256(Path(__file__).resolve()),
        implementation_files_sha256=lock["implementation_files_sha256"],
    )
    _atomic_json(out_root / "test_summary.json", status)
    _atomic_json(out_root / "source.json", dict(
        policy=policy, test_passed=test_passed, official_paper_policy=official,
        fallback_reason=fallback_reason, checkpoint_sha256=core.FINAL_SHA,
        config=str(core.FINAL_CFG), config_sha256=sha256(core.FINAL_CFG),
        q30_manifest=str(core.Q30_MANIFEST), q30_manifest_sha256=core.Q30_MANIFEST_SHA,
        q30_manifest_digest=core.Q30_MANIFEST_DIGEST,
        reference=status["reference_sources"],
        lock_sha256=sha256(root / "POLICY_LOCK.json"),
        lock_path=str(root / "POLICY_LOCK.json"),
        script_path=str(Path(__file__).resolve()),
        script_sha256=sha256(Path(__file__).resolve()),
        implementation_files_sha256=lock["implementation_files_sha256"],
        protocol=dict(
            frames=461, input="Q30 canonical manifest 461 centers, 512x640, batch 1, 5-frame window",
            precision="FP32/TF32-off deterministic; locked policy scope per POLICY_LOCK.json",
            timing="synchronized E2E including CPU input H2D + full policy forward + Y_final clamp + CPU + uint8 + CUDA sync; disk/scoring excluded",
            reference="sealed final_test FP32 Q30 float predictions; sealed summary pooled metrics cross-checked",
            masks_reference=str(IBPD_MASKS_Q30), spatial_res_reference=str(ARCH_SPATIAL),
        ),
        outputs=dict(float_dir=str(float_root), predictions_dir=str(pred_root),
                     test_summary=str(out_root / "test_summary.json")),
    ))
    _atomic_json(root / "TEST_STATUS.json", dict(
        locked_policy=policy, test_passed=test_passed, official_paper_policy=official,
        test_summary=str(out_root / "test_summary.json"),
        test_summary_sha256=sha256(out_root / "test_summary.json"),
        test_output_dir=str(out_root), fallback_reason=fallback_reason,
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    ))
    print("TEST_OK", policy, "passed", test_passed, "official", official,
          "full_drop", full_drop, "worst_frame", worst_frame_drop,
          "masks", bpred_changed_total, mb_changed_total, "yres_exact", yres_exact_all,
          "exact", yfinal_exact_all, "max_diff", max_output_diff,
          "ref_check_diff", max_abs_ref_metric_diff, "mean_ms", float(np.mean(times)), flush=True)


if __name__ == "__main__":
    main()
