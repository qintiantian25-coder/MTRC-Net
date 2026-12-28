#!/usr/bin/env python3
"""Fixed 2-center engineering smoke for FP32-FAST and mixed policies C1/C2/C3."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from auxq_mixed_precision import core
from ipt_experiments.phase4_data import Frames
from ipt_experiments.evaluation import _read_gray, _ground_truth_blind_mask, _psnr_from_sse
from evaluation import evaluate as formal_metrics
from ipt_experiments.training import _atomic_json, sha256

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
SMOKE_FRAMES = ("001/3.png", "002/3.png")


def compare_tensors(ref, cur):
    """Return exact equality/max-diff/mean-diff for tensors/arrays."""
    if ref is None or cur is None:
        return dict(equal=ref is None and cur is None, max_abs_diff=None, mean_abs_diff=None,
                    ref_dtype=None if ref is None else str(ref.dtype),
                    cur_dtype=None if cur is None else str(cur.dtype),
                    ref_shape=None if ref is None else list(ref.shape),
                    cur_shape=None if cur is None else list(cur.shape))
    if isinstance(ref, (list, tuple)):
        eq = len(ref) == len(cur) and all(torch.equal(a, b) for a, b in zip(ref, cur))
        md = max([float((a.float() - b.float()).abs().max()) for a, b in zip(ref, cur)] + [0.0])
        mn = float(np.mean([float((a.float() - b.float()).abs().mean()) for a, b in zip(ref, cur)])) if ref else 0.0
        return dict(equal=bool(eq), max_abs_diff=md, mean_abs_diff=mn,
                    ref_dtype=str(ref[0].dtype) if ref else None, cur_dtype=str(cur[0].dtype) if cur else None,
                    ref_shape=[list(x.shape) for x in ref], cur_shape=[list(x.shape) for x in cur])
    eq = bool(torch.equal(ref, cur))
    a = ref.float(); b = cur.float()
    return dict(equal=eq, max_abs_diff=float((a - b).abs().max()),
                mean_abs_diff=float((a - b).abs().mean()),
                ref_dtype=str(ref.dtype), cur_dtype=str(cur.dtype),
                ref_shape=list(ref.shape), cur_shape=list(cur.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "smoke")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    require = core.require
    require(core.sha256_file(core.VAL_MANIFEST) == core.VAL_MANIFEST_SHA, "Validation manifest SHA changed")
    require(core.sha256_file(core.FINAL_CKPT) == core.FINAL_SHA, "Checkpoint SHA changed")
    require(core.sha256_file(core.FINAL_CFG) == "562b0600b3c1fac65f3432fed5a208064baa88bfc353bd5cf2dfcfc5d79de579",
            "Final inference.cfg SHA changed")
    rows = list(csv.DictReader(open(core.VAL_MANIFEST, encoding="utf-8")))
    require(len(rows) == 316, "Validation manifest count")
    sel = [next(r for r in rows if r["image"] == img) for img in SMOKE_FRAMES]
    cfg, model, st, ident = core.load_final_model(device)
    weights_before = sha256(core.FINAL_CKPT)
    state_before = core.state_tensor_hashes(model)
    pstate = core.precision_state()
    require(pstate["deterministic_algorithms"] and not pstate["cudnn_allow_tf32"]
            and not pstate["cuda_matmul_allow_tf32"], "Precision state not FP32/TF32-off/deterministic")
    frames = Frames(sel)
    cache = {}
    rows_out = []
    policy_summary = {p: dict(max_fp32fast_mismatch=None, determinism_max_diff=0.0,
                              smoke_psnr_full=[], smoke_psnr_blind=[], smoke_ssim=[]) for p in core.ALL_POLICIES}
    fp32fast_checks_all = True
    n_calls = dict(window_forwards=0, head_calls=0, neighbor_probability_calls=0, center_detect_calls=0)
    t_start = time.time()
    for idx, row in enumerate(sel):
        x, y, mask, name = frames[idx]
        require(name == row["image"], "Frame order mismatch")
        xg = x.unsqueeze(0).to(device)
        gt = _read_gray(Path(row["gt_path"]))
        blind = _ground_truth_blind_mask(Path(row["mask_path"]).parents[1], Path(name),
                                          row["center_frame"], *gt.shape, cache)
        first_out = {}
        first_caps = {}
        for policy in core.ALL_POLICIES:
            cap = core.Capture(model).__enter__()
            try:
                cap.data = {}
                cap.probs = []
                cap.data["probs"] = cap.probs
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = core.infer_policy(model, xg, cfg, policy)
                yv = out["Y_final"].float().clamp(0, 1)
                arr = yv[0, 0].detach().cpu().numpy().astype(np.float32)
                u8 = np.clip(np.rint(arr * 255), 0, 255).astype(np.uint8)
                torch.cuda.synchronize(device)
                ms = (time.perf_counter() - t0) * 1000.0
                peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20
                peak_res = torch.cuda.max_memory_reserved(device) / 2**20
                caps = cap.snapshot(out)
            finally:
                cap.__exit__(None, None, None)
            n_calls["window_forwards"] += 1
            n_calls["head_calls"] += 1
            n_calls["neighbor_probability_calls"] += 4
            n_calls["center_detect_calls"] += 1
            # metrics
            err2 = (arr.astype(np.float64) * 255.0 - gt.astype(np.float64)) ** 2
            full_psnr = _psnr_from_sse(float(err2.sum()), err2.size)
            blind_psnr = _psnr_from_sse(float(err2[blind].sum()), int(blind.sum()))
            ssim = float(formal_metrics.calculate_ssim(gt, u8))
            policy_summary[policy]["smoke_psnr_full"].append(full_psnr)
            policy_summary[policy]["smoke_psnr_blind"].append(blind_psnr)
            policy_summary[policy]["smoke_ssim"].append(ssim)
            first_out[policy] = out
            first_caps[policy] = caps
            det_max = 0.0
            if idx == 0:
                # second identical call for deterministic max diff <=1e-6
                cap2 = core.Capture(model).__enter__()
                try:
                    cap2.data = {}
                    cap2.probs = []
                    cap2.data["probs"] = cap2.probs
                    with torch.inference_mode():
                        out2 = core.infer_policy(model, xg, cfg, policy)
                    arr2 = out2["Y_final"][0, 0].float().clamp(0, 1).cpu().numpy().astype(np.float32)
                    caps2 = cap2.snapshot(out2)
                finally:
                    cap2.__exit__(None, None, None)
                n_calls["window_forwards"] += 1
                n_calls["head_calls"] += 1
                n_calls["neighbor_probability_calls"] += 4
                n_calls["center_detect_calls"] += 1
                det_max = float(np.abs(arr - arr2).max())
                # also check key tensor exact repeat for deterministic smoke
                for k in ("Y_final", "Y_Res", "delta_T", "M_b"):
                    if k in out and k in out2:
                        det_max = max(det_max, float((out[k].float() - out2[k].float()).abs().max()))
                policy_summary[policy]["determinism_max_diff"] = max(policy_summary[policy]["determinism_max_diff"], det_max)
            rows_out.append(dict(frame=name, sequence=row["sequence"], policy=policy,
                                 e2e_ms=ms, peak_allocated_mib=peak_alloc, peak_reserved_mib=peak_res,
                                 full_psnr=full_psnr, blind_psnr=blind_psnr, ssim=ssim,
                                 determinism_max_diff=det_max))
        # compare policies to original on this frame (first call)
        ref_out, ref_caps = first_out[core.ORIGINAL], first_caps[core.ORIGINAL]
        # active outputs
        active_keys = ["Y_final", "Y_Res", "delta_T", "B_pred", "M_b", "blind_detect", "res"]
        cap_keys = ["D", "V", "Q", "warped_X", "head_out", "fx", "delta_scale", "warped_corr",
                    "x_raw", "s_final", "log_q", "c_base", "aux_input", "trc_candidate",
                    "res_baseline", "trc_delta", "neighbor_probs", "center_prob"]
        frame_comp = {}
        for policy in core.ALL_POLICIES[1:]:
            comp = {}
            for k in active_keys:
                a = ref_out.get(k); b = first_out[policy].get(k)
                if a is None or b is None:
                    continue
                # for B_pred/M_b etc tensors on GPU
                comp["out_" + k] = compare_tensors(a.detach(), b.detach())
            for k in cap_keys:
                a = ref_caps.get(k); b = first_caps[policy].get(k)
                if a is None and b is None:
                    continue
                if k == "last_" + k:  # no-op
                    pass
                comp["cap_" + k] = compare_tensors(a, b)
            frame_comp[policy] = comp
            if policy == core.FP32_FAST:
                bad = [k for k, v in comp.items() if not v["equal"]]
                if bad:
                    fp32fast_checks_all = False
                    policy_summary[policy]["max_fp32fast_mismatch"] = bad
                    policy_summary[policy]["mismatch_details"] = {k: comp[k] for k in bad}
                else:
                    policy_summary[policy]["max_fp32fast_mismatch"] = 0.0
                # also check exact Y_candidate from trc_candidate
            # output max diff for record
            if "out_Y_final" in comp and comp["out_Y_final"]["max_abs_diff"] is not None:
                frame_comp[policy]["output_max_abs_diff"] = comp["out_Y_final"]["max_abs_diff"]
        # append comparison summary into row_out? write separate JSON
        rows_out[-1]["frame_comparison"] = None
        if idx == 0:
            smoke_comparison = frame_comp
        else:
            smoke_comparison = {"frame_001": None} if False else None
        # save per-frame comparison to json by frame
        _atomic_json(out_root / f"comparison_{idx+1}_{row['sequence']}.json", frame_comp)
    # second-frame comparison was computed but only stored first? We overwrote variable; let's write separately during loop below fix not needed
    weights_after = sha256(core.FINAL_CKPT)
    state_after = core.state_tensor_hashes(model)
    elapsed = time.time() - t_start
    checks = dict(
        manifest_sha_ok=True,
        checkpoint_sha_before=weights_before, checkpoint_sha_after=weights_after,
        checkpoint_unchanged=(weights_before == weights_after == core.FINAL_SHA),
        model_state_unchanged=(state_before == state_after),
        precision_state=pstate,
        identity=ident,
        fp32fast_exact_all_smoke_frames=fp32fast_checks_all,
        determinism_ok=all(policy_summary[p]["determinism_max_diff"] <= 1e-6 for p in core.ALL_POLICIES),
        finite_all=all(np.isfinite(r["full_psnr"]) and np.isfinite(r["ssim"]) for r in rows_out),
    )
    all_ok = bool(checks["checkpoint_unchanged"] and checks["model_state_unchanged"]
                  and checks["fp32fast_exact_all_smoke_frames"] and checks["determinism_ok"]
                  and checks["finite_all"])
    summary = dict(
        stage="fixed_engineering_smoke", frames=list(SMOKE_FRAMES),
        validation_manifest=str(core.VAL_MANIFEST), validation_manifest_sha256=core.VAL_MANIFEST_SHA,
        policies=list(core.ALL_POLICIES),
        policy_descriptions=core.POLICY_DESCRIPTIONS,
        all_checks_passed=all_ok, checks=checks,
        policy_summary=policy_summary,
        output_root=str(out_root), gpu_seconds=elapsed, call_counts=n_calls,
        explanations=dict(
            determinism="Each policy repeated on 001/3.png; max abs diff of Y_final and active outputs required <=1e-6.",
            fp32fast="FP32_FAST compared to ORIGINAL on both fixed smoke frames for active outputs and captured key representations; requires torch.equal bitwise exact.",
        ),
    )
    summary["policy_summary"] = {k: {kk: (vv if not isinstance(vv, list) else vv) for kk, vv in v.items()}
                                 for k, v in summary["policy_summary"].items()}
    _atomic_json(out_root / "smoke_summary.json", summary)
    with open(out_root / "smoke_per_frame.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["frame", "sequence", "policy", "e2e_ms", "peak_allocated_mib", "peak_reserved_mib",
                  "full_psnr", "blind_psnr", "ssim", "determinism_max_diff"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows_out)
    print("SMOKE_OK", all_ok, json.dumps({k: checks[k] for k in ("checkpoint_unchanged", "model_state_unchanged",
          "fp32fast_exact_all_smoke_frames", "determinism_ok", "finite_all")}, indent=2), flush=True)
    if not all_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
