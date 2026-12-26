"""Formal Q30 461-center evaluation for matched-control checkpoints.

Explicit FP32/TF32-off/deterministic, 512x640 full-frame, batch 1, original_fp32,
paper_fill, float64 SSE, all eight regions, per-sequence and per-image outputs.
No test-set selection is performed; the locked best validation checkpoint is
loaded by SHA256.
"""

import csv
import gc
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from common.determinism import set_global_determinism
from ipt_experiments import manifest, exp16_matched as exm
from ipt_experiments.evaluation import (
    _ground_truth_blind_mask, _read_gray, _psnr_from_sse, write_csv,
)
from ipt_experiments.general_aux_metrics import check_output
from ipt_experiments.paired_outputs import masks_for, region_sums
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256
from inference.mtrc_inference import infer_window

BLOCK = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1")
MANIFEST_Q30 = Path("/root/Qtt/MTRC-IPT-Results/manifests/Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv")
MANIFEST_Q30_SHA = "5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72"
MANIFEST_Q30_DIGEST = "40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c"
EXP07_ARCHIVE = Path(
    "/root/Qtt/MTRC-IPT-Results/evaluation/exp07_trcm_full/trcm/block_v1/full/"
    "ipt-phase2-20261222T041033Z-6cf760e/block_v1"
)
SEALED_Q30 = Path(
    "/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/"
    "evaluation/predictions/exp16_aux_q/Q30/float"
)
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6",
           "depth_ge6", "boundary", "non_blind")
AUXQ_SHA = "10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a"


def canonical_rows():
    require(sha256(MANIFEST_Q30) == MANIFEST_Q30_SHA, "Canonical Q30 manifest changed")
    rows = list(csv.DictReader(MANIFEST_Q30.open(encoding="utf-8")))
    require(len(rows) == 461 and len({r["sequence"] for r in rows}) == 6,
            "Unexpected Q30 manifest rows")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    require(digest == MANIFEST_Q30_DIGEST, "Q30 manifest digest mismatch")
    built = manifest.build(
        BLOCK / "test_severity/Q30/test_blur", BLOCK / "test_sharp",
        BLOCK / "test_severity/Q30/test_mask", "Q30", 461)
    require(built == rows, "Built Q30 rows differ from canonical CSV")
    return rows


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def archived_spatial(name):
    p = (EXP07_ARCHIVE / "Q30/best-be021b9617cf0641/test/40a0e60d6c750574/"
         "spatial_res/float" / (name + ".npy"))
    require(p.is_file(), f"Missing archived Spatial Res {p}")
    arr = np.load(p, allow_pickle=False)
    require(arr.shape == (512, 640) and arr.dtype == np.float32, f"Bad archived spatial {p}")
    return arr


def evaluate_control(run_dir, arm, out_dir, device, gpu_index=0):
    require(arm in exm.SPECS, f"Unknown arm {arm}")
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    det = set_global_determinism(1234)
    st = exm.precision_state()
    require(not st["cudnn_allow_tf32"] and not st["cuda_matmul_allow_tf32"]
            and st["float32_matmul_precision"] == "highest"
            and st["cudnn_deterministic"] and st["deterministic_algorithms"],
            "Control evaluation requires explicit FP32/TF32-off/deterministic")
    sel = json.loads((run_dir / "selected.json").read_text())
    snap = json.loads((run_dir / "config_snapshot.json").read_text())
    require(snap["experiment_id"] == arm, "Run arm mismatch")
    require(sel["arm"] == arm and sel["loss_name"] == exm.SPECS[arm]["loss_name"],
            "Selection metadata mismatch")
    weights = run_dir / "model_stage2" / "model_best_blockv1_trc.pt"
    require(sha256(weights) == sel["sha256"], "Selected checkpoint hash mismatch")
    cfg_path = run_dir / "inference.cfg"
    cfg, model = exm.load(str(cfg_path), str(weights), sel["sha256"], arm)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require((total, trainable) == (exm.TOTAL_PARAMS, exm.TRAINABLE_PARAMS),
            "Control parameter count mismatch")
    ident_start = exm.identity(model)
    require(ident_start["frozen_sha256"] == exm.BLOCK_FROZEN_SHA256, "Control frozen drift")
    model.to(device).eval()
    rows = canonical_rows()
    frames = Frames(rows)
    cache = {}
    per_image_long = []
    per_image_summary = []
    per_seq = defaultdict(lambda: {r: [0, 0.0] for r in REGIONS})
    pooled = {r: [0, 0.0] for r in REGIONS}
    spatial_equal = 0
    times = []
    sha_rows = []
    float_root = out_dir / "float"
    pred_root = out_dir / "predictions"
    (float_root / "001").parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows):
        name, seq = row["image"], row["sequence"]
        x, y, mask, got = frames[i]
        require(got == name and tuple(x.shape) == (1, 5, 512, 640), "Frame order/shape mismatch")
        xg = x.unsqueeze(0).to(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                pred = infer_window(model, xg, "original_fp32", cfg)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
        check_output(pred)
        res = pred["Y_Res"][0, 0].detach().cpu().numpy().astype(np.float32)
        full = pred["Y_final"][0, 0].detach().cpu().numpy().astype(np.float32)
        require(full.shape == (512, 640) and res.shape == (512, 640)
                and np.isfinite(full).all() and np.isfinite(res).all()
                and float(full.min()) >= 0 and float(full.max()) <= 1,
                f"Invalid output {arm}/{name}")
        arch_sp = archived_spatial(name)
        require(np.array_equal(res, arch_sp), f"Spatial Res mismatch vs sealed archive {arm}/{name}")
        spatial_equal += 1
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        blind = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1], Path(name), row["center_frame"],
            *gt.shape, cache)
        masks, _ = masks_for(blind)
        stats = region_sums(full.astype(np.float64) * 255.0, gt, masks, {})
        # region_sums returns counts/sse using mask keys; partitions empty.
        err_full = full.astype(np.float64) * 255.0 - gt
        row_psnr = {}
        for reg in REGIONS:
            m = masks[reg]
            n = int(m.sum())
            sse = float(np.square(err_full[m], dtype=np.float64).sum()) if n else 0.0
            # Cross-check helper region_sums output.
            n_ref, sse_ref = stats[reg]
            require(n == n_ref and abs(sse - sse_ref) <= 1e-9 * max(1.0, abs(sse)),
                    f"Region sum mismatch {arm}/{name}/{reg}")
            ps = _psnr_from_sse(sse, n) if n else None
            per_image_long.append(dict(
                arm=arm, image=name, sequence=seq, region=reg,
                pixels=n, sse=sse, psnr=ps))
            per_seq[seq][reg][0] += n
            per_seq[seq][reg][1] += sse
            pooled[reg][0] += n
            pooled[reg][1] += sse
            if n:
                row_psnr[reg] = ps
        per_image_summary.append(dict(
            arm=arm, image=name, sequence=seq,
            full_psnr=row_psnr.get("full"), blind_psnr=row_psnr.get("blind"),
            interior_psnr=row_psnr.get("interior"),
            depth_2_4_psnr=row_psnr.get("depth_2_4"),
            depth_4_6_psnr=row_psnr.get("depth_4_6"),
            depth_ge6_psnr=row_psnr.get("depth_ge6"),
            boundary_psnr=row_psnr.get("boundary"),
            non_blind_psnr=row_psnr.get("non_blind"),
            full_sse=pooled["full"][1] if False else float(np.square(err_full).sum()),
            full_count=int(err_full.size),
            blind_sse=pooled["blind"][1] if False else float(
                np.square(err_full[blind], dtype=np.float64).sum()),
            blind_count=int(blind.sum()),
        ))
        fp = float_root / (name + ".npy")
        fp.parent.mkdir(parents=True, exist_ok=True)
        with fp.open("xb") as stream:
            np.save(stream, np.ascontiguousarray(full), allow_pickle=False)
        png = pred_root / name
        png.parent.mkdir(parents=True, exist_ok=True)
        require(cv2.imwrite(str(png), np.rint(full * 255).astype(np.uint8)), "PNG write failed")
        sha_rows.append(dict(image=name, float_sha256=sha256(fp), png_sha256=sha256(png)))
        if i % 50 == 0 or i + 1 == len(rows):
            print(f"{arm} {i+1}/{len(rows)} ms={1000*times[-1]:.1f}", flush=True)
    require(spatial_equal == 461, "Spatial Res equality count")
    ident_end = exm.identity(model)
    require(ident_end == ident_start, "Model identity changed during evaluation")
    write_csv(out_dir / "per_image_metrics.csv", per_image_long)
    write_csv(out_dir / "per_image_summary.csv", per_image_summary)
    pooled_rows = []
    for reg in REGIONS:
        n, sse = pooled[reg]
        pooled_rows.append(dict(
            arm=arm, region=reg, pixels=n, sse=sse,
            mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
    write_csv(out_dir / "pooled_metrics.csv", pooled_rows)
    seq_rows = []
    for seq in sorted(per_seq):
        for reg in REGIONS:
            n, sse = per_seq[seq][reg]
            seq_rows.append(dict(
                arm=arm, sequence=seq, region=reg, pixels=n, sse=sse,
                mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
    write_csv(out_dir / "per_sequence_metrics.csv", seq_rows)
    write_csv(out_dir / "prediction_hashes.csv", sha_rows)
    summary = dict(
        arm=arm,
        run_dir=str(run_dir),
        workspace=str(exm.WORKSPACE_ROOT),
        checkpoint_sha256=sel["sha256"],
        selection=sel,
        config_snapshot_sha256=sha256(run_dir / "config_snapshot.json"),
        inference_cfg_sha256=sha256(cfg_path),
        frozen_sha256=ident_end["frozen_sha256"],
        params=dict(total=total, trainable=trainable),
        test_manifest=str(MANIFEST_Q30),
        test_manifest_sha256=MANIFEST_Q30_SHA,
        test_manifest_digest=MANIFEST_Q30_DIGEST,
        centers=461,
        sequences=6,
        precision=dict(
            inference="original_fp32, autocast disabled, 512x640 full-frame, batch 1, no tiling",
            tf32=st,
            determinism=det,
        ),
        protocol="float32 prediction * 255 vs uint8 GT; float64 SSE; pooled PSNR; 8 regions",
        spatial_res_equal_frames=spatial_equal,
        pooled={r["region"]: r for r in pooled_rows},
        seconds=sum(times),
        ms_per_frame=1000.0 * sum(times) / len(times),
        files={},
    )
    for rel in ("pooled_metrics.csv", "per_sequence_metrics.csv",
                "per_image_metrics.csv", "per_image_summary.csv", "prediction_hashes.csv"):
        summary["files"][rel] = sha256(out_dir / rel)
    _atomic_json(out_dir / "summary.json", summary)
    _atomic_json(out_dir / "determinism.json", det)
    return summary
