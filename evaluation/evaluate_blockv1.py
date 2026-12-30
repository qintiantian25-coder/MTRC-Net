#!/usr/bin/env python3
"""Evaluate Block-v1 predictions with the official pooled region protocol.

Official paper protocol for Block-v1 (Q06/Q12/Q18/Q30):
- five-frame centers built from test_blur/test_sharp/test_mask;
- prediction values are expected as float32 .npy files in ``predictions``
  (e.g. ``001/3.png.npy``), clamped to [0, 1]; the metric uses
  ``prediction_float32 * 255`` against uint8 GT;
- float64 SSE is accumulated over all pixels of each region across all center
  frames; pooled PSNR = 10*log10(255^2 / max(SSE/N, 1e-12));
- SSIM is the arithmetic mean over center frames of uint8-rounded SSIM;
- regions: Full, Blind, Interior, Depth 2-4/4-6/>=6, Boundary, Non-blind.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluation import evaluate as formal_metrics
from ipt_experiments.evaluation import (
    _ground_truth_blind_mask,
    _psnr_from_sse,
    _read_gray,
    _region_masks,
)
from ipt_experiments.manifest import build

REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")


def evaluate(dataset_root: Path, severity: str, predictions: Path, expected_centers: int | None = 461):
    root = dataset_root / "test_severity" / severity
    rows = build(root / "test_blur", dataset_root / "test_sharp", root / "test_mask", severity, expected_centers)
    if len({r["sequence"] for r in rows}) != 6:
        raise ValueError("Expected six sequences in the Block-v1 test split")
    pooled = {r: [0, 0.0] for r in REGIONS}
    ssim_sum = 0.0
    cache = {}
    for row in rows:
        name = row["image"]
        pred_path = predictions / (name + ".npy")
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing prediction: {pred_path}")
        pred = np.load(pred_path, allow_pickle=False)
        gt = _read_gray(Path(row["gt_path"]))
        if pred.shape != gt.shape or pred.dtype != np.float32 or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction {pred_path}: shape={pred.shape}, dtype={pred.dtype}")
        if float(pred.min()) < 0.0 or float(pred.max()) > 1.0:
            raise ValueError(f"Prediction outside [0,1]: {pred_path}")
        blind = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1], Path(name), row["center_frame"], *gt.shape, cache
        )
        masks = dict(_region_masks(blind))
        masks["non_blind"] = ~blind
        err = pred.astype(np.float64) * 255.0 - gt.astype(np.float64)
        err2 = np.square(err, dtype=np.float64)
        frame_psnr = {}
        for region in REGIONS:
            mask = masks[region]
            n = int(mask.sum())
            sse = float(err2[mask].sum(dtype=np.float64)) if n else 0.0
            pooled[region][0] += n
            pooled[region][1] += sse
            frame_psnr[region] = _psnr_from_sse(sse, n) if n else None
        pred8 = np.clip(np.rint(pred * 255.0), 0, 255).astype(np.uint8)
        ssim_sum += float(formal_metrics.calculate_ssim(gt, pred8))
    result = dict(
        severity=severity,
        centers=len(rows),
        predictions=str(predictions),
        metric="Block-v1 pooled PSNR; float32 prediction*255 vs uint8 GT; float64 SSE",
        regions={},
        ssim_mean=ssim_sum / len(rows),
    )
    for region in REGIONS:
        n, sse = pooled[region]
        result["regions"][region] = dict(
            pixels=n,
            sse=sse,
            psnr=_psnr_from_sse(sse, n) if n else None,
        )
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Official Block-v1 pooled-region evaluation")
    ap.add_argument("--dataset-root", type=Path, default=Path("./data_block_v1"))
    ap.add_argument("--severity", choices=("Q06", "Q12", "Q18", "Q30"), default="Q30")
    ap.add_argument("--predictions", type=Path, required=True,
                    help="Directory containing float32 .npy predictions named like 001/3.png.npy")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--expected-centers", type=int, default=461,
                    help="Expected number of center frames (default 461; pass 0 to disable)")
    args = ap.parse_args(argv)
    expected = args.expected_centers or None
    result = evaluate(args.dataset_root, args.severity, args.predictions, expected)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
