#!/usr/bin/env python3
"""Supplemental single-window FLOPs measurement for BasicVSR++ Exp14.

The initial post-lock complexity run recorded timing/consistency correctly for
BasicVSR++ but its FLOPs diagnostic passed raw window [N,C,T,H,W] to the
adapter expecting [N,T,C,H,W] (ValueError; timing unaffected).  This script
measures only the FlopCounterMode count on the same fixed first Q30 window
with corrected adapter input, writes a separate supplement JSON, and updates
the unified aggregation with explicit provenance (timing raw data untouched).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch

from auxq_mixed_precision import core
from auxq_mp_eval import complexity_benchmark as CB
from ipt_experiments import external_eval as ee
from ipt_experiments.training import _atomic_json, sha256

ROOT = CB.ROOT
OUT = ROOT / "complexity"


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    core.set_global_determinism(1234)
    all_rows = list(csv.DictReader(open(core.Q30_MANIFEST, encoding="utf-8")))
    selected = [r for _, r in CB.select_windows(all_rows, per_seq=5)][:30]
    assert len(selected) == 30
    row0 = selected[0]
    from ipt_experiments.phase4_data import Frames
    frames = Frames([row0])
    x, _, _, nm = frames[0]
    assert nm == row0["image"]
    t0 = time.time()
    fwd, model, gen, params, snap, exp, paths, sel, hashes = ee.load_external_model(
        CB.EXP14_RUN, "basicvsrpp", device)
    xg = x.permute(1, 0, 2, 3).unsqueeze(0).to(device)  # [N=1,T=5,C=1,H,W]
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fcm:
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out = fwd(xg)
        torch.cuda.synchronize(device)
    fc = fcm.flop_counts
    total_g = float(sum(fc["Global"].values()) / 1e9)
    by_op = {str(k): float(v / 1e9) for k, v in fc["Global"].items()}
    ident = hashes[0]
    res = dict(
        method="exp14_basicvsrpp_block", purpose="supplemental_single_window_flops_only",
        original_measurement=str(OUT / "exp14_basicvsrpp_block.json"),
        original_measurement_sha256=sha256(OUT / "exp14_basicvsrpp_block.json"),
        original_flops_error="ValueError: Expected [N,T,C,H,W] input, got shape (1, 1, 5, 512, 640); timing/consistency unaffected",
        input_image=nm, input_shape=list(xg.shape), input_dtype=str(xg.dtype),
        model_checkpoint_sha256=ident,
        tf32=core.precision_state(),
        tool="torch.utils.flop_counter.FlopCounterMode", tool_version=torch.__version__,
        counting_rule="2 FLOPs/MAC; conv/bmm only; grid_sample/unfold/softmax/norm/activation/elementwise not counted",
        total_G=total_g, by_op_G=by_op, supported_op_keys=sorted(by_op),
        consistency_output_finite=bool(torch.isfinite(out).all().item()),
        window_forwards=1, gpu_seconds=time.time() - t0,
        script_path=str(Path(__file__).resolve()), script_sha256=sha256(Path(__file__).resolve()),
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    supp = OUT / "flops_exp14_basicvsrpp_block_supplement.json"
    _atomic_json(supp, res)
    # Update unified aggregation with supplement provenance (timing raw untouched).
    up = OUT / "complexity_unified.json"
    u = json.loads(up.read_text())
    for r in u["rows"]:
        if r["method"] == "exp14_basicvsrpp_block":
            r["flops_supported_G"] = total_g
            r["flops_source"] = str(supp)
            r["flops_supplement_sha256"] = sha256(supp)
            r["flops_note"] = "supplemental single-window FlopCounterMode after input-shape diagnostic fix; timing from original complexity measurement"
    u["flops_supplement"] = dict(path=str(supp), sha256=sha256(supp), window_forwards=1,
                                 gpu_seconds=res["gpu_seconds"],
                                 original_measurement_sha256=res["original_measurement_sha256"])
    u["gpu_seconds_including_flops_supplement"] = u["gpu_seconds"] + res["gpu_seconds"]
    _atomic_json(up, u)
    with (OUT / "complexity_unified.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(u["rows"][0].keys())
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(u["rows"])
    _atomic_json(ROOT / "COMPLEXITY_STATUS.json", dict(
        output_dir=str(OUT), summary=str(up), summary_sha256=sha256(up),
        locked_policy=u["locked_policy"], methods=[r["method"] for r in u["rows"]],
        total_window_forwards=u["call_counts"]["total_window_forwards"] + 1,
        flops_supplement=str(supp), flops_supplement_sha256=sha256(supp),
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    print("BASIC_FLOPS_FIX_OK", total_g, by_op, "supp_sha", sha256(supp), flush=True)


if __name__ == "__main__":
    main()
