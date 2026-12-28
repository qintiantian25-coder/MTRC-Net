#!/usr/bin/env python3
"""Unified FP32/TF32-off complexity measurement: BasicVSR++ Exp14 vs AUX-Q.

Same protocol as sealed complexity_worker: 30 fixed Q30 windows (5/sequence),
batch 1, 512x640, warmup 10, 3 repeats, synchronized end-to-end wall-clock
including H2D, full forward, clamp+uint8 and sync, excluding disk/scoring.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
from common.determinism import set_global_determinism
from ipt_experiments import aligned_fusion as af, exp16_aux as e16, external_eval as ee
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
Q30_MANIFEST = af.Q30_MANIFEST
SEALED_AUX = Path(
    "/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/"
    "evaluation/predictions/exp16_aux_q/Q30/float")
EXP14_RUN = ee.SPECS["basicvsrpp_block"]["run"]


def select_windows(rows, per_seq=5):
    grouped = {}
    for i, r in enumerate(rows):
        grouped.setdefault(r["sequence"], []).append((i, r))
    selected = []
    for seq in sorted(grouped):
        arr = grouped[seq]
        idxs = [int(round(k * (len(arr) - 1) / (per_seq - 1))) for k in range(per_seq)]
        for j in idxs:
            selected.append(arr[j])
    return selected


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(
        count=int(a.size), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
        std_ms=float(a.std(ddof=1)) if a.size > 1 else 0.0,
        p95_ms=float(np.percentile(a, 95)), min_ms=float(a.min()), max_ms=float(a.max()))


def precision_state():
    return dict(
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
    )


def make_inputs(rows, device):
    frames = Frames(rows)
    outs = []
    for i, row in enumerate(rows):
        x, _, _, name = frames[i]
        outs.append((x.contiguous(), name))
    return outs


def measure_aux_q(rows, device, warmup, measure, repeat):
    from torch.utils.flop_counter import FlopCounterMode
    from inference.mtrc_inference import infer_window
    weights = af.OLD_RUN / "model_stage2/model_best_blockv1_trc.pt"
    require(sha256(weights) == af.AUX_SHA, "AUX-Q checkpoint changed")
    cfg, model = e16.load(str(af.OLD_RUN / "inference.cfg"), str(weights), af.AUX_SHA, "aux_q")
    model.to(device).eval()
    ident_start = e16.identity(model)
    params = dict(total=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))

    def make(x, for_spatial=False):
        return x.unsqueeze(0).to(device)

    def forward_core(xg):
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                return model(xg, detect_mode=cfg.detect_mode)

    def e2e(x):
        t0 = time.perf_counter()
        xg = make(x)
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out = infer_window(model, xg, "original_fp32", cfg)
                arr = out["Y_final"][0, 0].float().clamp(0, 1).cpu().numpy()
                u8 = np.clip(np.rint(arr * 255), 0, 255).astype(np.uint8)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0, arr, u8

    ref_dir = SEALED_AUX
    return dict(model=model, cfg=cfg, make=make, forward_core=forward_core, e2e=e2e,
                reference=lambda name: ref_dir / (name + ".npy"),
                ident_fn=e16.identity, params=params,
                config=af.OLD_RUN / "inference.cfg", weights=weights,
                sha=af.AUX_SHA, mode="aux_q", workspace=str(af.OLD_RUN)), ident_start


def measure_basic(rows, device, warmup, measure, repeat):
    from torch.utils.flop_counter import FlopCounterMode
    fwd, model, gen, params, snap, exp, paths, selected, hashes = ee.load_external_model(
        EXP14_RUN, "basicvsrpp", device)

    def make(x, for_spatial=False):
        # x is [C=1,T=5,H,W]; BasicVSR++ adapter expects [N,T,C,H,W].
        return x.permute(1, 0, 2, 3).unsqueeze(0).to(device)

    def forward_core(xg):
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                return fwd(xg)

    def e2e(x):
        t0 = time.perf_counter()
        xg = make(x)
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out = fwd(xg)
                arr = out[0, 0].float().clamp(0, 1).cpu().numpy()
                u8 = np.clip(np.rint(arr * 255), 0, 255).astype(np.uint8)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0, arr, u8

    ref_dir = PF / "external_eval/basicvsrpp_block/Q30/float"
    return dict(model=model, cfg=None, make=make, forward_core=forward_core, e2e=e2e,
                reference=lambda name: ref_dir / (name + ".npy"),
                ident_fn=lambda m: {"state_sha256": hashes[0]},
                params=params, config=paths[0], weights=paths[0],
                sha=hashes[0], mode="block_v1_finetune_basicvsrpp",
                workspace=str(EE_WORKSPACE)), None


EE_WORKSPACE = str(WS)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def run_method(name, rows, device, warmup, measure, repeat, out):
    det = set_global_determinism(1234)
    st = precision_state()
    require(not st["cudnn_allow_tf32"] and not st["matmul_allow_tf32"]
            and st["float32_matmul_precision"] == "highest" and st["deterministic_algorithms"],
            "Complexity requires FP32/TF32-off/deterministic")
    from torch.utils.flop_counter import FlopCounterMode
    windows = make_inputs(rows, device)
    if name == "exp16_aux_q":
        spec, ident_start = measure_aux_q(rows, device, warmup, measure, repeat)
    elif name == "exp14_basicvsrpp_block":
        spec, ident_start = measure_basic(rows, device, warmup, measure, repeat)
    else:
        raise ValueError(name)
    model = spec["model"]
    if ident_start is None:
        ident_start = spec["ident_fn"](model)
    m = len(windows)
    # Consistency first window.
    _, arr0, u8_0 = spec["e2e"](windows[0][0])
    ref_path = spec["reference"](windows[0][1])
    consistency = dict(image=windows[0][1], reference=str(ref_path), reference_exists=ref_path.is_file())
    if ref_path.is_file():
        ref = np.load(ref_path, allow_pickle=False)
        consistency.update(
            reference_sha256=sha256(ref_path),
            max_abs_diff=float(np.abs(arr0 - ref).max()),
            bitwise_equal=bool(np.array_equal(arr0, ref)),
            uint8_diff_pixels=int((u8_0 != np.clip(np.rint(ref * 255), 0, 255).astype(np.uint8)).sum()))
    # FLOPs one forward first window.
    xg0 = spec["make"](windows[0][0])
    flops = dict(
        tool="torch.utils.flop_counter.FlopCounterMode",
        tool_version=torch.__version__,
        counting_rule="2 FLOPs/MAC; conv/bmm only; grid_sample/unfold/softmax/norm/activation/elementwise not counted",
    )
    try:
        with FlopCounterMode(display=False) as fcm:
            spec["forward_core"](xg0)
        torch.cuda.synchronize(device)
        fc = fcm.flop_counts
        total_g = float(sum(fc["Global"].values()) / 1e9)
        by_op = {str(k): float(v / 1e9) for k, v in fc["Global"].items()}
        flops.update(total_G=total_g, by_op_G=by_op,
                     supported_op_keys=sorted(by_op),
                     uncovered_ops_note=(
                         "FlopCounterMode covers only conv/bmm. BasicVSR++ SPyNet optical-flow "
                         "submodules, deformable convolutions/grid_sample or custom ops not exposed "
                         "as conv/bmm are not included in supported_op_keys; AUX-Q grid_sample/unfold/"
                         "elementwise and neighbor warp ops are likewise not counted."
                         if name == "exp14_basicvsrpp_block" else
                         "FlopCounterMode covers only conv/bmm; AUX-Q grid_sample, unfold, "
                         "probability interpolation, normalization and elementwise ops are not counted."))
    except Exception as exc:
        flops["error"] = f"{type(exc).__name__}: {exc}"
    if name == "exp16_aux_q":
        # Auxiliary total FLOPs breakdown from sealed-like module keys is optional; record total.
        pass
    del xg0
    gc.collect(); torch.cuda.empty_cache()
    # Warmup.
    for w in range(warmup):
        spec["e2e"](windows[w % m][0])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    raw = []
    all_ms = []
    for rep in range(repeat):
        for i, (x, imname) in enumerate(windows[:measure]):
            ms, _, _ = spec["e2e"](x)
            all_ms.append(ms)
            raw.append(dict(method=name, repeat=rep + 1, iter=i + 1, image=imname, ms=ms))
        print(f"[{name}] repeat {rep+1}/{repeat} mean={np.mean(all_ms):.3f}ms", flush=True)
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20
    peak_res = torch.cuda.max_memory_reserved(device) / 2**20
    ident_end = spec["ident_fn"](model)
    require(ident_end == ident_start, "Model identity changed during complexity benchmark")
    timing = summarize(all_ms)
    raw_path = out / f"timing_{name}.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader(); w.writerows(raw)
    result = dict(
        method=name,
        workspace=spec["workspace"],
        checkpoint_sha256=spec["sha"],
        config=str(spec["config"]), config_sha256=sha256(spec["config"]),
        mode=spec["mode"],
        params=spec["params"],
        tf32=st, determinism=det,
        timing_protocol=dict(
            input="Q30 fixed 30 windows (5/sequence) canonical manifest",
            warmup=warmup, measure_windows=measure, repeat=repeat,
            total_timed_iterations=len(all_ms),
            metric="synchronized wall-clock from CPU input to GPU, full model forward/clamp+uint8, CUDA synchronize; excludes disk I/O and scoring",
        ),
        timing_ms=timing,
        memory_mib=dict(peak_allocated=float(peak_alloc), peak_reserved=float(peak_res)),
        flops=flops,
        consistency_vs_formal_prediction=consistency,
        identity_start=ident_start, identity_end=ident_end,
        raw_timing_csv=str(raw_path), raw_timing_sha256=sha256(raw_path),
    )
    _atomic_json(out / f"{name}.json", result)
    print(f"[{name}] BENCH_DONE mean={timing['mean_ms']:.3f}ms peak={peak_alloc:.2f}MiB flops={flops.get('total_G')}", flush=True)
    return result


def params_total(params):
    if isinstance(params, dict):
        if "total" in params:
            return int(params["total"])
        return int(sum(params.values()))
    return int(params)


def aggregate_existing(out, args):
    results = {}
    for name in ("exp14_basicvsrpp_block", "exp16_aux_q"):
        path = out / f"{name}.json"
        require(path.is_file(), f"Missing completed measurement {path}")
        results[name] = json.loads(path.read_text())
    rows = []
    for name, d in results.items():
        rows.append(dict(
            method=name,
            total_params=params_total(d["params"]),
            flops_supported_G=d["flops"].get("total_G"),
            e2e_mean_ms=d["timing_ms"]["mean_ms"],
            e2e_median_ms=d["timing_ms"]["median_ms"],
            e2e_p95_ms=d["timing_ms"]["p95_ms"],
            peak_allocated_mib=d["memory_mib"]["peak_allocated"],
            peak_reserved_mib=d["memory_mib"]["peak_reserved"],
            checkpoint_sha256=d["checkpoint_sha256"],
        ))
    with (out / "complexity_pair.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    _atomic_json(out / "complexity_pair.json", dict(
        protocol=dict(
            gpu="NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU0 exclusive / same session",
            input="Q30 30 fixed windows, 5 frames, 512x640, batch 1",
            warmup=args.warmup, measure=args.measure, repeat=args.repeat,
            precision="FP32 TF32-off deterministic",
            timing_scope="CPU input -> GPU, full forward, clamp+uint8, sync; no disk/scoring",
        ),
        rows=rows,
        basicvsrpp_ops=results["exp14_basicvsrpp_block"]["flops"].get("supported_op_keys"),
        auxq_ops=results["exp16_aux_q"]["flops"].get("supported_op_keys"),
        caveat="FlopCounterMode counts conv/bmm only; check op keys for uncovered ops (deform conv, grid_sample, SPyNet custom ops).",
        reused_completed_measurement=True,
        measurement_sources={k: dict(path=str(out / f"{k}.json"), sha256=sha256(out / f"{k}.json")) for k in results},
    ))
    print("COMPLEXITY_PAIR_OK", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measure", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--reuse-existing", action="store_true")
    args = ap.parse_args(argv)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    out = PF / "complexity"
    out.mkdir(parents=True, exist_ok=True)
    require(sha256(Q30_MANIFEST) == af.Q30_MANIFEST_SHA, "Q30 manifest changed")
    all_rows = list(csv.DictReader(Q30_MANIFEST.open(encoding="utf-8")))
    selected = [r for _, r in select_windows(all_rows, per_seq=5)][: args.measure]
    require(len(selected) == args.measure, "Insufficient windows")
    if args.reuse_existing:
        aggregate_existing(out, args)
        return
    results = {}
    for name in ("exp14_basicvsrpp_block", "exp16_aux_q"):
        results[name] = run_method(name, selected, device, args.warmup, args.measure, args.repeat, out)
    aggregate_existing(out, args)


if __name__ == "__main__":
    main()
