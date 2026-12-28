#!/usr/bin/env python3
"""Post-lock unified complexity benchmark for the final AUX-Q inference.

Configs: BasicVSR++ Exp14 reference, original FP32, FP32-FAST (only if it
passed exact equivalence validation) and the locked mixed policy (if distinct).
Protocol: 30 fixed Q30 windows (5/sequence, same as sealed complexity table),
batch 1, 512x640, warmup 10, repeat 3, FP32/TF32-off deterministic,
synchronized end-to-end including CPU input H2D, full policy forward,
Y_final clamp + CPU + uint8 conversion and CUDA synchronize; disk I/O and
scoring excluded.  Results only report; they never feed back to policy choice.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from auxq_mixed_precision import core
from common.determinism import set_global_determinism
from ipt_experiments import exp16_aux as e16
from ipt_experiments import external_eval as ee
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256

ROOT = Path("/root/Qtt/MTRC-IPT-Results/mixed_precision_aux_q/20261227T094116Z")
PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
EXP14_RUN = ee.SPECS["basicvsrpp_block"]["run"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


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
    return dict(count=int(a.size), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
                std_ms=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                p95_ms=float(np.percentile(a, 95)), min_ms=float(a.min()), max_ms=float(a.max()))


def verify_lock(root: Path):
    lp = root / "POLICY_LOCK.json"
    require(lp.is_file(), "POLICY_LOCK.json missing")
    lock = json.loads(lp.read_text())
    require(lock["selected_policy"] in core.ALL_POLICIES, "Invalid locked policy")
    require(lock["checkpoint_sha256"] == core.FINAL_SHA, "Locked checkpoint SHA mismatch")
    for rel, h in lock["implementation_files_sha256"].items():
        p = core.WS / "auxq_mixed_precision" / rel
        require(p.is_file() and sha256(p) == h, f"Implementation changed after lock: {rel}")
    return lock


def make_aux_spec(policy, device):
    cfg, model, st, ident = core.load_final_model(device)
    pstate = core.precision_state()
    weights = core.FINAL_CKPT
    params = dict(total=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  head=sum(p.numel() for p in model.restoration_network.trc_head.parameters()),
                  aux_proj=sum(p.numel() for p in model.restoration_network.trc_head.aux_proj.parameters()))
    ident_start = core.state_tensor_hashes(model)

    def e2e(x):
        t0 = time.perf_counter()
        xg = x.unsqueeze(0).to(device)
        with torch.inference_mode():
            out = core.infer_policy(model, xg, cfg, policy)
            yv = out["Y_final"].float().clamp(0.0, 1.0)
            arr = yv[0, 0].detach().cpu().numpy().astype(np.float32)
            u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0, arr, u8

    def forward_core(xg):
        with torch.inference_mode():
            return core.infer_policy(model, xg, cfg, policy)

    return dict(model=model, cfg=cfg, e2e=e2e, forward_core=forward_core,
                ident_fn=core.state_tensor_hashes, ident_start=ident_start,
                reference=lambda name: core.SEALED_Q30_FLOAT / (name + ".npy"),
                params=params, config=core.FINAL_CFG, weights=weights,
                sha=core.FINAL_SHA, mode=f"aux_q:{policy}", workspace=str(core.FINAL_RUN),
                policy=policy, tf32=pstate, extra=dict(identity=ident, load_determinism=st))


def make_basic_spec(device):
    fwd, model, gen, params, snap, exp, paths, selected, hashes = ee.load_external_model(
        EXP14_RUN, "basicvsrpp", device)

    def e2e(x):
        t0 = time.perf_counter()
        xg = x.permute(1, 0, 2, 3).unsqueeze(0).to(device)  # [C,T,H,W] -> [N,T,C,H,W]
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                out = fwd(xg)
                yv = out[0, 0].float().clamp(0.0, 1.0)
                arr = yv.detach().cpu().numpy().astype(np.float32)
                u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0, arr, u8

    def forward_core(xg):
        # Accept either already-adapter [N,T,C,H,W] or raw window [N,C,T,H,W].
        if xg.dim() == 5 and xg.shape[1] == 1 and xg.shape[2] == 5:
            xg = xg.permute(0, 2, 1, 3, 4).contiguous()
        with torch.inference_mode():
            with torch.amp.autocast(device_type="cuda", enabled=False):
                return fwd(xg)

    ref_dir = PF / "external_eval/basicvsrpp_block/Q30/float"
    return dict(model=model, cfg=None, e2e=e2e, forward_core=forward_core,
                ident_fn=lambda m: {"state_sha256": hashes[0]},
                ident_start=None, reference=lambda name: ref_dir / (name + ".npy"),
                params=params, config=paths[0], weights=paths[0],
                sha=hashes[0], mode="block_v1_finetune_basicvsrpp", workspace=str(core.WS),
                policy="exp14_basicvsrpp_block",
                tf32=core.precision_state(), extra=dict(external_eval_paths=list(map(str, paths))))


def measure(name, rows, device, warmup, measure_n, repeat, out_dir, make_spec, role):
    det = set_global_determinism(1234)
    st = core.precision_state()
    require(not st["cudnn_allow_tf32"] and not st["cuda_matmul_allow_tf32"]
            and st["float32_matmul_precision"] == "highest" and st["deterministic_algorithms"],
            "Complexity requires FP32/TF32-off/deterministic")
    frames = Frames(rows)
    windows = []
    for i, row in enumerate(rows):
        x, _, _, nm = frames[i]
        require(nm == row["image"], "Window order mismatch")
        windows.append((x.contiguous(), nm))
    spec = make_spec(device)
    model = spec["model"]
    ident_start = spec["ident_start"] if spec["ident_start"] is not None else spec["ident_fn"](model)
    m = len(windows)
    # Consistency vs formal reference prediction (first window, same protocol path).
    _, arr0, u8_0 = spec["e2e"](windows[0][0])
    ref_path = spec["reference"](windows[0][1])
    consistency = dict(image=windows[0][1], reference=str(ref_path), reference_exists=ref_path.is_file())
    if ref_path.is_file():
        ref = np.load(ref_path, allow_pickle=False)
        ref32 = ref.astype(np.float32)
        consistency.update(
            reference_sha256=sha256(ref_path),
            max_abs_diff=float(np.abs(arr0.astype(np.float64) - ref32.astype(np.float64)).max()),
            bitwise_equal=bool(np.array_equal(arr0, ref32)),
            uint8_diff_pixels=int((u8_0 != np.clip(np.rint(ref32 * 255.0), 0, 255).astype(np.uint8)).sum()))
    # FLOPs one forward on first window.
    xg0 = windows[0][0].unsqueeze(0).to(device)
    flops = dict(
        tool="torch.utils.flop_counter.FlopCounterMode",
        tool_version=torch.__version__,
        counting_rule="2 FLOPs/MAC; conv/bmm only; grid_sample/unfold/softmax/norm/activation/elementwise not counted",
    )
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fcm:
            spec["forward_core"](xg0)
        torch.cuda.synchronize(device)
        fc = fcm.flop_counts
        total_g = float(sum(fc["Global"].values()) / 1e9)
        by_op = {str(k): float(v / 1e9) for k, v in fc["Global"].items()}
        flops.update(total_G=total_g, by_op_G=by_op, supported_op_keys=sorted(by_op),
                     uncovered_ops_note=(
                         "FlopCounterMode covers conv/bmm only. SPyNet/deformable/custom ops or "
                         "grid_sample/unfold/probability interpolation/elementwise ops are not counted; "
                         "mixed policies use the same active conv/bmm arithmetic (lower precision does not "
                         "reduce counted MACs)."))
    except Exception as exc:
        flops["error"] = f"{type(exc).__name__}: {exc}"
    del xg0
    gc.collect()
    torch.cuda.empty_cache()
    # Warmup.
    for w in range(warmup):
        spec["e2e"](windows[w % m][0])
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    raw = []
    all_ms = []
    t0 = time.time()
    for rep in range(repeat):
        for i, (x, imname) in enumerate(windows[:measure_n]):
            ms, _, _ = spec["e2e"](x)
            all_ms.append(ms)
            raw.append(dict(method=name, role=role, repeat=rep + 1, iter=i + 1, image=imname, ms=ms))
        print(f"[COMPLEXITY {name}] repeat {rep+1}/{repeat} mean={np.mean(all_ms):.3f}ms", flush=True)
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2**20
    peak_res = torch.cuda.max_memory_reserved(device) / 2**20
    ident_end = spec["ident_fn"](model)
    require(ident_end == ident_start, f"Model identity changed during complexity benchmark: {name}")
    timing = summarize(all_ms)
    raw_path = out_dir / f"timing_{name}.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader(); w.writerows(raw)
    result = dict(
        method=name, role=role, policy=spec.get("policy"),
        workspace=spec["workspace"],
        checkpoint_sha256=spec["sha"],
        config=str(spec["config"]),
        config_sha256=sha256(spec["config"]) if spec["config"] and Path(spec["config"]).is_file() else None,
        mode=spec["mode"], params=spec["params"],
        tf32=spec["tf32"], determinism=det,
        timing_protocol=dict(
            input="30 fixed Q30 windows (5/sequence) from canonical manifest",
            warmup=warmup, measure_windows=measure_n, repeat=repeat,
            total_timed_iterations=len(all_ms),
            metric="synchronized wall-clock including CPU input H2D, full policy forward, Y_final clamp + CPU + uint8, CUDA synchronize; excludes disk I/O and scoring",
        ),
        timing_ms=timing,
        memory_mib=dict(peak_allocated=float(peak_alloc), peak_reserved=float(peak_res)),
        flops=flops,
        consistency_vs_formal_prediction=consistency,
        identity_start=ident_start, identity_end=ident_end,
        raw_timing_csv=str(raw_path), raw_timing_sha256=sha256(raw_path),
        gpu_seconds=time.time() - t0,
        extra=spec.get("extra"),
    )
    _atomic_json(out_dir / f"{name}.json", result)
    print(f"[COMPLEXITY {name}] DONE mean={timing['mean_ms']:.3f}ms median={timing['median_ms']:.3f} "
          f"p95={timing['p95_ms']:.3f} peak={peak_alloc:.2f}MiB flops={flops.get('total_G')}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def params_total(params):
    if isinstance(params, dict):
        if "total" in params:
            return int(params["total"])
        return int(sum(v for v in params.values() if isinstance(v, (int, float))))
    return int(params)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measure", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args(argv)
    root = args.root
    lock = verify_lock(root)
    out_dir = args.out or (root / "complexity")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    require(sha256(core.Q30_MANIFEST) == core.Q30_MANIFEST_SHA, "Q30 manifest changed")
    all_rows = list(csv.DictReader(open(core.Q30_MANIFEST, encoding="utf-8")))
    selected = [r for _, r in select_windows(all_rows, per_seq=5)][:args.measure]
    require(len(selected) == args.measure == 30, "Window selection mismatch")
    val_summary_path = root / "validation/validation_summary.json"
    val = json.loads(val_summary_path.read_text())
    fp32fast_passed = bool(lock.get("fp32fast_passed"))
    locked_policy = lock["selected_policy"]
    configs = [("exp14_basicvsrpp_block", "reference_basicvsrpp", make_basic_spec, None)]
    configs.append(("original_fp32", "original_fp32", lambda dev: make_aux_spec(core.ORIGINAL, dev), core.ORIGINAL))
    if fp32fast_passed:
        configs.append(("FP32_FAST", "fp32_fast_exact", lambda dev: make_aux_spec(core.FP32_FAST, dev), core.FP32_FAST))
    if locked_policy not in (core.ORIGINAL, core.FP32_FAST):
        configs.append((locked_policy, "locked_mixed_policy", lambda dev: make_aux_spec(locked_policy, dev), locked_policy))
    t_proc = time.time()
    results = []
    for name, role, maker_fn, _pol in configs:
        if (out_dir / f"{name}.json").is_file():
            raise ValueError(f"Refusing to overwrite existing measurement {out_dir / name}")
        results.append(measure(name, selected, device, args.warmup, args.measure, args.repeat,
                               out_dir, maker_fn, role))
    rows = []
    for d in results:
        rows.append(dict(
            method=d["method"], role=d["role"],
            total_params=params_total(d["params"]),
            flops_supported_G=d["flops"].get("total_G"),
            e2e_mean_ms=d["timing_ms"]["mean_ms"],
            e2e_median_ms=d["timing_ms"]["median_ms"],
            e2e_p95_ms=d["timing_ms"]["p95_ms"],
            e2e_min_ms=d["timing_ms"]["min_ms"],
            e2e_max_ms=d["timing_ms"]["max_ms"],
            e2e_std_ms=d["timing_ms"]["std_ms"],
            peak_allocated_mib=d["memory_mib"]["peak_allocated"],
            peak_reserved_mib=d["memory_mib"]["peak_reserved"],
            checkpoint_sha256=d["checkpoint_sha256"],
            consistency_max_abs_diff=d["consistency_vs_formal_prediction"].get("max_abs_diff"),
            consistency_bitwise_equal=d["consistency_vs_formal_prediction"].get("bitwise_equal"),
        ))
    with (out_dir / "complexity_unified.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = dict(
        protocol=dict(
            gpu="NVIDIA RTX PRO 6000 Blackwell GPU0, same session post-lock",
            input="30 fixed Q30 windows (5/sequence), 512x640, batch 1",
            warmup=args.warmup, measure=args.measure, repeat=args.repeat,
            precision="FP32/TF32-off deterministic for FP32 paths; locked mixed policy uses its pre-registered autocast scope only",
            timing_scope="CPU input H2D + full policy forward + Y_final clamp + CPU + uint8 + CUDA sync; no disk/scoring",
        ),
        policy_lock_path=str(root / "POLICY_LOCK.json"),
        policy_lock_sha256=sha256(root / "POLICY_LOCK.json"),
        locked_policy=locked_policy, fp32fast_passed=fp32fast_passed,
        validation_summary_sha256=sha256(val_summary_path),
        rows=rows,
        measurement_sources={d["method"]: dict(path=str(out_dir / f"{d['method']}.json"),
                                                sha256=sha256(out_dir / f"{d['method']}.json")) for d in results},
        call_counts=dict(configs=len(results), warmup_calls_per_config=args.warmup,
                         timed_calls_per_config=args.measure * args.repeat,
                         total_window_forwards=len(results) * (args.warmup + args.measure * args.repeat)),
        gpu_seconds=time.time() - t_proc,
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    _atomic_json(out_dir / "complexity_unified.json", summary)
    _atomic_json(root / "COMPLEXITY_STATUS.json", dict(
        output_dir=str(out_dir), summary=str(out_dir / "complexity_unified.json"),
        summary_sha256=sha256(out_dir / "complexity_unified.json"),
        locked_policy=locked_policy, methods=[r["method"] for r in rows],
        total_window_forwards=summary["call_counts"]["total_window_forwards"],
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    print("COMPLEXITY_OK", [(r["method"], round(r["e2e_mean_ms"], 2)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
