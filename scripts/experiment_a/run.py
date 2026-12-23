"""Block-v1 validation only. Launch from the pinned experiment checkout."""

import argparse
import gc
import hashlib
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_assets as assets
import a_metrics as metrics
from a_assets import safe, save, table, sha256
from a_metrics import check
from a_report import report
from inference.mtrc_inference import infer_window
from ipt_experiments import gpu
from ipt_experiments.data import _read_gray as input_image, _to_tensor
from ipt_experiments.evaluation import _ground_truth_blind_mask, _read_gray
from training.train_blockv1 import Trainer_BlockV1

KEYS = ("previous_2", "previous_1", "input_path", "next_1", "next_2")
FROZEN = ("input", "gt", "blind", "Y_Res", "M_b", "B_pred")
PLAN = "1c4739c799c1feac4176bba0cf0c4fe56ea126d478f619f66b90548d88a7ca4b"
MIN_FREE = 73728


def digest(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def ground_truth(row, cache):
    gt = _read_gray(safe(row["gt_path"]))
    check(gt.shape == (512, 640) and gt.dtype == np.uint8, "Wrong GT format")
    mask = _ground_truth_blind_mask(
        safe(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"], *gt.shape, cache
    )
    check(mask.dtype == bool and mask.shape == gt.shape, "Wrong blind mask")
    return gt, mask


def geometry(rows):
    cache = {}
    per_mask = {}
    totals = {s: dict.fromkeys(metrics.REGIONS, 0) for s in ("all", "001", "002")}
    for r in rows:
        _, mask = ground_truth(r, cache)
        key = digest(mask)
        if key not in per_mask:
            per_mask[key] = {k: int(v.sum()) for k, v in metrics.masks_for(mask)[0].items()}
        for s in ("all", r["sequence"]):
            for k, n in per_mask[key].items():
                totals[s][k] += n
    check(totals["all"] == assets.REG_COUNTS, f"Unexpected validation geometry {totals}")
    return totals


@torch.inference_mode()
def one(model, cfg, row, device, cache):
    frames = torch.stack([_to_tensor(input_image(safe(row[k]))) for k in KEYS], dim=1)[None]
    check(frames.shape == (1, 1, 5, 512, 640) and frames.dtype == torch.float32, "Wrong input")
    out = infer_window(model, frames.to(device), "original_fp32", cfg)
    gt, blind = ground_truth(row, cache)
    a = {}
    for key in ("res", "Y_Res", "delta_T", "M_b", "B_pred", "Y_final"):
        t = out[key]
        check(t.shape == (1, 1, *gt.shape) and t.dtype == torch.float32, f"Invalid {key} shape/dtype")
        a[key] = t[0, 0].cpu().numpy()
        check(np.isfinite(a[key]).all(), f"Non-finite {key}")
    for k in ("M_b", "B_pred"):
        check(np.all((a[k] == 0) | (a[k] == 1)), f"Non-binary {k}")
    check(torch.equal(out["res"].clamp(0, 1), out["Y_Res"]), "Spatial Res mismatch")
    fused = (out["Y_Res"] + out["M_b"] * out["delta_T"]).clamp(0, 1)
    check(torch.equal(fused, out["Y_final"]), "paper_fill fusion mismatch")
    # Use the original loss function alone. Trainer.validate would save a checkpoint.
    trc = Trainer_BlockV1._paper_trc_loss(
        SimpleNamespace(config=cfg),
        out["delta_T"],
        out["res"],
        _to_tensor(gt.astype(np.float32) / 255.0)[None].to(device),
        _to_tensor(blind.astype(np.float32))[None].to(device),
    )
    check(math.isfinite(float(trc)), "Non-finite val_L_TRC")
    h = dict(
        input=digest(frames.numpy()),
        gt=digest(gt),
        blind=digest(blind),
        **{k: digest(v) for k, v in a.items()},
    )
    sums, deep = metrics.frame(
        gt, blind, a["Y_Res"], a["Y_final"], a["delta_T"], a["M_b"].astype(bool), a["B_pred"].astype(bool)
    )
    return sums, deep, h, float(trc)


def deep_archive(path, deep, rows, summary):
    np.savez_compressed(path / "deep_pixels.npz", **deep)
    error = np.square(deep["net"].astype(np.float64) * 255 - deep["gt"])
    worst = np.argsort(-error, kind="stable")[: summary["top1_pixels"]]
    if len(worst):
        table(
            path / "worst_1pct.csv",
            [
                dict(
                    rank=j,
                    image=rows[int(deep["frame_index"][i])]["image"],
                    sse=error[i],
                    **{k: v[i].item() for k, v in deep.items()},
                )
                for j, i in enumerate(worst, 1)
            ],
        )
    metrics.eq(math.fsum(error[worst]), summary["top1_sse"], "worst pixels")


def collect(path, label, model, cfg, rows, device, reference):
    samples, parts, hashes, images, tails = [], [], [], [], []
    cache = {}
    for i, row in enumerate(rows):
        sums, deep, h, trc = one(model, cfg, row, device, cache)
        tag = dict(frame_index=i, sequence=row["sequence"], image=row["image"])
        identity = {k: h[k] for k in FROZEN}
        if label == "H0":
            reference.append(identity)
        else:
            check(
                identity == reference[i],
                f"{label} {row['image']} differs from H0 in "
                f"{[k for k in FROZEN if identity[k] != reference[i][k]]}",
            )
        hashes.append(dict(**tag, val_L_TRC=trc, **h))
        samples.append(sums)
        stats = metrics.pooled([sums])
        images.extend(dict(**tag, region=k, **v) for k, v in stats.items())
        tails.append(dict(**tag, **metrics.deep_stats(deep, stats)))
        deep["frame_index"] = np.full(len(deep["gt"]), i, np.int32)
        parts.append(deep)
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"{label} {i + 1}/{len(rows)} {row['image']}", flush=True)
    table(path / "frames.csv", hashes)
    table(path / "per_image_regions.csv", images)
    table(path / "per_image_deep.csv", tails)
    regions, tail, loss = {}, {}, {}
    all_deep = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    for scope in ("all", "001", "002"):
        ids = [i for i, r in enumerate(rows) if scope == "all" or r["sequence"] == scope]
        regions[scope] = metrics.pooled([samples[i] for i in ids])
        valid = np.isin(all_deep["frame_index"], ids)
        tail[scope] = metrics.deep_stats({k: v[valid] for k, v in all_deep.items()}, regions[scope])
        loss[scope] = math.fsum(hashes[i]["val_L_TRC"] for i in ids) / len(ids)
    for k, count in assets.REG_COUNTS.items():
        check(regions["all"][k]["pixels"] == count, f"Wrong {k} pixel count")
    deep_archive(path, all_deep, rows, tail["all"])
    table(
        path / "regions.csv",
        [dict(scope=s, region=k, **v) for s, stats in regions.items() for k, v in stats.items()],
    )
    table(path / "deep.csv", [dict(scope=s, **v) for s, v in tail.items()])
    return dict(regions=regions, deep=tail, val_trc=loss)


def admission(index):
    check(index.isdecimal(), "Use a physical nvidia-smi GPU index")
    device = gpu.resolve("cuda:" + index)
    torch.cuda.set_device(device)
    info = gpu.describe(device)
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", index, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    check(not (set(pids.split()) - {str(os.getpid())}), "GPU already in use. Wait for exclusive access.")
    free = torch.cuda.mem_get_info(device)[0] / 2**20
    check(free >= MIN_FREE, f"Free GPU memory {free:.0f} MiB below {MIN_FREE} MiB")
    return device, dict(**info, free_mib=free)


def evaluate(out, protocol, rows, config, device, preflight):
    audit = protocol["audit"]
    ref = []
    results = {}
    for label, entry in audit["checkpoints"].items():
        print(f"Loading {label} {entry['path']} {entry['sha256']}", flush=True)
        start = time.monotonic()
        if not preflight:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if not preflight:
            check(sha256(safe(audit["stage1"]["path"])) == audit["stage1"]["sha256"], "Changed Stage-1")
            check(sha256(safe(audit["checkpoints"]["H0"]["path"])) == assets.STAGE3_SHA256, "Changed H0")
        check(sha256(config) == protocol["runtime_config_sha256"], "Runtime configuration changed")
        cfg, model = assets.load_checked(config, entry, device, audit["frozen"])
        check(
            preflight or (not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32),
            "TF32 enabled",
        )
        directory = out / label
        directory.mkdir()
        loaded = dict(
            **entry,
            device=str(device),
            strict_tensor_match=True,
            missing=[],
            unexpected=[],
            frozen=audit["frozen"],
            mode="eval",
            fusion="paper_fill",
            precision="original_fp32",
        )
        save(directory / "loaded.json", loaded)
        if not preflight:
            data = collect(directory, label, model, cfg, rows, device, ref)
            for scope, counts in protocol["validation"]["region_counts"].items():
                check(
                    {k: v["pixels"] for k, v in data["regions"][scope].items()} == counts,
                    "Region counts changed",
                )
            check(assets.frozen_hash(model) == audit["frozen"], "Frozen parameters changed during inference")
            data.update(
                epoch=entry["epoch"],
                sha256=entry["sha256"],
                seconds=time.monotonic() - start,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            )
            save(directory / "score.json", data)
            results[label] = data
        del cfg, model
        gc.collect()
    return results


def unchanged(protocol, files):
    audit = protocol["audit"]
    check(assets.code_identity() == protocol["code"], "Source changed during audit")
    for name, sha in audit["evidence_sha256"].items():
        check(sha256(safe(Path(audit["source_dir"]) / name)) == sha, f"Evidence changed {name}")
    if audit["e5"]["included"]:
        check(sha256(safe(audit["e5"]["proof"])) == audit["e5"]["proof_sha256"], "E5 evidence changed")
    for item in [audit["stage1"], *audit["checkpoints"].values()]:
        check(sha256(safe(item["path"])) == item["sha256"], "Checkpoint changed")
    check(assets.val_files(Path(protocol["validation"]["root"])) == files, "Validation files changed")


def seal(out):
    with (out / "SHA256SUMS").open("x") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p != out / "SHA256SUMS":
                f.write(f"{sha256(p)}  {p.relative_to(out)}\n")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=out, check=True)


def execute(args, out):
    code = assets.code_identity()
    root = assets.locate(args.results)
    cfg, snap, files, audit = assets.inventory(root, args.e5, args.e5_proof)
    data = safe(args.data or snap["dataset_root"])
    rows, val = assets.validation(data, files)
    val["region_counts"] = geometry(rows)
    table(out / "validation_manifest.csv", rows)
    save(out / "val_manifest.json", files)
    if not args.preflight:
        check(args.checked is not None, "A successful CPU preflight is required. Use launch.sh.")
        prior = safe(args.checked)
        check(
            prior.parent.parent == out.parent.parent
            and prior.name == "A"
            and not (prior / "FAILED.json").exists(),
            "Unexpected preflight location/state",
        )
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=prior, check=True)
        old = assets.read(prior / "preregistered.json")
        check(
            assets.read(prior / "status.json")["state"] == "preflight_only"
            and old["preflight"]
            and old["code"] == code
            and old["audit"] == audit
            and old["validation"] == val,
            "Different inputs or version since CPU preflight",
        )
    config = out / "audit.cfg"
    cfg["training"]["save_dir"] = str(out / "model_runtime")
    check(not cfg.get("semantic_stage2", "save_dir", fallback=""), "Unexpected save_dir override")
    with config.open("x") as f:
        cfg.write(f)
    device, hardware = (torch.device("cpu"), {"device": "cpu"}) if args.preflight else admission(args.gpu)
    protocol = dict(
        run=out.parent.name,
        preflight=args.preflight,
        code=code,
        hardware=hardware,
        argv=sys.argv,
        plan_sha256=PLAN,
        preflight_path=str(args.checked) if args.checked else None,
        validation=val,
        audit=audit,
        runtime_config_sha256=sha256(config),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=cv2.__version__,
        mode="original_fp32",
        tiling=False,
        batch=1,
        window=[5, 512, 640],
        precision_sse="float64",
        updates=0,
        peak=255,
        reference="E1",
        priority=list(metrics.RULE),
        promotion_db=metrics.RULE,
        sequence_min_db=metrics.SEQUENCE_MIN,
        sequence_metrics=metrics.PRIMARY,
        tail="ceil(n/100) by descending squared error, tie by frame, y, x",
        tie="fewest additional steps",
        centers_per_candidate=len(rows),
    )
    plan = out / "preregistered.json"
    save(plan, protocol)
    plan.chmod(0o444)
    fingerprint = sha256(plan)
    print(f"PREREGISTERED {fingerprint} {list(audit['checkpoints'])} {audit['e5']}", flush=True)
    results = evaluate(out, protocol, rows, config, device, args.preflight)
    unchanged(protocol, files)
    check(
        fingerprint == sha256(plan) and sha256(config) == protocol["runtime_config_sha256"],
        "Protocol changed",
    )
    if not args.preflight:
        decision = metrics.decide(results)
        decision.update(
            selected_sha256=results[decision["selected"]]["sha256"] if decision["selected"] else None,
            reference_sha256=results["E1"]["sha256"],
            preregistered_sha256=fingerprint,
        )
        save(out / "decision.json", decision)
        with (out / "EXPERIMENT_A_AUDIT.md").open("x") as f:
            f.write(report(protocol, results, decision))
    save(
        out / "status.json",
        dict(
            state="preflight_only" if args.preflight else "completed",
            preregistered_sha256=fingerprint,
            forward_count=len(results) * len(rows),
            optimizer_steps=0,
        ),
    )
    seal(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("/root/Qtt/MTRC-IPT-Results"))
    p.add_argument("--data", type=Path, help="byte-identical validation copy if the recorded root moved")
    p.add_argument("--gpu", default="0", help="physical nvidia-smi index")
    p.add_argument("--preflight", action="store_true", help="CPU load and verify only, no forward")
    p.add_argument("--checked", type=Path, help="verified CPU preflight directory")
    p.add_argument("--e5", type=Path)
    p.add_argument("--e5-proof", type=Path, help="pre-existing independent SHA256SUMS")
    args = p.parse_args()
    args.results = safe(args.results)
    check(assets.locate(args.results).is_dir(), "Expected Exp07 run at " + str(assets.locate(args.results)))
    base = args.results / "psnr_study"
    check(safe(base) == base, "Redirected output path")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = base / (("check-" if args.preflight else "audit-") + stamp) / "A"
    out.mkdir(exist_ok=False, parents=True)
    print("OUTPUT", out, flush=True)
    try:
        execute(args, out)
    except BaseException as exc:
        save(out / "FAILED.json", dict(error=repr(exc), usable=False))
        raise
    print("PREFLIGHT_OK" if args.preflight else "AUDIT_OK", out, flush=True)


if __name__ == "__main__":
    main()
