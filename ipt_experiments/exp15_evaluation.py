"""Paired, post-selection FP32 evaluation. No training entry points."""

import csv
import gc
import hashlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from inference.mtrc_inference import infer_window
from . import gpu, manifest
from .evaluation import _read_gray, write_csv
from .exp15 import (
    BASE,
    BEST,
    SOFT,
    STAGE3_SHA256,
    parser,
    check_frozen,
    identity,
    load,
    read,
    require,
    split_rows,
)
from .exp15_diagnostics import Diagnostics
from .paired_outputs import masks_for, pool, region_sums
from .phase4_data import Frames
from .training import _atomic_json, sha256

PROTOCOL = "original_fp32, no tiling, float64 SSE, pooled PSNR"
REGIONS = ("interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary")


def check_archive(folder, rows, proof, target):
    paired = read(folder / "paired.json")
    summary = folder / "full" / "summary.json"
    require(paired["summaries"]["full"] == sha256(summary), "Modified archive summary")
    meta = read(summary)
    listing = summary.parent / "manifest.csv"
    with listing.open() as f:
        require(
            rows == list(csv.DictReader(f)) and sha256(listing) == meta["manifest_sha256"],
            "Different test manifest",
        )
    require(
        meta["protocol"] == PROTOCOL
        and meta["severity"] == target
        and meta["images"] == 461
        and meta["split"] == "test"
        and meta["test_dataset"] == "block_v1"
        and meta["ids_sha256"] == paired["ids_sha256"] == manifest.digest(manifest.ids(rows))
        and meta["checkpoint_sha256"] == paired["checkpoint_sha256"] == proof["selection"]["sha256"]
        and meta["init_sha256"] == proof["init_sha256"]
        and not meta["verification_only"],
        "Incompatible archived Exp07 evaluation",
    )
    return dict(
        path=str(folder), paired_sha256=sha256(folder / "paired.json"), summary_sha256=sha256(summary)
    )


def targets(block, proof, smoke):
    groups = {"val": split_rows(block, "val", 1 if smoke else 316)}
    references = {}
    for target in manifest.SEVERITIES:
        if smoke:
            groups[target] = [dict(r, severity=target) for r in groups["val"]]
            continue
        base = block / "test_severity" / target
        rows = manifest.build(base / "test_blur", block / "test_sharp", base / "test_mask", target, 461)
        require(
            len(set(manifest.ids(rows))) == 461 and len({r["sequence"] for r in rows}) == 6,
            "Invalid test IDs",
        )
        if target != "Q06":
            require(manifest.ids(rows) == manifest.ids(groups["Q06"]), "Different severity IDs")
        # Match the archived evaluation before computing any formal gains.
        run = Path(proof["exp07"])
        results = run.parents[5]
        folder = results / "evaluation" / run.relative_to(results / "runs") / "block_v1" / target
        matches = list(folder.glob(f"best-*/test/{manifest.digest(rows)[:16]}/paired.json"))
        require(len(matches) == 1, f"Expected one original Exp07 evaluation in {folder}")
        references[target] = check_archive(matches[0].parent, rows, proof, target)
        groups[target] = rows
    return groups, references


def save_array(folder, name, values):
    path = folder / (name + ".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    return sha256(path)


def score_rows(samples, **labels):
    pooled = {key: pool(data, **labels) for key, data in samples.items()}
    for i, base in enumerate(pooled["spatial_res"]):
        row = dict(**labels, region=base["region"], pixels=base["pixels"])
        for key, data in pooled.items():
            other = data[i]
            require((other["region"], other["pixels"]) == (base["region"], base["pixels"]), "Unpaired pixels")
            row[key + "_sse"] = other["sse"]
            row[key + "_psnr"] = other["psnr"]
        for a, b in (("exp07", "spatial_res"), ("exp15", "spatial_res"), ("exp15", "exp07")):
            key = a + "_vs_" + b
            row[key + "_gain_db"] = row[a + "_psnr"] - row[b + "_psnr"] if base["pixels"] else None
            row[key + "_sse_reduction"] = row[b + "_sse"] - row[a + "_sse"]
        yield row


@torch.inference_mode()
def predict(source, init, rows, out, device, mode, small):
    cfg_path, path, digest = source
    cfg, model = load(cfg_path, path, digest, mode)
    if mode == SOFT or digest != init["h0"]:
        check_frozen(cfg_path.parent, init["identity"], model)
    else:
        require(identity(model) == init["identity"], "Wrong smoke baseline")
    before = identity(model)
    model.to(device)
    rn = model.restoration_network
    soft = mode == SOFT
    tag = "exp15" if soft else "exp07"
    frames = Frames(rows)
    diagnostics = Diagnostics()
    size = (96, 96) if small else (512, 640)
    # Same warm-up on both models. Timers only surround infer_window.
    warm = frames[0][0].unsqueeze(0).to(device)
    require(warm.shape[-2:] == size, "Wrong inference resolution")
    infer_window(model, warm, "original_fp32", cfg)
    zero = rn.trcm_head(warm.new_zeros((1, 72, *size)))
    zero_stats = dict(
        mean_abs=float(zero.abs().mean()), max_abs=float(zero.abs().max()), nonzero=int(zero.count_nonzero())
    )
    del zero, warm
    rn.trcm_module.capture_reliability = soft
    timing = []
    checksums = {}
    measured = out / tag
    baseline_hashes = read(out / "exp07/prediction_hashes.json") if soft else {}
    measured.mkdir()
    peaks = gpu.Peaks(measured, device)
    stats = defaultdict(list)
    for index, row in enumerate(rows):
        x, _, mask, name = frames[index]
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        pair = hashlib.sha256(x.numpy().tobytes())
        pair.update(mask.numpy().tobytes())
        pair.update(gt.tobytes())
        if soft:
            require(pair.hexdigest() == baseline_hashes[name]["window_gt_mask"], "Unpaired input, GT or mask")
        x = x.unsqueeze(0).to(device)
        require(x.shape == (1, 1, 5, *size) and x.dtype == torch.float32, "Expected five original frames")
        torch.cuda.synchronize(device)
        # Exclude GT scoring and all I/O from timing and memory peaks.
        with peaks.measure("inference"):
            start = time.perf_counter()
            result = infer_window(model, x, "original_fp32", cfg)
            torch.cuda.synchronize(device)
            timing.append(time.perf_counter() - start)
        require(
            torch.equal(result["Y_Res"], result["res"].clamp(0, 1))
            and torch.equal(
                result["Y_final"], (result["Y_Res"] + result["M_b"] * result["delta_T"]).clamp(0, 1)
            ),
            "Incorrect paper_fill outputs",
        )
        y, spatial, delta = (result[k][0, 0].cpu().numpy() for k in ("Y_final", "Y_Res", "delta_T"))
        for arr in (y, spatial):
            require(
                arr.dtype == np.float32
                and arr.shape == size
                and np.isfinite(arr).all()
                and 0 <= arr.min() <= arr.max() <= 1,
                "Invalid prediction",
            )
        checksums[name] = {
            "output": save_array(measured / "float", name, y),
            "window_gt_mask": pair.hexdigest(),
        }
        spatial_path = out / "spatial_res" / (name + ".npy")
        if soft:
            require(np.array_equal(np.load(spatial_path, allow_pickle=False), spatial), "Spatial mismatch")
        else:
            checksums[name]["spatial_res"] = save_array(out / "spatial_res", name, spatial)
        masks, parts = masks_for(mask[0].numpy())
        final = y.astype(np.float64) * 255
        sp = spatial.astype(np.float64) * 255
        stats[tag].append(region_sums(final, gt, masks, parts))
        if soft:
            trace = rn.trcm_module.last.pop("reliability")
            diagnostics.add(row, trace, delta, masks, gt, sp, final)
            del trace
        else:
            stats["spatial_res"].append(region_sums(sp, gt, masks, parts))
        del result, x
    require(identity(model) == before, "Inference mutated weights or buffers")
    _atomic_json(measured / "prediction_hashes.json", checksums)
    write_csv(
        measured / "times.csv",
        [dict(image=row["image"], seconds=t) for row, t in zip(rows, timing, strict=True)],
    )
    cost = dict(
        method=tag,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frames=len(rows),
        seconds=sum(timing),
        ms_per_frame=1e3 * sum(timing) / len(rows),
        **read(measured / "gpu.json")["inference"],
    )
    _atomic_json(
        measured / "source.json",
        dict(
            config=str(cfg_path),
            weights=str(path),
            checkpoint_sha256=digest,
            mode=mode,
            identity=before,
            zero_input_head=zero_stats,
            protocol=PROTOCOL,
            manifest_sha256=manifest.digest(rows),
        ),
    )
    if soft:
        diagnostics.save(out)
    return stats, cost


def summarize(out, target, rows, stats):
    images = []
    sequences = []
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["sequence"]].append(i)
        images.extend(
            score_rows(
                {k: [v[i]] for k, v in stats.items()},
                severity=target,
                sequence=row["sequence"],
                image=row["image"],
            )
        )
    for seq, idx in groups.items():
        sequences.extend(
            score_rows({k: [v[i] for i in idx] for k, v in stats.items()}, severity=target, sequence=seq)
        )
    pooled = list(score_rows(stats, severity=target))
    for granularity, records in (("per_image", images), ("per_sequence", sequences), ("pooled", pooled)):
        write_csv(out / (granularity + ".csv"), records)
    return pooled


def tables(out, pooled, smoke):
    require(set(pooled) == {"val", *manifest.SEVERITIES}, "Missing targets")
    test = [r for t in manifest.SEVERITIES for r in pooled[t]]
    ii = [r for r in test if r["region"] == "full"]
    iv = [r for r in pooled["Q30"] if r["region"] in REGIONS]
    require(len(ii) == 4 and len(iv) == 5, "Incomplete Table II/IV")
    write_csv(out / "Table_II.csv", ii)
    write_csv(out / "Table_IV.csv", iv)
    write_csv(out / "all_regions.csv", test)
    lines = [
        "# Exp15 候选可靠性诊断",
        "",
        "**仅软件短测。四档重复同一验证窗口，Exp07 列是几何对照，禁止引用。**"
        if smoke
        else "Exp07 与 Exp15 均使用各自验证最佳权重。在相同输入上重新前向，增益来自未舍入的 pooled PSNR。",
        "",
        "## 区域结果",
        "",
        "|集合|区域|Spatial Res|Exp07|Exp15|Exp15 − Exp07 (dB)|",
        "|---|---|---|---|---|---|",
    ]
    for r in pooled["val"] + test:
        lines.append(
            "|"
            + "|".join(
                str(r[k]) if r[k] is not None else "—"
                for k in (
                    "severity",
                    "region",
                    "spatial_res_psnr",
                    "exp07_psnr",
                    "exp15_psnr",
                    "exp15_vs_exp07_gain_db",
                )
            )
            + "|"
        )
    lines += [
        "",
        "## 邻帧检测与候选",
        "",
        "P 和 R 在 V=1 时统计。无可靠候选指没有 R>0.5 的槽位。检测以源概率 ≥0.5 判盲。各目录 diagnostics.json 含直方图和分位点下界，count_vs_gain.csv 含分组 SSE。",
        "",
        "|集合|几何有效率|P 均值|R 均值|无可靠候选|全部 R=0|全零位置平均绝对 ΔT|盲区平均绝对 ΔT|正常区平均绝对 ΔT|Precision|Recall|IoU|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in pooled:
        d = read(out / t / "diagnostics.json")
        det = d["ibpd"]["all"]
        lines.append(
            "|"
            + "|".join(
                str(v) if v is not None else "—"
                for v in (
                    t,
                    d["geometric_valid_ratio"],
                    d["distributions"]["P_valid"]["mean"],
                    d["distributions"]["R_valid"]["mean"],
                    d["no_reliable_ratio"],
                    d["all_zero_ratio"],
                    d["all_zero_mean_abs_delta"],
                    d["mean_abs_delta"]["blind"],
                    d["mean_abs_delta"]["non_blind"],
                    det["precision"],
                    det["recall"],
                    det["iou"],
                )
            )
            + "|"
        )
    lines += [
        "",
        "零可靠性只约束本像素输入。卷积偏置以及邻域感受野都可能产生非零输出。各模型 source.json 另存整幅零输入的预测头响应。空区域指标留空。",
    ]
    (out / "EXP15_DIAGNOSTICS.md").write_text("\n".join(lines) + "\n")


def evaluate(root, out, block, proof, selected, device, smoke=None):
    snapshot = read(root / "config_snapshot.json")
    require(
        snapshot["smoke"] == smoke
        and snapshot["archive"] == proof
        and snapshot["verification_only"] == bool(smoke)
        and (smoke or proof),
        "Invalid evaluation source",
    )
    groups, references = targets(block, proof, smoke)
    out.mkdir(parents=True, exist_ok=False)
    cfg = root / "inference.cfg"
    h0 = Path(parser(cfg)["training"]["resume_from"])
    if proof:
        ref = Path(proof["exp07"])
        baseline = (ref / "inference.cfg", ref / "model_stage2" / BEST, proof["selection"]["sha256"])
        frozen = proof["initial"]
    else:
        require(smoke == "local", "Missing Exp07 provenance")
        base = out / "geometry.cfg"
        base.write_text(cfg.read_text().split("[exp15]")[0])
        baseline = (base, h0, STAGE3_SHA256)
        frozen = identity(load(*baseline, BASE)[1])
    init = dict(identity=frozen, h0=STAGE3_SHA256)
    sources = {BASE: baseline, SOFT: (cfg, root / "model_stage2" / BEST, selected["sha256"])}
    pooled = {}
    costs = []
    for target, rows in groups.items():
        folder = out / target
        folder.mkdir()
        write_csv(folder / "manifest.csv", rows)
        stats = {}
        for mode, source in sources.items():
            gc.collect()
            torch.cuda.empty_cache()
            part, cost = predict(source, init, rows, folder, device, mode, smoke == "local")
            stats.update(part)
            costs.append(dict(severity=target, **cost))
        require(
            costs[-2]["parameters"] == costs[-1]["parameters"]
            and costs[-2]["trainable"] == costs[-1]["trainable"],
            "Parameter counts changed",
        )
        pooled[target] = summarize(folder, target, rows, stats)
    write_csv(out / "costs.csv", costs)
    tables(out, pooled, smoke)
    _atomic_json(
        out / "completed.json",
        dict(
            protocol=PROTOCOL,
            training=snapshot,
            verification_only=bool(smoke),
            selection=selected,
            archive_evaluations=references,
            ids={k: manifest.digest(manifest.ids(v)) for k, v in groups.items()},
            report_sha256={
                str(p.relative_to(out)): sha256(p)
                for p in out.rglob("*")
                if p.is_file() and p.suffix != ".npy"
            },
        ),
    )
