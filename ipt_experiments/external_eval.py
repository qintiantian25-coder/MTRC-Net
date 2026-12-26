"""Unified explicit FP32/TF32-off evaluation of locked external baselines.

All checkpoints/architectures/inputs are unchanged; only explicit deterministic
FP32/TF32-off inference and canonical manifest/metric alignment are applied.
General-only runs are evaluated on General 461 centers; Block-v1 finetuned runs
on Q06/Q12/Q18/Q30 461 centers each.  No new training is performed.
"""

import argparse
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
from ipt_experiments import manifest, provenance
from ipt_experiments.evaluation import (
    _ground_truth_blind_mask, _psnr_from_sse, _read_gray, write_csv,
)
from ipt_experiments.general_aux_metrics import general_row, general_summary
from ipt_experiments.models import build_model, build_wbtsn_stage2, image_output
from ipt_experiments.paired_outputs import masks_for, region_sums
from ipt_experiments.phase4_data import GENERAL, Frames
from ipt_experiments.training import _load_checkpoint, _model_state, _atomic_json, sha256

BLOCK = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1")
PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
MANIFEST_ROOT = Path("/root/Qtt/MTRC-IPT-Results/manifests")
QSPECS = {
    "Q06": dict(file=MANIFEST_ROOT / "Q06/61d9b67b7614d8d8d92c8f4ed841888c72e9b9a74df084b08ef765c026b521a4.csv",
                digest="61d9b67b7614d8d8d92c8f4ed841888c72e9b9a74df084b08ef765c026b521a4",
                file_sha="937ebbba1ee71b5194bd458bdf995baa0cc1a04b64e14057b963f714fd390494"),
    "Q12": dict(file=MANIFEST_ROOT / "Q12/b320a9a9545fba75fe0b88848c748d211dc6858556da35d6aaeb7b4d267183e4.csv",
                digest="b320a9a9545fba75fe0b88848c748d211dc6858556da35d6aaeb7b4d267183e4",
                file_sha="3b927759eafd7fad4812947394a6ec0e29315bc79a3f917010bf1a896f8e5aa3"),
    "Q18": dict(file=MANIFEST_ROOT / "Q18/fbdc633c2b1ccea90b890e83a49cd7cc11b41cbbe1ec2b2a26226b530320f9ac.csv",
                digest="fbdc633c2b1ccea90b890e83a49cd7cc11b41cbbe1ec2b2a26226b530320f9ac",
                file_sha="3dd542cb9565b8a0945660baad2dd45c2ceeb8cbf66644d7b82a258a64d9a10c"),
    "Q30": dict(file=MANIFEST_ROOT / "Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv",
                digest="40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c",
                file_sha="5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72"),
}
GENERAL_MANIFEST = MANIFEST_ROOT / "general/9eead46b7d37a17c9c791244925491cba38638a7f4b780be83fb9c36caca0e1c.csv"
GENERAL_IDS_SHA = "b89ce89edbc6e47a64a863b9e8743ae3c159bd2488e29aa7a2b3168584d1354e"
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6",
           "depth_ge6", "boundary", "non_blind")
RUNS = Path("/root/Qtt/MTRC-IPT-Results/runs")
SPECS = {
    "bpcnet_general": dict(
        run=RUNS / "bpcnet/general/default/ipt-20261221-200043",
        model="bpcnet", kind="general_only", target="general",
        label="BPCNet Exp01 (General-only)",
    ),
    "wbtsn_general": dict(
        run=RUNS / "wbtsn/general/default/ipt-20261221-200043",
        model="wbtsn", kind="general_only", target="general",
        label="WBTSN Exp02 (General-only)",
    ),
    "edvr_general": dict(
        run=RUNS / "edvr/general/standard/ipt-20261221-200043",
        model="edvr", kind="general_only", target="general",
        label="EDVR Exp03 (General-only)",
    ),
    "basicvsrpp_general": dict(
        run=RUNS / "exp09_basicvsrpp_balanced/basicvsrpp/general/standard/ipt-phase2-20261222T041033Z-6cf760e",
        model="basicvsrpp", kind="general_only", target="general",
        label="BasicVSR++ Exp09 (General-only, balanced)",
    ),
    "bpcnet_block": dict(
        run=RUNS / "exp11_bpcnet_block/bpcnet/block_v1/default/ipt-phase3-20261223T043959Z-12a4f64",
        model="bpcnet", kind="block_finetuned", target="Q06,Q12,Q18,Q30",
        label="BPCNet Exp11 (Block-finetuned)",
    ),
    "wbtsn_block": dict(
        run=RUNS / "exp12_wbtsn_block/wbtsn/block_v1/default/ipt-phase3-20261223T043959Z-12a4f64",
        model="wbtsn", kind="block_finetuned", target="Q06,Q12,Q18,Q30",
        label="WBTSN Exp12 (Block-finetuned)",
    ),
    "edvr_block": dict(
        run=RUNS / "exp13_edvr_block/edvr/block_v1/standard/ipt-phase3-20261223T043959Z-12a4f64",
        model="edvr", kind="block_finetuned", target="Q06,Q12,Q18,Q30",
        label="EDVR Exp13 (Block-finetuned)",
    ),
    "basicvsrpp_block": dict(
        run=RUNS / "exp14_basicvsrpp_block/basicvsrpp/block_v1/standard/ipt-phase3-20261223T043959Z-12a4f64",
        model="basicvsrpp", kind="block_finetuned", target="Q06,Q12,Q18,Q30",
        label="BasicVSR++ Exp14 (Block-finetuned)",
    ),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def precision_state():
    return dict(
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    )


def load_manifest(target):
    if target == "general":
        require(sha256(GENERAL_MANIFEST) == "82dff3d81174b0267e595d4d058e7511b3e229dae3880b3e81bb1f571a6e1111",
                "General canonical manifest changed")
        rows = list(csv.DictReader(GENERAL_MANIFEST.open(encoding="utf-8")))
        built = manifest.build(
            GENERAL / "test_blur", GENERAL / "test_sharp", GENERAL / "test_mask", "general", 461)
        require(rows == built, "General manifest build mismatch")
        require(len(rows) == 461 and manifest.digest(manifest.ids(rows)) == GENERAL_IDS_SHA,
                "General manifest IDs mismatch")
        return rows
    spec = QSPECS[target]
    require(sha256(spec["file"]) == spec["file_sha"], f"Manifest changed {target}")
    rows = list(csv.DictReader(spec["file"].open(encoding="utf-8")))
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    require(len(rows) == 461 and digest == spec["digest"], f"Manifest digest mismatch {target}")
    built = manifest.build(
        BLOCK / f"test_severity/{target}/test_blur", BLOCK / "test_sharp",
        BLOCK / f"test_severity/{target}/test_mask", target, 461)
    require(built == rows, f"Built manifest differs {target}")
    return rows


def checkpoint_info(run_dir, model_name):
    snap = json.loads((run_dir / "config_snapshot.json").read_text())
    exp = snap["experiment"]
    require(exp["model"] == model_name, "Model family mismatch")
    if model_name == "wbtsn":
        paths = [run_dir / "stage1/best.pt", run_dir / "stage2/best.pt"]
        selected = []
        for stage, p in zip(("stage1", "stage2"), paths):
            sel = json.loads((run_dir / stage / "selection.json").read_text())
            require(sel["selected"]["file"].startswith("best"), "Unexpected WBTSN selection file")
            selected.append(sel["selected"])
        hashes = [sha256(p) for p in paths]
        require(hashes == [s["sha256"] for s in selected], f"WBTSN checkpoint hash mismatch: {run_dir}")
        return snap, exp, paths, selected, hashes
    path = run_dir / "best.pt"
    sel = json.loads((run_dir / "selection.json").read_text())
    chosen = sel["selected"]
    h = sha256(path)
    require(h == chosen["sha256"], f"Checkpoint hash mismatch: {path}")
    return snap, exp, [path], [chosen], [h]


def load_external_model(run_dir, model_name, device):
    snap, exp, paths, selected, hashes = checkpoint_info(run_dir, model_name)
    cpu = torch.device("cpu")
    build_exp = dict(exp)
    if model_name == "basicvsrpp":
        # Full fine-tuned state (including SPyNet) is loaded from the locked checkpoint;
        # avoid re-reading the cached official file just for initialization.
        build_exp["spynet_pretrained"] = None
    model = build_model(model_name, build_exp, 5)
    if model_name == "wbtsn":
        model.load_state_dict(_model_state(_load_checkpoint(paths[0], cpu)))
        generator, _ = build_wbtsn_stage2(exp)
        generator.load_state_dict(_load_checkpoint(paths[1], cpu)["generator_state_dict"])
        generator.to(device).eval()
        model = model.to(device).eval()

        def forward(inputs):
            base = image_output(model(inputs))
            corrected = base + generator(base, inputs)
            return corrected

        params = {
            "stage1": sum(p.numel() for p in model.parameters()),
            "generator": sum(p.numel() for p in generator.parameters()),
        }
        return forward, model, generator, params, snap, exp, paths, selected, hashes
    model.load_state_dict(_model_state(_load_checkpoint(paths[0], cpu)))
    model = model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    return (lambda inputs: image_output(model(inputs))), model, None, params, snap, exp, paths, selected, hashes


def evaluate_spec(name, spec, out_root, device):
    require(name in SPECS, f"Unknown spec {name}")
    run_dir = spec["run"]
    model_name = spec["model"]
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    det = set_global_determinism(1234)
    st = precision_state()
    require(not st["cudnn_allow_tf32"] and not st["matmul_allow_tf32"]
            and st["float32_matmul_precision"] == "highest" and st["deterministic_algorithms"],
            "External evaluation requires explicit TF32-off/deterministic FP32")
    forward, model, generator, params, snap, exp, paths, selected, hashes = load_external_model(
        run_dir, model_name, device)
    require(snap.get("verification_only") is False, "External run must be a formal run")
    require((snap.get("training_dataset") == "block_v1") == (spec["kind"] == "block_finetuned")
            and (snap.get("training_dataset") == "general") == (spec["kind"] == "general_only"),
            "External training dataset / adaptation kind mismatch")
    temporal = model_name in ("edvr", "basicvsrpp")
    targets = [spec["target"]] if spec["target"] == "general" else spec["target"].split(",")
    result = dict(
        spec=name, label=spec["label"], kind=spec["kind"], model=model_name,
        run_dir=str(run_dir),
        checkpoint_files=[str(p) for p in paths],
        checkpoint_sha256=hashes,
        selection=selected,
        config_snapshot_sha256=sha256(run_dir / "config_snapshot.json"),
        workspace=str(provenance.WORKSPACE_ROOT),
        revision=provenance.revision(),
        params=params,
        precision=dict(inference="FP32, TF32-off, deterministic, batch 1, 512x640 full frame", tf32=st),
        determinism=det,
        targets={},
    )
    for target in targets:
        rows = load_manifest(target)
        frames = Frames(rows)
        cache = {}
        target_dir = out_root / name / target
        target_dir.mkdir(parents=True, exist_ok=True)
        float_dir = target_dir / "float"
        pred_dir = target_dir / "predictions"
        hash_rows = []
        times = []
        if target == "general":
            recs = []
            pdata = {}
            for i, row in enumerate(rows):
                x5, _, _, got = frames[i]
                require(got == row["image"], "Frame order mismatch")
                if temporal:
                    # Frames x5 is [C=1,T=5,H,W]; adapter expects [N,T,C,H,W].
                    inp = x5.permute(1, 0, 2, 3).unsqueeze(0).to(device)
                else:
                    # x5 is [C=1,T=5,H,W]; center -> [N,C,H,W].
                    inp = x5[0, 2].unsqueeze(0).unsqueeze(0).to(device)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        out = forward(inp)
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)
                require(out.ndim == 4 and tuple(out.shape) == (1, 1, 512, 640)
                        and torch.isfinite(out).all(), f"Bad output {name}/{target}/{row['image']}")
                raw = out[0, 0].float().clamp(0, 1).cpu().numpy().astype(np.float32)
                gt = _read_gray(Path(row["gt_path"]))
                blind = _ground_truth_blind_mask(
                    Path(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"],
                    *gt.shape, cache)
                rec = general_row(row["image"], raw, gt, blind)
                recs.append(rec)
                pdata[row["image"]] = dict(
                    psnr=rec["psnr"], ssim=rec["ssim"], blind_psnr=rec["blind_psnr"],
                    blind_mae=rec["blind_mae"], blind_rmse=rec["blind_rmse"])
                fp = float_dir / (row["image"] + ".npy")
                fp.parent.mkdir(parents=True, exist_ok=True)
                with fp.open("xb") as stream:
                    np.save(stream, np.ascontiguousarray(raw), allow_pickle=False)
                png = pred_dir / row["image"]
                png.parent.mkdir(parents=True, exist_ok=True)
                require(cv2.imwrite(str(png), np.rint(raw * 255).astype(np.uint8)), "PNG write failed")
                hash_rows.append(dict(image=row["image"], float_sha256=sha256(fp), png_sha256=sha256(png)))
                if i % 50 == 0 or i + 1 == len(rows):
                    print(f"[{name}] {target} {i+1}/{len(rows)} ms={1000*times[-1]:.1f}", flush=True)
            summary_rows = general_summary(recs)
            write_csv(target_dir / "per_image_metrics.csv", recs)
            write_csv(target_dir / "per_sequence_metrics.csv", summary_rows)
            write_csv(target_dir / "prediction_hashes.csv", hash_rows)
            avg = summary_rows[-1]
            values = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                      for k, v in avg.items() if k not in ("sequence", "images")}
            values["images"] = int(avg["images"])
            summary = dict(
                **{k: result[k] for k in ("spec", "label", "kind", "model", "run_dir",
                                         "checkpoint_files", "checkpoint_sha256", "selection",
                                         "config_snapshot_sha256", "workspace", "revision",
                                         "params", "precision")},
                target=target, manifest=str(GENERAL_MANIFEST),
                manifest_sha256=sha256(GENERAL_MANIFEST), ids_sha256=GENERAL_IDS_SHA,
                values=values,
                protocol="uint8 predictions: per-image mean PSNR/SSIM, pooled blind MAE/RMSE/PSNR/OR@5/10/20",
                seconds=sum(times), ms_per_frame=1000.0 * sum(times) / len(times),
                files={f: sha256(target_dir / f) for f in
                       ("per_image_metrics.csv", "per_sequence_metrics.csv", "prediction_hashes.csv")},
            )
            _atomic_json(target_dir / "summary.json", summary)
            result["targets"][target] = summary
        else:
            per_image_long = []
            per_image_summary = []
            per_seq = defaultdict(lambda: {r: [0, 0.0] for r in REGIONS})
            pooled = {r: [0, 0.0] for r in REGIONS}
            for i, row in enumerate(rows):
                x5, _, _, got = frames[i]
                require(got == row["image"], "Frame order mismatch")
                if temporal:
                    inp = x5.permute(1, 0, 2, 3).unsqueeze(0).to(device)
                else:
                    inp = x5[0, 2].unsqueeze(0).unsqueeze(0).to(device)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        out = forward(inp)
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)
                require(out.ndim == 4 and tuple(out.shape) == (1, 1, 512, 640)
                        and torch.isfinite(out).all(), f"Bad output {name}/{target}/{row['image']}")
                raw = out[0, 0].float().clamp(0, 1).cpu().numpy().astype(np.float32)
                gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
                blind = _ground_truth_blind_mask(
                    Path(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"],
                    *gt.shape, cache)
                masks, _ = masks_for(blind)
                err = raw.astype(np.float64) * 255.0 - gt
                err2 = np.square(err, dtype=np.float64)
                row_psnr = {}
                for reg in REGIONS:
                    m = masks[reg]
                    n = int(m.sum())
                    sse = float(err2[m].sum(dtype=np.float64)) if n else 0.0
                    ps = _psnr_from_sse(sse, n) if n else None
                    per_image_long.append(dict(
                        arm=name, severity=target, image=row["image"], sequence=row["sequence"],
                        region=reg, pixels=n, sse=sse, psnr=ps))
                    per_seq[row["sequence"]][reg][0] += n
                    per_seq[row["sequence"]][reg][1] += sse
                    pooled[reg][0] += n
                    pooled[reg][1] += sse
                    if n:
                        row_psnr[reg] = ps
                per_image_summary.append(dict(
                    arm=name, severity=target, image=row["image"], sequence=row["sequence"],
                    full_psnr=row_psnr.get("full"), blind_psnr=row_psnr.get("blind"),
                    interior_psnr=row_psnr.get("interior"),
                    depth_2_4_psnr=row_psnr.get("depth_2_4"),
                    depth_4_6_psnr=row_psnr.get("depth_4_6"),
                    depth_ge6_psnr=row_psnr.get("depth_ge6"),
                    boundary_psnr=row_psnr.get("boundary"),
                    non_blind_psnr=row_psnr.get("non_blind")))
                fp = float_dir / (row["image"] + ".npy")
                fp.parent.mkdir(parents=True, exist_ok=True)
                with fp.open("xb") as stream:
                    np.save(stream, np.ascontiguousarray(raw), allow_pickle=False)
                png = pred_dir / row["image"]
                png.parent.mkdir(parents=True, exist_ok=True)
                require(cv2.imwrite(str(png), np.rint(raw * 255).astype(np.uint8)), "PNG write failed")
                hash_rows.append(dict(image=row["image"], float_sha256=sha256(fp), png_sha256=sha256(png)))
                if i % 50 == 0 or i + 1 == len(rows):
                    print(f"[{name}] {target} {i+1}/{len(rows)} ms={1000*times[-1]:.1f}", flush=True)
            write_csv(target_dir / "per_image_metrics.csv", per_image_long)
            write_csv(target_dir / "per_image_summary.csv", per_image_summary)
            pooled_rows = []
            for reg in REGIONS:
                n, sse = pooled[reg]
                pooled_rows.append(dict(
                    arm=name, severity=target, region=reg, pixels=n, sse=sse,
                    mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
            write_csv(target_dir / "pooled_metrics.csv", pooled_rows)
            seq_rows = []
            for seq in sorted(per_seq):
                for reg in REGIONS:
                    n, sse = per_seq[seq][reg]
                    seq_rows.append(dict(
                        arm=name, severity=target, sequence=seq, region=reg, pixels=n, sse=sse,
                        mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
            write_csv(target_dir / "per_sequence_metrics.csv", seq_rows)
            write_csv(target_dir / "prediction_hashes.csv", hash_rows)
            summary = dict(
                **{k: result[k] for k in ("spec", "label", "kind", "model", "run_dir",
                                         "checkpoint_files", "checkpoint_sha256", "selection",
                                         "config_snapshot_sha256", "workspace", "revision",
                                         "params", "precision")},
                target=target, manifest=str(QSPECS[target]["file"]),
                manifest_sha256=QSPECS[target]["file_sha"],
                manifest_digest=QSPECS[target]["digest"],
                centers=461, sequences=6,
                protocol="float32 prediction * 255 vs uint8 GT; float64 SSE; pooled PSNR; 8 regions",
                pooled={r["region"]: r for r in pooled_rows},
                seconds=sum(times), ms_per_frame=1000.0 * sum(times) / len(times),
                files={f: sha256(target_dir / f) for f in
                       ("pooled_metrics.csv", "per_sequence_metrics.csv",
                        "per_image_metrics.csv", "per_image_summary.csv", "prediction_hashes.csv")},
            )
            _atomic_json(target_dir / "summary.json", summary)
            result["targets"][target] = summary
        gc.collect(); torch.cuda.empty_cache()
    _atomic_json(out_root / name / "summary.json", result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", default="all")
    ap.add_argument("--out-root", type=Path, default=PF / "external_eval")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args(argv)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    names = list(SPECS) if args.spec == "all" else args.spec.split(",")
    for name in names:
        require(name in SPECS, f"Unknown spec {name}")
        print("EVAL_START", name, flush=True)
        r = evaluate_spec(name, SPECS[name], args.out_root, device)
        for t, s in r["targets"].items():
            if t == "general":
                print("EVAL_DONE", name, t, s["values"]["psnr"], s["values"]["blind_psnr"], flush=True)
            else:
                print("EVAL_DONE", name, t, s["pooled"]["full"]["psnr"], flush=True)
    print("EXTERNAL_EVAL_OK", flush=True)


if __name__ == "__main__":
    main()
