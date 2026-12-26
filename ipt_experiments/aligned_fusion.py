"""Aligned Mean / Aligned Median inference baselines on the final AUX-Q motion field.

Probe replaces only the TRC head and does not compute the neighbour-frame IBPD
reliability branch (not an input of conventional fusion).  Candidate/validity
definitions reproduce the historical EXP-01 implementation; alpha is selected
on the 316 Block-v1 validation centers and frozen before the single Q30 461
inference.  No training or weight modification.
"""

import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from common.determinism import set_global_determinism
from ipt_experiments import exp16_aux as e16, manifest
from ipt_experiments.evaluation import _ground_truth_blind_mask, _psnr_from_sse, _read_gray, write_csv
from ipt_experiments.models import image_output  # noqa: F401
from ipt_experiments.paired_outputs import masks_for, region_sums
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256
from models.model import backwarp, backwarp_valid_mask
from models.stage3_base import CH_DELTA
from models.stage3_trcm import unfold_taps
from training.train_blockv1 import _np_block_gate

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
BLOCK = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1")
OLD_RUN = Path("/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q")
AUX_SHA = "10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a"
EXPERIMENTS_CONFIG = Path(__file__).parent / "config" / "experiments.toml"
VAL_MANIFEST = Path(
    "/root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val/manifest.csv")
VAL_MANIFEST_SHA = "2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612"
Q30_MANIFEST = Path(
    "/root/Qtt/MTRC-IPT-Results/manifests/Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv")
Q30_MANIFEST_SHA = "5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72"
Q30_MANIFEST_DIGEST = "40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c"
ARCHIVE_SPATIAL = Path(
    "/root/Qtt/MTRC-IPT-Results/evaluation/exp07_trcm_full/trcm/block_v1/full/"
    "ipt-phase2-20261222T041033Z-6cf760e/block_v1/Q30/best-be021b9617cf0641/test/40a0e60d6c750574/spatial_res/float")
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6",
           "depth_ge6", "boundary", "non_blind")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


class ProbeTRCM(torch.nn.Module):
    def __init__(self, trcm):
        super().__init__()
        self.trcm = trcm
        self.captured = {}

    def forward(self, warped_X, KR):
        t = self.trcm
        fx = t._fx
        if fx is None:
            raise RuntimeError("ProbeTRCM: f_conv3 hook did not set _fx")
        T = t.num_seq
        c_base = torch.sigmoid(fx[:, 2:3])
        delta = torch.exp(fx[:, CH_DELTA:CH_DELTA + 1])
        log_q = -F.softplus(fx[:, 4:5])
        warped_corr = warped_X * delta
        x_raw = warped_X / c_base.clamp_min(1e-6)
        v45 = unfold_taps(warped_corr, t.ks)
        idx = t._nei_t.to(v45.device)
        v36 = rearrange(v45.index_select(-1, idx), "b c h w n -> b (c n) h w")
        v45_img = unfold_taps(warped_X, t.ks)
        v36_img = rearrange(v45_img.index_select(-1, idx), "b c h w n -> b (c n) h w")
        uv = fx[:, :2]
        inb = backwarp_valid_mask(rearrange(uv, "b c t h w -> (b t) c h w"))
        inb = rearrange(inb, "(b t) c h w -> b c t h w", t=T)
        g45 = unfold_taps(inb, t.ks)
        vgeo = rearrange(g45.index_select(-1, idx), "b c h w n -> b (c n) h w").detach()
        res = t.owner._res_baseline
        if res is None:
            raise RuntimeError("ProbeTRCM: res_conv2 hook did not set _res_baseline")
        t.last = dict(x_raw=x_raw, s_final=c_base * delta, delta_scale=delta,
                      log_q=log_q, c_base=c_base, fx=fx, warped_corr=warped_corr)
        self.captured = dict(v36=v36, v36_img=v36_img, vgeo=vgeo, fx=fx, res=res,
                             warped_X=warped_X, warped_corr=warped_corr)
        t.owner._trc_delta = torch.zeros_like(res)
        t.owner._trc_direct = None
        t.owner._trc_candidate = res
        return res


def install_probe(model):
    rn = model.restoration_network
    probe = ProbeTRCM(rn.fdf_trc).to(next(model.parameters()).device).eval()
    rn.fdf = probe
    rn.candidate_reliability = "geometry_only"
    return probe


def blind_valid_from_detect(probe, blind_detect):
    t = probe.trcm
    fx = probe.captured["fx"]
    b_pred = (blind_detect >= 0.5).float()
    B, C, H, W = b_pred.shape
    T = fx.shape[2]
    blind_seq = b_pred.unsqueeze(2).expand(-1, -1, T, -1, -1)
    flow = fx[:, :2]
    cache = t.owner.bwarp.objBackwarpcache
    sampled = backwarp(
        rearrange(blind_seq, "b c t h w -> (b t) c h w"),
        rearrange(flow, "b c t h w -> (b t) c h w"), cache)
    sampled = rearrange(sampled, "(b t) c h w -> b c t h w", t=T)
    g45 = unfold_taps(sampled, t.ks)
    idx = t._nei_t.to(g45.device)
    cand = rearrange(g45.index_select(-1, idx), "b c h w n -> b (c n) h w")
    return (cand < 1e-6).float()


def candidate_valid(probe, blind_detect):
    cap = probe.captured
    bv = blind_valid_from_detect(probe, blind_detect)
    valid = cap["vgeo"] * bv
    valid = valid * torch.isfinite(cap["v36_img"]).float()
    return valid, bv


def fuse_candidates(v36, valid, y_res, mode):
    count = valid.sum(1, keepdim=True)
    if mode == "mean":
        f = (v36 * valid).sum(1, keepdim=True) / count.clamp_min(1.0)
    elif mode == "median":
        masked = v36.masked_fill(valid < 0.5, float("nan"))
        f = torch.nanmedian(masked, dim=1, keepdim=True).values
        f = torch.where(torch.isfinite(f), f, y_res)
    else:
        raise ValueError(mode)
    f = torch.where(count > 0, f, y_res)
    return f, count


def compose_output(y_res, m_b, fusion, alpha):
    return (y_res + m_b * float(alpha) * (fusion - y_res)).clamp(0.0, 1.0)


def run_model_sample(model, probe, cfg, xg):
    with torch.inference_mode():
        out = model(xg, detect_mode=cfg.detect_mode)
    cap = probe.captured
    valid, _ = candidate_valid(probe, out["blind_detect"])
    y_res = out["res"].clamp(0.0, 1.0)
    m_b = out["M_b"]
    mean, count = fuse_candidates(cap["v36_img"], valid, y_res, "mean")
    median, _ = fuse_candidates(cap["v36_img"], valid, y_res, "median")
    no_valid = (count <= 0).float()
    return dict(out=out, cap=cap, valid=valid, count=count, no_valid=no_valid,
                y_res=y_res, m_b=m_b, mean=mean, median=median)


def u8_from_float(y):
    arr = y.detach()[0, 0].float().clamp(0.0, 1.0).cpu().numpy()
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def load_model(device):
    st = set_global_determinism(1234)
    require(not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == "highest", "TF32 must be off")
    weights = OLD_RUN / "model_stage2/model_best_blockv1_trc.pt"
    require(sha256(weights) == AUX_SHA, "Final AUX-Q checkpoint changed")
    cfg, model = e16.load(str(OLD_RUN / "inference.cfg"), str(weights), AUX_SHA, "aux_q")
    model = model.to(device).eval()
    return cfg, model, st


def eval_val_alphas(model, probe, cfg, rows, device):
    acc = {(m, a): dict(se_i=0.0, n_i=0, se_f=0.0, n_f=0)
           for m in ("mean", "median") for a in ALPHA_GRID}
    frames = Frames(rows)
    cache = {}
    for i, row in enumerate(rows):
        x, _, mask, _ = frames[i]
        gt = _read_gray(Path(row["gt_path"]))
        blind = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"],
            *gt.shape, cache)
        gate, _ = _np_block_gate(blind[None].astype(np.float32))
        mi = gate[0]
        res = run_model_sample(model, probe, cfg, x.unsqueeze(0).to(device))
        y_res = res["y_res"]
        for mode in ("mean", "median"):
            fusion = res[mode]
            for a in ALPHA_GRID:
                y = compose_output(y_res, res["m_b"], fusion, a)
                yu8 = u8_from_float(y)
                se = (yu8.astype(np.float64) - gt.astype(np.float64)) ** 2
                acc[(mode, a)]["se_i"] += float(se[mi].sum())
                acc[(mode, a)]["n_i"] += int(mi.sum())
                acc[(mode, a)]["se_f"] += float(se.sum())
                acc[(mode, a)]["n_f"] += int(se.size)
        if (i + 1) % 25 == 0:
            print(f"val {i+1}/{len(rows)}", flush=True)
    out_rows = []
    selected = {}
    for mode in ("mean", "median"):
        vals = []
        for a in ALPHA_GRID:
            v = acc[(mode, a)]
            pi = _psnr_from_sse(v["se_i"], v["n_i"])
            pf = _psnr_from_sse(v["se_f"], v["n_f"])
            vals.append((a, pi, pf, v["n_i"], v["n_f"]))
        best = max(vals, key=lambda r: (r[1], r[2], r[0]))
        selected[mode] = best[0]
        for a, pi, pf, ni, nf in vals:
            out_rows.append(dict(
                method=mode, alpha=a, interior_psnr=pi, full_psnr=pf,
                n_interior=ni, n_full=nf, selected=int(a == best[0])))
    return out_rows, selected


def eval_test(model, probe, cfg, rows, out_root, device, alphas):
    target_dir = out_root / "Q30"
    target_dir.mkdir(parents=True, exist_ok=True)
    frames = Frames(rows)
    cache = {}
    stats = {m: {"per_image_long": [], "per_image_summary": [],
                 "pooled": {r: [0, 0.0] for r in REGIONS},
                 "per_seq": {}} for m in ("spatial_res", "aligned_mean", "aligned_median")}
    for m in stats:
        seqs = sorted({r["sequence"] for r in rows})
        stats[m]["per_seq"] = {s: {r: [0, 0.0] for r in REGIONS} for s in seqs}
    times = {m: [] for m in stats}
    hashes = {m: [] for m in stats}
    for i, row in enumerate(rows):
        x, _, _, _ = frames[i]
        mask_t = None
        gt = _read_gray(Path(row["gt_path"])).astype(np.float64)
        blind = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1], Path(row["image"]), row["center_frame"],
            *gt.shape, cache)
        masks, _ = masks_for(blind)
        t0 = time.perf_counter()
        res = run_model_sample(model, probe, cfg, x.unsqueeze(0).to(device))
        torch.cuda.synchronize(device)
        t_shared = time.perf_counter() - t0
        outputs = {
            "spatial_res": res["y_res"],
            "aligned_mean": compose_output(res["y_res"], res["m_b"], res["mean"], alphas["mean"]),
            "aligned_median": compose_output(res["y_res"], res["m_b"], res["median"], alphas["median"]),
        }
        arch_sp = np.load(ARCHIVE_SPATIAL / (row["image"] + ".npy"), allow_pickle=False)
        for m, tensor in outputs.items():
            raw = tensor[0, 0].detach().float().cpu().numpy().astype(np.float32)
            require(raw.shape == (512, 640) and np.isfinite(raw).all()
                    and float(raw.min()) >= 0 and float(raw.max()) <= 1, f"Bad {m} {row['image']}")
            if m == "spatial_res":
                require(np.array_equal(raw, arch_sp), f"Spatial Res mismatch {row['image']}")
            times[m].append(t_shared)
            fp = target_dir / m / "float" / (row["image"] + ".npy")
            fp.parent.mkdir(parents=True, exist_ok=True)
            with fp.open("xb") as stream:
                np.save(stream, np.ascontiguousarray(raw), allow_pickle=False)
            png = target_dir / m / "predictions" / row["image"]
            png.parent.mkdir(parents=True, exist_ok=True)
            require(cv2.imwrite(str(png), np.rint(raw * 255).astype(np.uint8)), "PNG write failed")
            hashes[m].append(dict(image=row["image"], float_sha256=sha256(fp), png_sha256=sha256(png)))
            err = raw.astype(np.float64) * 255.0 - gt
            err2 = np.square(err, dtype=np.float64)
            row_psnr = {}
            for reg in REGIONS:
                mk = masks[reg]
                n = int(mk.sum())
                sse = float(err2[mk].sum(dtype=np.float64)) if n else 0.0
                ps = _psnr_from_sse(sse, n) if n else None
                stats[m]["per_image_long"].append(dict(
                    method=m, severity="Q30", image=row["image"], sequence=row["sequence"],
                    region=reg, pixels=n, sse=sse, psnr=ps))
                stats[m]["per_seq"][row["sequence"]][reg][0] += n
                stats[m]["per_seq"][row["sequence"]][reg][1] += sse
                stats[m]["pooled"][reg][0] += n
                stats[m]["pooled"][reg][1] += sse
                if n:
                    row_psnr[reg] = ps
            stats[m]["per_image_summary"].append(dict(
                method=m, severity="Q30", image=row["image"], sequence=row["sequence"],
                full_psnr=row_psnr.get("full"), blind_psnr=row_psnr.get("blind"),
                interior_psnr=row_psnr.get("interior"),
                depth_2_4_psnr=row_psnr.get("depth_2_4"),
                depth_4_6_psnr=row_psnr.get("depth_4_6"),
                depth_ge6_psnr=row_psnr.get("depth_ge6"),
                boundary_psnr=row_psnr.get("boundary"),
                non_blind_psnr=row_psnr.get("non_blind")))
        if (i + 1) % 50 == 0:
            print(f"Q30 {i+1}/{len(rows)}", flush=True)
    summaries = {}
    for m in stats:
        pooled_rows = []
        for reg in REGIONS:
            n, sse = stats[m]["pooled"][reg]
            pooled_rows.append(dict(
                method=m, severity="Q30", region=reg, pixels=n, sse=sse,
                mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
        write_csv(target_dir / m / "pooled_metrics.csv", pooled_rows)
        seq_rows = []
        for seq in sorted(stats[m]["per_seq"]):
            for reg in REGIONS:
                n, sse = stats[m]["per_seq"][seq][reg]
                seq_rows.append(dict(
                    method=m, severity="Q30", sequence=seq, region=reg, pixels=n, sse=sse,
                    mse=sse / n if n else None, psnr=_psnr_from_sse(sse, n) if n else None))
        write_csv(target_dir / m / "per_sequence_metrics.csv", seq_rows)
        write_csv(target_dir / m / "per_image_metrics.csv", stats[m]["per_image_long"])
        write_csv(target_dir / m / "per_image_summary.csv", stats[m]["per_image_summary"])
        write_csv(target_dir / m / "prediction_hashes.csv", hashes[m])
        summaries[m] = dict(
            method=m, severity="Q30", pooled={r["region"]: r for r in pooled_rows},
            seconds=sum(times[m]), ms_per_frame=1000.0 * sum(times[m]) / len(times[m]),
            files={f: sha256(target_dir / m / f) for f in
                   ("pooled_metrics.csv", "per_sequence_metrics.csv",
                    "per_image_metrics.csv", "per_image_summary.csv", "prediction_hashes.csv")})
    return summaries


def main(device_name="cuda:0"):
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    out_root = PF / "aligned_fusion"
    out_root.mkdir(parents=True, exist_ok=True)
    require(sha256(VAL_MANIFEST) == VAL_MANIFEST_SHA, "Block val manifest changed")
    val_rows = list(csv.DictReader(VAL_MANIFEST.open()))
    require(len(val_rows) == 316, "Expected 316 validation centers")
    require(sha256(Q30_MANIFEST) == Q30_MANIFEST_SHA, "Q30 manifest changed")
    q30_rows = list(csv.DictReader(Q30_MANIFEST.open()))
    require(len(q30_rows) == 461 and
            hashlib.sha256(json.dumps(q30_rows, sort_keys=True).encode()).hexdigest() == Q30_MANIFEST_DIGEST,
            "Q30 manifest digest mismatch")
    cfg, model, det = load_model(device)
    probe = install_probe(model)
    t0 = time.time()
    val_rows_out, alphas = eval_val_alphas(model, probe, cfg, val_rows, device)
    write_csv(out_root / "validation_alpha_selection.csv", val_rows_out)
    _atomic_json(out_root / "selected_alpha.json", dict(
        selected=alphas, val_samples=len(val_rows), alpha_grid=list(ALPHA_GRID),
        selection_rule="max Interior PSNR; tie-break Full PSNR; then larger alpha",
        val_manifest=str(VAL_MANIFEST), val_manifest_sha256=VAL_MANIFEST_SHA,
        protocol="final AUX-Q motion field; probe skips TRC head and neighbour IBPD reliability branch; "
                 "uint8 outputs as historical EXP-01 selection",
    ))
    print("selected alpha", alphas, flush=True)
    summaries = eval_test(model, probe, cfg, q30_rows, out_root, device, alphas)
    _atomic_json(out_root / "summary.json", dict(
        selected_alpha=alphas,
        val_seconds=time.time() - t0,
        methods=summaries,
        precision=dict(tf32=bool(torch.backends.cudnn.allow_tf32),
                       matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                       deterministic=bool(torch.are_deterministic_algorithms_enabled())),
        determinism=det,
        checkpoint_sha256=AUX_SHA,
        motion_source=str(OLD_RUN),
        candidate_definition="v36_img=warped_X at 4 neighbors x 3x3 taps; valid=vgeo*blind_valid(center IBPD)*isfinite",
        note="Aligned Mean/Median are non-exact one-variable baselines; they use hard center-IBPD candidate "
             "validity and skip the learned soft reliability Q/aux_proj, as in historical EXP-01.",
    ))
    print("ALIGNED_FUSION_OK", alphas, flush=True)


if __name__ == "__main__":
    main()
