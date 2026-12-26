"""Final AUX-Q 60-frame effective temporal observation availability analysis.

Reproduces historical EXP-03A definitions on the fixed 60-frame Q30 manifest,
using final AUX-Q motion field/vgeo and sealed final AUX-Q / Exp07 Spatial Res
float predictions. GT masks are used only offline after the forward pass.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from common.determinism import set_global_determinism
from ipt_experiments import aligned_fusion as af, manifest
from ipt_experiments.evaluation import _ground_truth_blind_mask, _read_gray, _psnr_from_sse, write_csv
from ipt_experiments.phase4_data import Frames
from ipt_experiments.training import _atomic_json, sha256
from models.stage3_trcm import neighbor_slots

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
OLD60 = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/jstars_revision/EXP03_temporal_robustness/configs/sample_manifest.csv")
OLD60_SHA = "b0b1f666d6f06dd6ae271c521c645047e61a316c10f72c6ad2100aa45e246273"
Q30_MANIFEST = af.Q30_MANIFEST
Q30_MANIFEST_SHA = af.Q30_MANIFEST_SHA
Q30_DIGEST = af.Q30_MANIFEST_DIGEST
AUX_PRED = Path(
    "/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/"
    "evaluation/predictions/exp16_aux_q/Q30/float")
SPATIAL_PRED = af.ARCHIVE_SPATIAL
N = 36
REGIONS = ("all_blind", "block_interior", "depth_ge6")
GROUPS = ("G0", "G1", "G2", "G3")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def main(device_name="cuda:0"):
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    out = PF / "observation"
    out.mkdir(parents=True, exist_ok=True)
    require(sha256(OLD60) == OLD60_SHA, "Original 60-frame manifest changed")
    require(sha256(Q30_MANIFEST) == Q30_MANIFEST_SHA, "Q30 manifest changed")
    sixty = list(csv.DictReader(OLD60.open(encoding="utf-8")))
    require(len(sixty) == 60 and len({r["seq"] for r in sixty}) == 6,
            "Unexpected 60-frame manifest")
    q30 = list(csv.DictReader(Q30_MANIFEST.open(encoding="utf-8")))
    require(hashlib.sha256(json.dumps(q30, sort_keys=True).encode()).hexdigest() == Q30_DIGEST,
            "Q30 digest mismatch")
    q_by_image = {r["image"]: r for r in q30}
    require(set(r["rel"] for r in sixty) <= set(q_by_image), "60-frame IDs outside Q30 manifest")
    blocks = {r["rel"]: Path(q_by_image[r["rel"]]["input_path"]) for r in sixty}
    require(len(blocks) == 60, "Duplicate 60-frame rows")

    cfg, model, det = af.load_model(device)
    probe = af.install_probe(model)
    # Verify probe fx/vgeo equals the full final AUX-Q forward on one fixed frame.
    row0 = q_by_image[sixty[0]["rel"]]
    x0, _, _, _ = Frames([row0])[0]
    x0g = x0.unsqueeze(0).to(device)
    with torch.inference_mode():
        model(x0g, detect_mode=cfg.detect_mode)
    fx_probe = probe.captured["fx"].detach().clone()
    vgeo_probe = probe.captured["vgeo"].detach().clone()
    # Restore full TRCM head for the one full-model identity check.
    rn = model.restoration_network
    full_trcm = rn.trcm_module
    rn.fdf = full_trcm
    rn.candidate_reliability = "aux_q"
    cap = {}

    def head_pre(mod, args, kwargs):
        cap["x"] = args[0].detach().clone()

    h = rn.trc_head.register_forward_pre_hook(head_pre, with_kwargs=True)
    try:
        with torch.inference_mode():
            model(x0g, detect_mode=cfg.detect_mode)
    finally:
        h.remove()
    fx_full = full_trcm.last["fx"].detach().clone()
    vgeo_full = cap["x"][:, 36:].detach().clone()
    motion_equal = bool(torch.equal(fx_probe, fx_full))
    vgeo_equal = bool(torch.equal(vgeo_probe, vgeo_full))
    require(motion_equal and vgeo_equal, "Probe motion/vgeo differs from full AUX-Q forward")
    probe = af.install_probe(model)  # re-install for 60-frame loop
    # unused variable guard
    acc = {(r, g): dict(n=0, se_res=0.0, se_q=0.0, ae_res=0.0, ae_q=0.0,
                        rho_sum=0.0, valid_sum=0) for r in REGIONS for g in GROUPS}
    frame_sets = {(r, g): set() for r in REGIONS for g in GROUPS}
    per_frame = []
    per_seq_acc = {}
    mism = dict(vgeo_valid=0, coord_valid=0, mismatch=0, total=0)
    cache = {}
    frames = Frames([q_by_image[r["rel"]] for r in sixty])
    for pos, srow in enumerate(sixty):
        rel = srow["rel"]
        qrow = q_by_image[rel]
        x, _, _, got = frames[pos]
        require(got == rel, "Frame order mismatch")
        xg = x.unsqueeze(0).to(device)
        with torch.inference_mode():
            model(xg, detect_mode=cfg.detect_mode)
        fx = probe.captured["fx"].detach()
        vgeo = probe.captured["vgeo"].detach()
        fx_np = fx[0].float().cpu().numpy()  # [5,T,H,W]
        vgeo_np = vgeo[0].float().cpu().numpy()  # [36,H,W]
        gt = _read_gray(Path(qrow["gt_path"]))
        h_img, w_img = gt.shape
        blind = _ground_truth_blind_mask(
            Path(qrow["mask_path"]).parents[1], Path(rel), qrow["center_frame"],
            h_img, w_img, cache)
        gate, depth = af._np_block_gate(blind[None].astype(np.float32))
        gate, depth = gate[0], depth[0]
        ys, xs = np.nonzero(blind)
        if len(ys) == 0:
            continue
        pred_s = np.load(SPATIAL_PRED / (rel + ".npy"), allow_pickle=False).astype(np.float64) * 255.0
        pred_q = np.load(AUX_PRED / (rel + ".npy"), allow_pickle=False).astype(np.float64) * 255.0
        require(pred_s.shape == pred_q.shape == gt.shape, f"Prediction shape mismatch {rel}")
        er = pred_s - gt.astype(np.float64)
        eq = pred_q - gt.astype(np.float64)
        se_r = np.square(er[ys, xs], dtype=np.float64)
        se_q = np.square(eq[ys, xs], dtype=np.float64)
        ae_r = np.abs(er[ys, xs])
        ae_q = np.abs(eq[ys, xs])
        rho = np.zeros(len(ys), np.int32)
        nei, _, _ = neighbor_slots(5, 3)
        for k_idx, nidx in enumerate(nei):
            t = nidx // 9
            k = nidx % 9
            dy = k // 3 - 1
            dx = k % 3 - 1
            ox = xs + dx
            oy = ys + dy
            inb = (ox >= 0) & (ox < w_img) & (oy >= 0) & (oy < h_img)
            oxc = np.clip(ox, 0, w_img - 1)
            oyc = np.clip(oy, 0, h_img - 1)
            flx = fx_np[0, t, oyc, oxc]
            fly = fx_np[1, t, oyc, oxc]
            sx = ox + flx
            sy = oy + fly
            x0 = np.floor(sx).astype(np.int32)
            x1 = np.ceil(sx).astype(np.int32)
            y0 = np.floor(sy).astype(np.int32)
            y1 = np.ceil(sy).astype(np.int32)
            coord = (inb & (sx >= 0) & (sx <= w_img - 1)
                     & (sy >= 0) & (sy <= h_img - 1))
            x0c = np.clip(x0, 0, w_img - 1)
            x1c = np.clip(x1, 0, w_img - 1)
            y0c = np.clip(y0, 0, h_img - 1)
            y1c = np.clip(y1, 0, h_img - 1)
            blind_c = (blind[y0c, x0c] | blind[y0c, x1c]
                       | blind[y1c, x0c] | blind[y1c, x1c])
            contam = coord & blind_c
            valid = coord & (~blind_c)
            rho += valid.astype(np.int32)
            vg = vgeo_np[k_idx][ys, xs] > 0.5
            mism["vgeo_valid"] += int(vg.sum())
            mism["coord_valid"] += int(coord.sum())
            mism["mismatch"] += int((vg != coord).sum())
            mism["total"] += len(ys)
        rr = rho.astype(np.float64) / N
        g_masks = {
            "G0": rr == 0.0,
            "G1": (rr > 0.0) & (rr <= 0.25),
            "G2": (rr > 0.25) & (rr <= 0.5),
            "G3": (rr > 0.5) & (rr <= 1.0),
        }
        reg_masks = {
            "all_blind": np.ones_like(rr, bool),
            "block_interior": gate[ys, xs],
            "depth_ge6": depth[ys, xs] >= 6,
        }
        for rn_name, rm in reg_masks.items():
            for g_name, gm in g_masks.items():
                m = rm & gm
                n = int(m.sum())
                if n == 0:
                    continue
                a = acc[(rn_name, g_name)]
                a["n"] += n
                a["se_res"] += float(se_r[m].sum())
                a["se_q"] += float(se_q[m].sum())
                a["ae_res"] += float(ae_r[m].sum())
                a["ae_q"] += float(ae_q[m].sum())
                a["rho_sum"] += float(rr[m].sum())
                a["valid_sum"] += int(rho[m].sum())
                frame_sets[(rn_name, g_name)].add(pos)
                per_frame.append(dict(
                    frame=pos, rel=rel, seq=srow["seq"], region=rn_name, group=g_name,
                    n_pixels=n, mean_rho=float(rr[m].mean()),
                    valid_candidates=int(rho[m].sum()),
                    se_res=float(se_r[m].sum()), se_q=float(se_q[m].sum()),
                    ae_res=float(ae_r[m].sum()), ae_q=float(ae_q[m].sum())))
        if (pos + 1) % 10 == 0:
            print(f"availability {pos+1}/60", flush=True)
    rows = []
    for rn_name in REGIONS:
        for g_name in GROUPS:
            a = acc[(rn_name, g_name)]
            if a["n"] == 0:
                continue
            ps = _psnr_from_sse(a["se_res"], a["n"])
            pq = _psnr_from_sse(a["se_q"], a["n"])
            rows.append(dict(
                region=rn_name, group=g_name, n_pixels=a["n"],
                n_frames=len(frame_sets[(rn_name, g_name)]),
                mean_rho=a["rho_sum"] / a["n"],
                mean_valid_candidates=a["valid_sum"] / a["n"],
                spatial_psnr=ps, mtrc_psnr=pq, psnr_gain=pq - ps,
                spatial_mae=a["ae_res"] / a["n"], mtrc_mae=a["ae_q"] / a["n"],
                mae_improvement=(a["ae_res"] - a["ae_q"]) / a["n"]))
    write_csv(out / "observation_availability.csv", rows)
    write_csv(out / "per_frame_availability.csv", per_frame)
    # Per-sequence aggregation of per-frame rows and pixel-weight sums.
    agg = {}
    for r in per_frame:
        k = (r["seq"], r["region"], r["group"])
        a = agg.setdefault(k, dict(n=0, rho_sum=0.0, valid_sum=0, se_res=0.0, se_q=0.0,
                                   ae_res=0.0, ae_q=0.0, frames=set()))
        a["n"] += r["n_pixels"]
        a["rho_sum"] += r["mean_rho"] * r["n_pixels"]
        a["valid_sum"] += r["valid_candidates"]
        a["se_res"] += r["se_res"]; a["se_q"] += r["se_q"]
        a["ae_res"] += r["ae_res"]; a["ae_q"] += r["ae_q"]
        a["frames"].add(r["frame"])
    seq_rows = []
    for (seq, reg, grp), a in sorted(agg.items()):
        ps = _psnr_from_sse(a["se_res"], a["n"])
        pq = _psnr_from_sse(a["se_q"], a["n"])
        seq_rows.append(dict(
            sequence=seq, region=reg, group=grp, n_pixels=a["n"],
            n_frames=len(a["frames"]), mean_rho=a["rho_sum"] / a["n"],
            mean_valid_candidates=a["valid_sum"] / a["n"],
            spatial_psnr=ps, mtrc_psnr=pq, psnr_gain=pq - ps,
            spatial_mae=a["ae_res"] / a["n"], mtrc_mae=a["ae_q"] / a["n"],
            mae_improvement=(a["ae_res"] - a["ae_q"]) / a["n"]))
    write_csv(out / "availability_per_sequence.csv", seq_rows)
    diag = dict(
        task="Final AUX-Q 60-frame observation availability (EXP-03A definition)",
        manifest=str(OLD60), manifest_sha256=OLD60_SHA, n_frames=60,
        n_candidates=36,
        candidate_order="neighbor_slots(T=5,ks=3): 4 neighbors x 9 taps",
        rho_definition="valid_candidate_count / 36",
        validity="coordinate support inside frame AND no GT blind pixel in bilinear support",
        gt_used_only_after_forward=True,
        observational_not_causal=True,
        min_group_pixels_declared=1000,
        vgeo_vs_coord=mism,
        probe_motion_equals_full_auxq=motion_equal,
        probe_vgeo_equals_full_auxq=vgeo_equal,
        checkpoint_sha256=af.AUX_SHA,
        sealed_predictions=dict(
            auxq=str(AUX_PRED), spatial_res=str(SPATIAL_PRED),
            protocol="float32 prediction *255 vs uint8 GT; float64 SSE; pooled PSNR"),
        group_counts={f"{r}/{g}": acc[(r, g)]["n"] for r in REGIONS for g in GROUPS},
        group_frames={f"{r}/{g}": len(frame_sets[(r, g)]) for r in REGIONS for g in GROUPS},
        precision=dict(tf32_off=bool(not torch.backends.cudnn.allow_tf32),
                       deterministic=bool(torch.are_deterministic_algorithms_enabled())),
    )
    _atomic_json(out / "availability_diagnostics.json", diag)
    _atomic_json(out / "summary.json", dict(
        manifest_sha256=OLD60_SHA, results=rows, diagnostics=diag,
        files={f: sha256(out / f) for f in
               ("observation_availability.csv", "per_frame_availability.csv",
                "availability_per_sequence.csv", "availability_diagnostics.json")},
    ))
    print("OBSERVATION_OK", json.dumps(diag, indent=2), flush=True)


if __name__ == "__main__":
    main()
