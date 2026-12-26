#!/usr/bin/env python3
"""Stage-1 protocol corrections + CPU/GPU specialized acceptance tests.

Read-only with respect to all original assets and final AUX-Q checkpoint.
Writes only under the new paper_finalization results root.
"""
import argparse
import csv
import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from einops import rearrange

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

from common.determinism import set_global_determinism
from ipt_experiments import exp15 as e15, exp16_matched as exm, exp16_aux as e16
from ipt_experiments import general_aux_q as gq
from ipt_experiments.phase4_data import Frames
from models.model import backwarp_valid_mask
from models.stage3_trcm import point_sample_taps, unfold_taps
from training.train_blockv1 import Trainer_BlockV1

PF = Path("/root/Qtt/MTRC-IPT-Results/paper_finalization/20261226T024857Z")
BLOCK = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/data_block_v1")
S1 = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage1_model.pt")
H0 = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217/results/stage3_init.pt")
VAL_MANIFEST = Path("/root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val/manifest.csv")
GEN_VAL_CENTERS = Path("/root/Qtt/MTRC-IPT-Results/phase4/runs/exp10-20261223T103035Z-9a01cf4/val_centers.json")
BLOCK_CKPT = Path("/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q/model_stage2/model_best_blockv1_trc.pt")
AUX_CKPT = Path("/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/evaluation/reuse/exp16_aux_q_summary.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def json_default(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, torch.Tensor):
        return float(x.detach().float().mean().item())
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def block_row():
    with VAL_MANIFEST.open() as f:
        return next(csv.DictReader(f))


def build_arm_cfg(arm, td):
    cfg = e15.base_config(BLOCK, S1, H0, td / "run")
    cfg.read(WS / "ipt_experiments/config" / exm.SPECS[arm]["overlay"])
    cfg["training"]["allow_restoration_partial_load"] = "True"
    cfg["training"]["restoration_partial_load_allow"] = "trc_head.aux_proj."
    p = td / f"{arm}.cfg"
    p.write_text(e15.render(cfg))
    return p


def arm_forward_check(arm, row, device, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        td = Path(td)
        cfg_path = build_arm_cfg(arm, td)
        cfg, model = exm.load(str(cfg_path), str(H0), exm.STAGE3_SHA256, arm)
        model.to(device).eval()
        rn = model.restoration_network
        cap = {}
        trcm = rn.trcm_module
        hx = trcm.register_forward_pre_hook(
            lambda m, inp: cap.__setitem__("warped_X", inp[0].detach().clone()))
        hhead = rn.trc_head.register_forward_pre_hook(
            lambda m, args, kwargs: cap.__setitem__(
                "head", (args[0].detach().clone(),
                         None if kwargs.get("aux") is None else kwargs["aux"].detach().clone())),
            with_kwargs=True)
        hbw = rn.bwarp.register_forward_pre_hook(
            lambda m, inp: cap.__setitem__("bwarp_f", inp[1].detach().clone()))
        orig_flow_only = rn.bwarp.flow_only
        flow_calls = []

        def wrapped_flow_only(x, f, return_valid=False):
            flow_calls.append(f.detach().clone())
            return orig_flow_only(x, f, return_valid=return_valid)

        rn.bwarp.flow_only = wrapped_flow_only
        rn.trcm_module.capture_reliability = True
        x, _, _, name = Frames([row])[0]
        x = x.unsqueeze(0).to(device)
        t0 = time.time()
        try:
            with torch.inference_mode():
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    model(x, detect_mode="detect")
                    o = model.mtrc_outputs()
        finally:
            hx.remove(); hhead.remove(); hbw.remove()
            rn.bwarp.flow_only = orig_flow_only
        dt_seconds = time.time() - t0
        fx = rn.trcm_module.last["fx"]
        delta = rn.trcm_module.last["delta_scale"]
        wc = rn.trcm_module.last["warped_corr"]
        warped_X = cap["warped_X"]
        hx_t, aux_t = cap["head"]
        vgeo = hx_t[:, 36:]
        res = rn._res_baseline
        sampler = point_sample_taps if arm == "exp16_point_sampling_1x1" else unfold_taps
        v45 = sampler(wc, trcm.ks)
        idx = trcm._nei_t.to(v45.device)
        v36 = rearrange(v45.index_select(-1, idx), "b c h w n -> b (c n) h w")
        out = dict(
            arm=arm, image=name, forward_seconds=dt_seconds,
            total_params=sum(p.numel() for p in model.parameters()),
            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            head_params=sum(p.numel() for p in rn.trc_head.parameters()),
            aux_proj_params=sum(p.numel() for p in rn.trc_head.aux_proj.parameters()),
            frozen_sha256=e15.identity(model)["frozen_sha256"],
            res_sha256=e15.identity(model)["res_sha256"],
            head_input_shape=list(hx_t.shape),
            head_aux_shape=None if aux_t is None else list(aux_t.shape),
            net0_bias_present=rn.trc_head.net[0].bias is not None,
            aux_proj_bias_present=rn.trc_head.aux_proj.bias is not None,
            delta_equals_single_exp=bool(torch.equal(delta, torch.exp(fx[:, 3:4]))),
            warped_corr_equals_warpedX_times_delta=bool(torch.equal(wc, warped_X * delta)),
            delta_scale_stats=dict(mean=float(delta.mean()), std=float(delta.std(unbiased=False)),
                                   min=float(delta.min()), max=float(delta.max())),
            fx_ch3_stats=dict(mean=float(fx[:, 3:4].mean()), min=float(fx[:, 3:4].min()),
                              max=float(fx[:, 3:4].max())),
            output_finite=bool(torch.isfinite(o["Y_final"]).all()),
            output_min=float(o["Y_final"].min()), output_max=float(o["Y_final"].max()),
            Y_res_equal=bool(torch.equal(o["Y_Res"], res.clamp(0, 1))),
            fusion_identity=bool(torch.equal(
                o["Y_final"], (o["Y_Res"] + o["M_b"] * o["delta_T"]).clamp(0, 1))),
            candidate_formula_max_abs=None,
            aux_q_formula_max_abs=None,
        )
        if arm == "exp16_learned_direct":
            yd = rn.trcm_direct
            out["direct_output_present"] = yd is not None
            out["Y_direct_range"] = [float(yd.min()), float(yd.max())]
            with torch.inference_mode():
                z_direct = rn.trc_head.net[0](hx_t) + rn.trc_head.aux_proj(aux_t)
                for layer_idx in (1, 2, 3, 4):
                    z_direct = rn.trc_head.net[layer_idx](z_direct)
                out["direct_equals_sigmoid_head"] = bool(torch.equal(yd, torch.sigmoid(z_direct)))
            out["direct_fusion_formula_max_abs"] = float(
                (o["Y_final"] - (o["Y_Res"] + o["M_b"] * (yd - o["Y_Res"])).clamp(0, 1)).abs().max())
            outside = o["M_b"] <= 0.5
            out["outside_mask_exact_Y_Res"] = bool(
                torch.equal(o["Y_final"][outside], o["Y_Res"][outside])) if outside.any() else True
            out["delta_equals_Ydirect_minus_YRes_max_abs"] = float(
                (o["delta_T"] - (yd - o["Y_Res"])).abs().max())
            out["candidate_formula_max_abs"] = float(
                (hx_t[:, :36] - (v36 - res) * vgeo).abs().max())
            out["aux_q_formula_max_abs"] = float((aux_t - vgeo * rn.trcm_module.last["reliability"][1]).abs().max())
        elif arm == "exp16_point_sampling_1x1":
            nz_first = int((hx_t[:, :36].amax(dim=(0, 2, 3)) != 0).sum())
            nz_second = int((vgeo.amax(dim=(0, 2, 3)) != 0).sum())
            nz_aux = int((aux_t.amax(dim=(0, 2, 3)) != 0).sum())
            active = torch.tensor([4, 13, 22, 31], device=hx_t.device)
            inactive = torch.tensor([i for i in range(36) if i not in (4, 13, 22, 31)], device=hx_t.device)
            out.update(
                nonzero_taps_first36=nz_first,
                nonzero_taps_second36=nz_second,
                nonzero_taps_aux36=nz_aux,
                inactive_taps_first36_max_abs=float(hx_t[:, :36].index_select(1, inactive).abs().max()),
                inactive_taps_second36_max_abs=float(vgeo.index_select(1, inactive).abs().max()),
                inactive_taps_aux36_max_abs=float(aux_t.index_select(1, inactive).abs().max()),
                active_slots=[4, 13, 22, 31],
            )
            out["candidate_formula_max_abs"] = float((hx_t[:, :36] - (v36 - res) * vgeo).abs().max())
            out["aux_q_formula_max_abs"] = float((aux_t - vgeo * rn.trcm_module.last["reliability"][1]).abs().max())
        elif arm == "exp16_without_explicit_differences":
            out["nodiff_formula_max_abs"] = float((hx_t[:, :36] - v36 * vgeo).abs().max())
            out["difference_vs_explicit_max_abs"] = float(
                (hx_t[:, :36] - (v36 - res) * vgeo).abs().max())
            out["aux_q_formula_max_abs"] = float((aux_t - vgeo * rn.trcm_module.last["reliability"][1]).abs().max())
        elif arm == "exp16_zero_flow_sampling":
            eff = rn.effective_fx
            out.update(
                effective_fx_flow_max_abs=float(eff[:, :2].abs().max()),
                effective_fx_channels25_changed=bool(torch.count_nonzero(eff[:, 2:]) > 0),
                bwarp_flow_max_abs=float(cap["bwarp_f"][:, :2].abs().max()),
                flow_only_calls=len(flow_calls),
                flow_only_flow_max_abs=float(max(f[:, :2].abs().max() for f in flow_calls)) if flow_calls else None,
                bwarp_flow_equals_effective=bool(torch.equal(cap["bwarp_f"], eff)),
                flow_only_equals_effective=bool(all(torch.equal(f, eff.detach()) for f in flow_calls)),
                trcm_fx_equals_effective=bool(torch.equal(fx, eff)),
                candidate_formula_max_abs=float((hx_t[:, :36] - (v36 - res) * vgeo).abs().max()),
                aux_q_formula_max_abs=float((aux_t - vgeo * rn.trcm_module.last["reliability"][1]).abs().max()),
            )
        del model, o, x
        gc.collect(); torch.cuda.empty_cache()
        return out


def direct_loss_check(cfg_path, device):
    torch.manual_seed(0)
    shape = (1, 1, 128, 128)
    res = (torch.rand(*shape, device=device) - 0.5) * 1.4
    y_res = res.clamp(0, 1)
    y_direct = torch.sigmoid(torch.randn(*shape, device=device))
    gt = torch.rand(*shape, device=device)
    mask = (torch.rand(*shape, device=device) > 0.7).float()
    class Dummy:
        config = None
    cfg = e15.base_config(BLOCK, S1, H0, Path("/tmp/x"))
    cfg["semantic_stage2"]["s2_trc_region_mode"] = "blind"
    cfg["semantic_stage2"]["s2_blockv1_central_size"] = "128"
    cfg["semantic_stage2"]["s2_trc_lambda0"] = "0.2"
    from common.config import Config
    tmp = Path(tempfile.mkdtemp())
    p = tmp / "c.cfg"; p.write_text(e15.render(cfg))
    d = Dummy(); d.config = Config(str(p))
    l1 = Trainer_BlockV1._paper_direct_loss(d, y_direct, res, gt, mask)
    l2 = Trainer_BlockV1._paper_trc_loss(d, y_direct - y_res, res, gt, mask)
    shutil.rmtree(tmp)
    return dict(
        direct_loss=float(l1.detach()), residual_loss_same_formula=float(l2.detach()),
        abs_diff=float((l1 - l2).abs().detach()),
        allclose=bool(torch.allclose(l1, l2, atol=1e-6, rtol=1e-5)),
    )


def general_initial_check(device, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        td = Path(td)
        cfg_path = gq.make_aux_config(td / "aux_model.cfg")
        cfg, model, audit = gq.load_init(cfg_path)
        model.to(device).eval()
        rows = json.loads(GEN_VAL_CENTERS.read_text())
        x, y, mask, name = Frames([rows[0]])[0]
        x = x.unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(x, detect_mode="detect")
            o = model.mtrc_outputs()
        rn = model.restoration_network
        res = dict(
            image=name, frozen_sha256=audit["frozen_sha256"],
            total_params=audit["params"]["total"], trainable_params=audit["params"]["trainable"],
            head_params=audit["params"]["head"], aux_proj_params=audit["params"]["aux_proj"],
            aux_proj_zero=bool(torch.count_nonzero(rn.trc_head.aux_proj.weight) == 0),
            delta_T_zero=bool(torch.count_nonzero(o["delta_T"]) == 0),
            Y_final_equals_Y_Res=bool(torch.equal(o["Y_final"], o["Y_Res"])),
            net0_bias_present=rn.trc_head.net[0].bias is not None,
            aux_proj_bias_present=rn.trc_head.aux_proj.bias is not None,
            delta_equals_single_exp=bool(torch.equal(
                rn.trcm_module.last["delta_scale"], torch.exp(rn.trcm_module.last["fx"][:, 3:4]))),
        )
        del model
        gc.collect(); torch.cuda.empty_cache()
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=PF / "stage1")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_global_determinism(1234)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    row = block_row()
    result = dict(
        timestamp_utc=__import__("datetime").datetime.utcnow().isoformat() + "Z",
        workspace=str(WS), source_sha256={
            "models/stage3_trcm.py": sha(WS / "models/stage3_trcm.py"),
            "models/stage3_base.py": sha(WS / "models/stage3_base.py"),
            "models/stage2_spatial.py": sha(WS / "models/stage2_spatial.py"),
            "models/candidate_reliability.py": sha(WS / "models/candidate_reliability.py"),
            "models/mtrc_net.py": sha(WS / "models/mtrc_net.py"),
            "training/train.py": sha(WS / "training/train.py"),
            "training/train_semantic_stage2.py": sha(WS / "training/train_semantic_stage2.py"),
            "training/train_blockv1.py": sha(WS / "training/train_blockv1.py"),
            "common/config.py": sha(WS / "common/config.py"),
        },
        block_validation_image=row["image"],
        block_h0=dict(sha256=sha(H0), frozen_sha256=exm.BLOCK_FROZEN_SHA256,
                      res_sha256=exm.BLOCK_RES_SHA256, buffers_sha256=exm.BLOCK_BUFFERS_SHA256),
        general_h0=dict(init_sha256=gq.INIT_SHA, provenance_sha256=gq.PROV_SHA,
                        frozen_sha256=gq.H0_FROZEN_SHA,
                        aux_model_cfg_sha256=gq.CFG_SHA),
        block_actual_protocol=dict(
            optimizer="torch.optim.Adam(r_params, lr=5e-5) single param_group over 477 trainable restoration tensors",
            archived_checkpoint_sha256=sha(BLOCK_CKPT),
            archived_optimizer_param_groups=1,
            archived_optimizer_group_params=477,
            archived_optimizer_final_lr=1e-5,
            scheduler="MultiStepLR(milestones=[10], gamma=0.2); training E1-E10 lr=5e-5, post-E10 step 1e-5",
            archived_scheduler_last_epoch=10,
            gradient_clip=dict(
                implementation="Trainer_SemanticStage2._clip_gradients",
                groups=[
                    "model.degradation_learning_network.parameters() (frozen, no grads)",
                    "b['mgdf']: mgdf_feature_extractor, mgdf_MMAR_blocks, mgdf_f_conv1, mgdf_d_conv, f_conv2, f_conv3 (norm 0.5)",
                    "b['blind']: frozen blind_* params with requires_grad=True (empty)",
                    "b['res']: trc_head including aux_proj (norm 0.5)",
                    "b['detect']: detect_net (frozen, empty)",
                ],
                effective_separate_clip_groups=["mgdf (norm 0.5)", "trc_head + aux_proj (norm 0.5)"],
                not_global_clip=True,
            ),
            validation_precision=dict(amplitude="FP32 autocast disabled, trainer default TF32 state",
                                      recorded_by_runner=True),
        ),
        general_protocol=dict(
            optimizer="Adam 7 groups (trc_head includes aux_proj), global norm clip 0.5 as in Exp10",
            scheduler="CosineAnnealingLR T_max=100 eta_min=1e-6",
            validation_precision="exp10 protocol: set_global_determinism(1234) + original_fp32 -> explicit TF32-off/deterministic",
            initial_identity="Y_final==Y_Res and delta_T==0 checked only at H0 stage",
            aux_proj_first_epoch="step-1 zero grad allowed; finite nonzero grad and valid update required before E1 end",
        ),
    )
    result["arms"] = {}
    for arm in exm.ARMS:
        print("ACCEPT", arm, flush=True)
        result["arms"][arm] = arm_forward_check(arm, row, device, args.out)
    result["direct_loss_equivalence"] = direct_loss_check(None, device)
    result["general_initial"] = general_initial_check(device, args.out)
    result["all_checks_passed"] = all([
        result["direct_loss_equivalence"]["allclose"],
        result["general_initial"]["delta_T_zero"],
        result["general_initial"]["Y_final_equals_Y_Res"],
        result["general_initial"]["aux_proj_zero"],
        *[
            (a["delta_equals_single_exp"] and a["warped_corr_equals_warpedX_times_delta"]
             and not a["aux_proj_bias_present"] and a["net0_bias_present"]
             and a["output_finite"] and 0 <= a["output_min"] <= a["output_max"] <= 1
             and a["total_params"] == exm.TOTAL_PARAMS
             and a["trainable_params"] == exm.TRAINABLE_PARAMS
             and a["head_params"] == exm.HEAD_PARAMS
             and a["aux_proj_params"] == exm.AUX_PROJ_PARAMS)
            for a in result["arms"].values()
        ],
    ])
    (args.out / "acceptance_controls.json").write_text(json.dumps(result, indent=2, default=json_default) + "\n")
    print("ALL_CHECKS_PASSED", result["all_checks_passed"], flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=2, default=json_default)[:6000])
    print(json.dumps(result["arms"], indent=2, default=json_default)[:8000])


if __name__ == "__main__":
    main()
