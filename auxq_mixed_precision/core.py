"""Final Block AUX-Q inference policies: original FP32, FP32-FAST and C1/C2/C3.

Only runtime operator precision and, for FP32-FAST / mixed policies, removal of
source-audited dead branches (under paper_fill) are changed.  Model weights stay
FP32 in memory and on disk; weights, structure, thresholds and fusion are not
modified.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from common.determinism import set_global_determinism
from ipt_experiments import exp16_aux as e16
from ipt_experiments import exp16_matched as exm
from ipt_experiments.training import sha256
sha256_file = sha256
from inference.mtrc_inference import infer_window
from models.stage3_trcm import CH_DELTA

WS = Path("/root/Qtt/MTRC-IPT-PaperFinalization-20261226")
FINAL_RUN = Path("/root/Qtt/MTRC-IPT-Results/exp16_aux/20261224T161242Z-0027e64/runs/exp16_aux_q")
FINAL_CFG = FINAL_RUN / "inference.cfg"
FINAL_CKPT = FINAL_RUN / "model_stage2/model_best_blockv1_trc.pt"
FINAL_SHA = "10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a"
VAL_MANIFEST = Path("/root/Qtt/MTRC-IPT-Results/exp15/runs/20261224T041224Z-0027e64/evaluation/val/manifest.csv")
VAL_MANIFEST_SHA = "2e453532ada35d1c434a9ea943094dcbd553a264f4e4026d8b384da3c4ca7612"
Q30_MANIFEST = Path(
    "/root/Qtt/MTRC-IPT-Results/manifests/Q30/40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c.csv")
Q30_MANIFEST_SHA = "5efef08dff4de7e5dd46bef937634602da0b6badeee0f7089d36cb13c7c93e72"
Q30_MANIFEST_DIGEST = "40a0e60d6c7505745e838a1f608c46adf63abe170f0c1e9ecf2698a0bbcaf14c"
SEALED_Q30_FLOAT = Path(
    "/root/Qtt/MTRC-IPT-Results/final_test/20261225T103327Z-0027e64/"
    "evaluation/predictions/exp16_aux_q/Q30/float")
BASICVSRPP_REF_RUN = Path(
    "/root/Qtt/MTRC-IPT-Results/runs/exp14_basicvsrpp_block/basicvsrpp/block_v1/standard/"
    "ipt-phase3-20261223T043959Z-12a4f64")

ORIGINAL = "original_fp32"
FP32_FAST = "FP32_FAST"
C1 = "C1_FP16_TRUNK"
C2 = "C2_BF16_TRUNK"
C3 = "C3_BF16_TRUNK_NBRFEAT"
MIXED_POLICIES = (C1, C2, C3)
ALL_POLICIES = (ORIGINAL, FP32_FAST, C1, C2, C3)
MIXED_DTYPE = {C1: torch.float16, C2: torch.bfloat16, C3: torch.bfloat16}
POLICY_TRUNK_MIXED = {ORIGINAL: False, FP32_FAST: False, C1: True, C2: True, C3: True}
POLICY_NBR_MIXED = {ORIGINAL: False, FP32_FAST: False, C1: False, C2: False, C3: True}
POLICY_DESCRIPTIONS = {
    ORIGINAL: "Original untouched MTRCNet.forward via infer_window(original_fp32); FP32/TF32-off.",
    FP32_FAST: "Independent FP32 fast path skipping source-audited dead branches under paper_fill; all active ops FP32; exact equivalence required on all 316 val centers.",
    C1: "FP16 autocast on IMAN feature_extractor/MMAR_blocks/d_conv and MGDF feature_extractor/MMAR_blocks/mgdf_f_conv1/mgdf_d_conv on the shared FP32-FAST active path; all other ops FP32.",
    C2: "BF16 autocast on the same trunk scope as C1; all other ops FP32.",
    C3: "BF16 autocast on trunk (same as C2) plus 4-neighbor feature_extractor/SRB_blocks; neighbor blind_res_conv1+detect_net, center Res/IBPD, probability warp, Q/D/V/trc_head/fusion all FP32.",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def no_amp():
    return torch.autocast("cuda", enabled=False)


def load_final_model(device="cuda:0"):
    """Load the locked final Block AUX-Q model; verify identity and weights."""
    st = set_global_determinism(1234)
    require(not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
            and torch.get_float32_matmul_precision() == "highest", "TF32 must be off")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA/BF16 required")
    require(sha256(FINAL_CKPT) == FINAL_SHA, "Final AUX-Q checkpoint changed")
    cfg, model = e16.load(str(FINAL_CFG), str(FINAL_CKPT), FINAL_SHA, "aux_q")
    require(cfg.detect_mode == "detect", "Unexpected detect_mode")
    require(model.mtrc_fusion_mode == "paper_fill" and model.mtrc_detect_threshold == 0.5,
            "Unexpected fusion/threshold")
    rn = model.restoration_network
    trcm = rn.trcm_module
    require(rn.candidate_reliability == "aux_q" and trcm.sampling_mode == "dense"
            and trcm.explicit_differences and trcm.reconstruction_mode == "residual"
            and not rn.trcm_zero_motion_flow, "Wrong final AUX-Q mechanism flags")
    ident = exm.identity(model)
    require(ident["frozen_sha256"] == exm.BLOCK_FROZEN_SHA256, "Frozen identity mismatch")
    require(ident["res_sha256"] == exm.BLOCK_RES_SHA256, "Res identity mismatch")
    require(ident["buffers_sha256"] == exm.BLOCK_BUFFERS_SHA256, "Buffers identity mismatch")
    ndt = sum(p.numel() for p in model.parameters())
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require((ndt, ntr) == (exm.TOTAL_PARAMS, exm.TRAINABLE_PARAMS), "Parameter count mismatch")
    require(sum(p.numel() for p in rn.trc_head.parameters()) == exm.HEAD_PARAMS, "Head count mismatch")
    require(sum(p.numel() for p in rn.trc_head.aux_proj.parameters()) == exm.AUX_PROJ_PARAMS, "Aux count mismatch")
    require(all(p.dtype == torch.float32 for p in model.parameters()), "Non-FP32 model weights")
    require(all(p.dtype == torch.float32 for p in model.buffers()), "Non-FP32 model buffers")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return cfg, model, st, ident


def precision_state():
    return dict(
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    )


@torch.no_grad()
def _neighbor_probabilities_c3(rn, x):
    """C3 neighbor probability path: feature_extractor+SRB BF16, IBPD head FP32."""
    from models.candidate_reliability import NEIGHBORS

    for module in (rn.feature_extractor, rn.SRB_blocks, rn.blind_res_conv1, rn.detect_net):
        module.eval()
        if any(p.requires_grad for p in module.parameters()):
            raise RuntimeError("C3 requires frozen spatial branch and IBPD")
    if x.shape[1:3] != (1, 5):
        raise ValueError("Expected five grayscale frames")
    dtype = MIXED_DTYPE[C3]
    source = x.new_zeros(x.shape)
    for t in NEIGHBORS:
        frame = x[:, :, t:t + 1]
        with torch.autocast("cuda", dtype=dtype):
            initial = feat = rn.feature_extractor(frame)
            fw = None
            for block in rn.SRB_blocks:
                feat, fw = block(feat, fw, initial)
        with torch.autocast("cuda", enabled=False):
            fw32 = fw.float()
            prob = rn.detect_net(rn.relu(rn.blind_res_conv1(fw32)), frame[:, :, 0])
            source[:, :, t] = prob
    return source


def fast_forward_aux_q(model, x, policy):
    """Shared FP32-FAST / mixed active forward under paper_fill for final AUX-Q.

    Source-audited dead branches skipped (only for paper_fill final output):
      - IMAN f_conv/f_Y and a_conv/anchor_D (not consumed in stage-2 inference)
      - BRNet F_all=feature_extractor(x) and anchor=a_conv(F_all) (unused in paper_fill)
      - BRNet r_conv(KR) (TRCM.forward ignores KR)
      - BRNet raw_blind_res/blind_gate/base alpha-beta/scale/final_blind_mask/y_trc/base_fill
        (overridden/unused by MTRCNet._paper_fusion for paper_fill)
    """
    require(policy in (FP32_FAST, C1, C2, C3), f"Not a fast-path policy: {policy}")
    require(model.mtrc_fusion_mode == "paper_fill", "Fast path only supports paper_fill")
    rn = model.restoration_network
    iman = model.degradation_learning_network
    trcm = rn.fdf_trc
    require(rn.candidate_reliability == "aux_q" and trcm.sampling_mode == "dense"
            and trcm.explicit_differences and trcm.reconstruction_mode == "residual"
            and not rn.trcm_zero_motion_flow, "Fast path supports final AUX-Q only")
    mixed = POLICY_TRUNK_MIXED[policy]
    dtype = MIXED_DTYPE.get(policy)
    T = int(trcm.num_seq)

    with torch.inference_mode():
        # 1) IMAN active dependency path (F, KD, f); f_conv/a_conv skipped.
        if mixed:
            with torch.autocast("cuda", dtype=dtype):
                F = iman.feature_extractor(x)
                F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
                Fw_iman = None
                f = None
                for blk in iman.MMAR_blocks:
                    F, Fw_iman, f = blk(F, Fw_iman, f, F0_c)
                Fw_iman = rearrange(Fw_iman, "b (c t) h w -> b c t h w", t=T, c=iman.dim // T)
                KD = iman.d_conv(Fw_iman)
        else:
            with no_amp():
                F = iman.feature_extractor(x)
                F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
                Fw_iman = None
                f = None
                for blk in iman.MMAR_blocks:
                    F, Fw_iman, f = blk(F, Fw_iman, f, F0_c)
                Fw_iman = rearrange(Fw_iman, "b (c t) h w -> b c t h w", t=T, c=iman.dim // T)
                KD = iman.d_conv(Fw_iman)

        # 2) Neighbor-frame Spatial Res + IBPD probabilities.
        if policy == C3:
            with no_amp():
                rn._neighbor_probs = _neighbor_probabilities_c3(rn, x)
        else:
            with no_amp():
                from models.candidate_reliability import neighbor_probabilities
                rn._neighbor_probs = neighbor_probabilities(rn, x)

        # 3) Center Spatial Res branch in FP32 (Y_Res anchor).
        with no_amp():
            x_c = x[:, :, T // 2:T // 2 + 1, :, :]
            F_c = rn.feature_extractor(x_c)
            F0_c_res = F_c
            Fw_res = None
            for blk in rn.SRB_blocks:
                F_c, Fw_res = blk(F_c, Fw_res, F0_c_res)
            res_feat = rn.relu(rn.res_conv1(Fw_res))
            res = rn.res_conv2(rn.upsample(res_feat))

        # 4) MGDF/TRCM trunk (BF16/FP16 autocast scope per policy); outputs cast FP32.
        if mixed:
            F_in = F.float()
            f_in = f.float()
            KD_in = KD.float()
            with torch.autocast("cuda", dtype=dtype):
                F_g = rn.mgdf_feature_extractor(torch.cat([x, F_in], dim=1))
                F0_c_g = F_g[:, :, T // 2:T // 2 + 1, :, :]
                Fw_g = None
                f_g = rn.mgdf_f_conv1(f_in)
                KD_g = rn.mgdf_d_conv(KD_in)
                for blk in rn.mgdf_MMAR_blocks:
                    F_g, Fw_g, f_g = blk(F_g, Fw_g, f_g, F0_c_g, KD_g)
            f_g32 = f_g.float()
        else:
            with no_amp():
                F_g = rn.mgdf_feature_extractor(torch.cat([x, F], dim=1))
                F0_c_g = F_g[:, :, T // 2:T // 2 + 1, :, :]
                Fw_g = None
                f_g = rn.mgdf_f_conv1(f)
                KD_g = rn.mgdf_d_conv(KD)
                for blk in rn.mgdf_MMAR_blocks:
                    F_g, Fw_g, f_g = blk(F_g, Fw_g, f_g, F0_c_g, KD_g)
            f_g32 = f_g

        # 5) f_conv2/f_conv3, warps, unfold, D/V/Q, trc_head/aux_proj, candidate delta_T: FP32.
        with no_amp():
            f_X_initial = rn.f_conv2(f_g32)
            _, warped_X_pre = rn.bwarp(x, f_X_initial)
            feat_to_cat = torch.cat(
                [f_g32, warped_X_pre, x[:, :, T // 2:T // 2 + 1, :, :].repeat([1, 1, T, 1, 1])], dim=1)
            f_X_final = rn.f_conv3(feat_to_cat)
            f_X_final = rn._prepare_fx(f_X_final)
            _, warped_X = rn.bwarp(x, f_X_final)
            fdf_output = rn.fdf(warped_X, None)
            # center IBPD path (blind_res_conv1 + detect_net); dead gate/res branch skipped.
            blind_feat = rn.relu(rn.blind_res_conv1(Fw_res))
            center_frame = x[:, :, x.shape[2] // 2, :, :]
            blind_detect = rn.detect_net(blind_feat.detach(), center_frame.detach())

        # 6) MTRCNet caches and paper_fill fusion, exactly as MTRCNet.forward.
        model._bv1_cache = dict(
            blind_detect=blind_detect, res=res,
            delta_T=rn._trc_delta, delta_T_res=rn._res_baseline,
            direct=rn._trc_direct,
        )
        fused = model._paper_fusion()
        require(fused is not None, "paper_fill fusion failed")
        out = dict(
            Y_final=fused["Y_final"], output=fused["Y_final"],
            Y_Res=fused["Y_Res"], delta_T=fused["delta_T"],
            B_pred=fused["B_pred"], M_b=fused["M_b"],
            blind_detect=blind_detect, res=res,
            fdf_output=fdf_output, Y_candidate=rn._trc_candidate,
            warped_X=warped_X, flow=f_X_final,
            Y_direct=fused.get("Y_direct"),
        )
        return out


def infer_policy(model, xg, cfg, policy):
    """Run one 5-frame window [1,1,5,H,W] with policy; returns unified output dict."""
    require(policy in ALL_POLICIES, f"Unknown policy {policy}")
    if policy == ORIGINAL:
        return infer_window(model, xg, "original_fp32", cfg)
    return fast_forward_aux_q(model, xg, policy)


def output_active_arrays(out):
    """Extract comparable active outputs as float32 CPU numpy arrays."""
    keys = ("Y_final", "Y_Res", "delta_T", "B_pred", "M_b", "blind_detect", "res")
    arr = {}
    for k in ("Y_final", "Y_Res", "delta_T", "B_pred", "M_b", "blind_detect", "res"):
        v = out.get(k)
        if v is not None:
            arr[k] = v.detach().float().cpu().numpy().astype(np.float32)
    if "fdf_output" in out and out["fdf_output"] is not None:
        arr["Y_candidate"] = out["fdf_output"].detach().float().cpu().numpy().astype(np.float32)
    elif "Y_candidate" in out and out["Y_candidate"] is not None:
        arr["Y_candidate"] = out["Y_candidate"].detach().float().cpu().numpy().astype(np.float32)
    return arr


class Capture:
    """Hooks capturing key valid candidate representations for any policy."""
    def __init__(self, model):
        self.model = model
        self.rn = model.restoration_network
        self.data = {}
        self.handles = []

    def _head_pre(self, mod, args, kwargs):
        x_trc = args[0] if args else kwargs.get("x")
        aux = args[1] if len(args) > 1 else kwargs.get("aux")
        if x_trc is not None:
            x_trc = x_trc.detach()
            self.data["x_trc"] = x_trc
            if x_trc.shape[1] == 72:
                self.data["D"] = x_trc[:, :36]
                self.data["V"] = x_trc[:, 36:]
        if aux is not None:
            self.data["Q"] = aux.detach()

    def _head_post(self, mod, args, out):
        self.data["head_out"] = out.detach() if torch.is_tensor(out) else out

    def _fdf_pre(self, mod, args):
        if args:
            self.data["warped_X"] = args[0].detach()

    def _detect_post(self, mod, inp, out):
        self.probs.append(out.detach())

    def __enter__(self):
        self.probs = []
        self.data = {"probs": self.probs}
        self.handles = [
            self.rn.trc_head.register_forward_pre_hook(self._head_pre, with_kwargs=True),
            self.rn.trc_head.register_forward_hook(self._head_post),
            self.rn.fdf_trc.register_forward_pre_hook(self._fdf_pre),
            self.rn.detect_net.register_forward_hook(self._detect_post),
        ]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def snapshot(self, out):
        """Collect active captures + last-state tensors after one forward."""
        d = {}
        for k in ("x_trc", "D", "V", "Q", "warped_X", "head_out"):
            if k in self.data and self.data[k] is not None:
                d[k] = self.data[k]
        if "probs" in self.data:
            d["neighbor_probs"] = [p for p in self.data["probs"][:4]]
            d["center_prob"] = self.data["probs"][4] if len(self.data["probs"]) > 4 else None
        last = getattr(self.rn.fdf_trc, "last", {}) or {}
        for k in ("fx", "delta_scale", "warped_corr", "x_raw", "s_final", "log_q", "c_base", "aux_input"):
            if k in last and last[k] is not None:
                d[k] = last[k].detach()
        if self.rn._trc_candidate is not None:
            d["trc_candidate"] = self.rn._trc_candidate.detach()
        if self.rn._res_baseline is not None:
            d["res_baseline"] = self.rn._res_baseline.detach()
        if self.rn._trc_delta is not None:
            d["trc_delta"] = self.rn._trc_delta.detach()
        if out is not None:
            for k in ("Y_final", "Y_Res", "delta_T", "B_pred", "M_b", "blind_detect", "res"):
                if out.get(k) is not None:
                    d["out_" + k] = out[k].detach()
        return d


def state_tensor_hashes(model):
    """Hash parameter and buffer tensors (CPU bytes) for identity checks."""
    import hashlib
    ph = hashlib.sha256()
    bh = hashlib.sha256()
    for n, p in model.named_parameters():
        ph.update(n.encode()); ph.update(p.detach().cpu().numpy().tobytes())
    for n, b in model.named_buffers():
        bh.update(n.encode()); bh.update(b.detach().cpu().numpy().tobytes())
    return dict(parameters_sha256=ph.hexdigest(), buffers_sha256=bh.hexdigest())
