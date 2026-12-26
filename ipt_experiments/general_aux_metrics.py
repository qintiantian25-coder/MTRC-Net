"""Single-forward measurements for Exp10 validation and sealed evaluation."""

import math
from collections import Counter
from contextlib import contextmanager

import numpy as np
import torch

from inference.mtrc_inference import infer_window
from models.model import backwarp_valid_mask
from training.train_blockv1 import Trainer_BlockV1
from . import evaluation as official
from .paired_outputs import masks_for
from .phase4_init import require, tensor_hash
from .phase4_data import Frames
from .training import _atomic_json

LOSS_KEYS = ("val_L_TRC", "L_target", "L_zero")


def uint8(x):
    return np.rint(x * 255).astype(np.uint8)


def general_row(name, raw, gt, blind):
    metric = official.formal_metrics
    pred = uint8(raw)
    err = pred.astype(np.float64) - gt
    a = np.abs(err[blind])
    n = a.size
    sse = float(a @ a)
    absolute = float(a.sum())
    row = dict(
        image=name,
        sequence=name.split("/")[0],
        psnr=float(metric.calculate_psnr(gt, pred)),
        ssim=float(metric.calculate_ssim(gt, pred)),
        full_count=err.size,
        full_sse=float(np.square(err).sum()),
        blind_count=n,
        blind_abs_sum=absolute,
        blind_sse=sse,
        blind_mae=absolute / n if n else None,
        blind_rmse=math.sqrt(sse / n) if n else None,
        blind_psnr=metric.blind_psnr_from_stats(absolute, sse, n) if n else None,
    )
    for t in metric.BLIND_OPERABLE_THRESHOLDS:
        tag = metric.threshold_tag(t)
        hits = int((a < t).sum())
        row[f"blind_hits_{tag}"] = hits
        row[f"blind_operable_rate_{tag}"] = 100 * hits / n if n else None
    return row


def general_summary(records):
    summary = official._aggregate_paper_rows(records)
    for r in summary:
        batch = (
            records if r["sequence"] == "AVERAGE" else [x for x in records if x["sequence"] == r["sequence"]]
        )
        for k in ("full_sse", "full_count", "blind_sse", "blind_count", "blind_abs_sum"):
            r[k] = math.fsum(x[k] for x in batch) if not k.endswith("count") else sum(x[k] for x in batch)
        r["full_pooled_psnr"] = official._psnr_from_sse(r["full_sse"], r["full_count"])
    return summary


def tensor_stats(t):
    if t is None:
        return None
    x = t.detach().float()
    q = [float(v) for v in np.quantile(x.cpu().numpy().reshape(-1), [0.01, 0.5, 0.99])]
    return dict(
        shape=list(x.shape),
        mean=float(x.mean().item()),
        std=float(x.std(unbiased=False).item()) if x.numel() > 1 else 0.0,
        abs_mean=float(x.abs().mean().item()),
        abs_max=float(x.abs().max().item()),
        min=float(x.min().item()),
        max=float(x.max().item()),
        quantiles_01_50_99=q,
    )


def activation_summary(t):
    if t is None:
        return None
    x = t.detach().float()
    zero = (x == 0).float()
    dims = (0, *range(2, x.ndim))
    per_ch = zero.mean(dim=dims)
    return dict(
        shape=list(x.shape),
        zero_frac=float(zero.mean().item()),
        mean=float(x.mean().item()),
        std=float(x.std(unbiased=False).item()) if x.numel() > 1 else 0.0,
        max=float(x.max().item()),
        per_channel_zero_frac=[float(v) for v in per_ch.cpu().tolist()],
        fully_zero_channels=int((per_ch >= 1.0).sum().item()),
        active_channels=int((per_ch < 1.0).sum().item()),
    )


def last_conv_summary(z, bias):
    if z is None:
        return None
    zf = z.detach().float()
    if bias is None:
        b = torch.zeros((1,), device=zf.device, dtype=zf.dtype)
    else:
        b = bias.detach().float().reshape(1, -1, 1, 1)
    content = zf - b
    bias_abs = float(b.abs().mean().item())
    content_abs = float(content.abs().mean().item())
    out_abs = float(zf.abs().mean().item())
    return dict(
        z_mean=float(zf.mean().item()),
        z_std=float(zf.std(unbiased=False).item()) if zf.numel() > 1 else 0.0,
        z_abs_mean=out_abs,
        content_abs_mean=content_abs,
        bias_abs_mean=bias_abs,
        bias_share=bias_abs / (bias_abs + content_abs + 1e-12),
        bias_over_output_abs_mean=bias_abs / (out_abs + 1e-12),
    )


@contextmanager
def capture_head_activations(model):
    sink = {}
    head = model.restoration_network.trc_head

    def h_relu1(mod, inp, out):
        sink["relu1"] = activation_summary(out)

    def h_relu2(mod, inp, out):
        sink["relu2"] = activation_summary(out)

    def h_last(mod, inp, out):
        sink["last_conv"] = last_conv_summary(out, getattr(mod, "bias", None))

    handles = [
        head.net[1].register_forward_hook(h_relu1),
        head.net[3].register_forward_hook(h_relu2),
        head.net[4].register_forward_hook(h_last),
    ]
    try:
        yield sink
    finally:
        for h in handles:
            h.remove()


def photometric_summary(model):
    rn = model.restoration_network
    trcm = rn.trcm_module
    last = getattr(trcm, "last", {}) or {}
    fx = last.get("fx")
    delta = last.get("delta_scale")  # already exp(fx[:,3:4]), single exp
    cb = last.get("c_base")
    sf = last.get("s_final")
    wc = last.get("warped_corr")
    out = dict(
        delta_scale=tensor_stats(delta),
        c_base=tensor_stats(cb),
        s_final=tensor_stats(sf),
        warped_corr=tensor_stats(wc),
        fx_ch3_raw_scale=tensor_stats(fx[:, 3:4] if fx is not None else None),
        single_exp_max_abs_diff=None,
    )
    if fx is not None and delta is not None:
        out["single_exp_max_abs_diff"] = float(
            (delta - torch.exp(fx[:, 3:4])).abs().max().item())
    q = last.get("aux_input")
    if q is not None:
        qf = q.detach().float()
        out["aux_q"] = dict(
            **tensor_stats(qf),
            nonzero_frac=float((qf != 0).float().mean().item()),
            active_channels=int((qf.amax(dim=(0, 2, 3)) != 0).sum().item()),
        )
    else:
        out["aux_q"] = None
    if hasattr(rn, "effective_fx") and rn.effective_fx is not None:
        fx_eff = rn.effective_fx
        out["zero_flow_max_abs"] = float(fx_eff[:, :2].abs().max().item())
    return out


def advanced_diagnostics(model, out, valid, gt, blind, activations=None):
    d = diagnostics(model, out, valid, gt, blind)
    d["activations"] = dict(activations or {})
    dt = out["delta_T"].detach().float()
    d["delta_T"] = tensor_stats(dt)
    if blind is not None:
        m = blind.bool()
        d["delta_T_blind"] = tensor_stats(dt[m]) if m.any() else None
        d["delta_T_nonblind"] = tensor_stats(dt[~m]) if (~m).any() else None
    d["photometric"] = photometric_summary(model)
    return d


class PaperLoss:
    # Do not instantiate the legacy trainer. Its constructor creates other optimizers.
    def __init__(self, cfg):
        self.config = cfg

    def __call__(self, out, gt, blind):
        value = Trainer_BlockV1._paper_trc_loss(
            self, out["delta_T"].float(), out["res"].float(), gt.float(), blind.float()
        )
        parts = self._bv1_last_parts
        require(parts["n_OmegaT"] + parts["n_Omega_bar_T"] == gt.numel(), "Partial supervision")
        return value, dict(
            val_L_TRC=float(value.detach()), L_target=parts["L_target"], L_zero=parts["L_zero"]
        )


@contextmanager
def geometry(model):
    captured = {}

    def record(module, inputs):
        require(inputs[0].shape[1] == 72, "Expected dense TRCM")
        captured["valid"] = inputs[0][:, 36:].detach()

    handle = model.restoration_network.trc_head.register_forward_pre_hook(record)
    try:
        yield captured
    finally:
        handle.remove()


def diagnostics(model, out, valid, gt, blind):
    # No changes to forward or supervision. A fixed eight-pixel outer rim is descriptive only.
    pred = out["Y_final"].float()
    res = out["Y_Res"].float()
    gate = out["M_b"].bool()
    d = out["delta_T"].float().abs()
    y = (pred - gt).abs()
    edge = torch.ones_like(blind)
    edge[..., 8:-8, 8:-8] = False
    fx = model.restoration_network.trcm_module.last["fx"].detach()
    flow = fx[:, :2].transpose(1, 2).flatten(0, 1)
    inbounds = backwarp_valid_mask(flow).reshape(gt.shape[0], 5, *gt.shape[-2:])

    def mean(t, m):
        v = t.masked_select(m)
        return float(v.float().mean()) if v.numel() else None

    def frac(n, den):
        return float(n / den) if den else None

    tp = int((gate & blind).sum())
    changed = pred != res
    stats = dict(
        delta_abs=float(d.mean()),
        blind_delta_abs=mean(d, blind),
        normal_delta_abs=mean(d, ~blind),
        blind_changed=mean(changed, blind),
        normal_changed=mean(changed, ~blind),
        normal_abs_change=mean((pred - res).abs(), ~blind),
        valid_fraction=float(valid.float().mean()),
        no_candidate_fraction=float((~valid.bool().any(1)).float().mean()),
        precision=frac(tp, int(gate.sum())),
        recall=frac(tp, int(blind.sum())),
        iou=frac(tp, int((gate | blind).sum())),
    )
    for name, zone in (("edge", edge), ("center", ~edge)):
        stats.update(
            {
                name + "_mae": mean(y, zone),
                name + "_valid": mean(valid, zone),
                name + "_out_of_bounds": mean(~inbounds.bool(), zone),
            }
        )
    return stats


def check_output(out):
    for k in ("res", "Y_Res", "delta_T", "Y_final", "M_b", "B_pred", "blind_detect"):
        t = out[k]
        require(t.dtype == torch.float32 and torch.isfinite(t).all(), f"Invalid FP32 {k}")
    require(torch.equal(out["Y_Res"], out["res"].clamp(0, 1)), "Invalid Spatial Res")
    require(
        torch.equal(out["Y_final"], (out["Y_Res"] + out["M_b"] * out["delta_T"]).clamp(0, 1)),
        "Invalid fusion",
    )


def raw_image(x):
    return x[0, 0].cpu().numpy()


@torch.inference_mode()
def _region_sums(raw, gt, masks):
    err = raw.astype(np.float64) * 255.0 - gt.astype(np.float64)
    err2 = np.square(err)
    return {k: (int(m.sum()), float(err2[m].sum(dtype=np.float64))) for k, m in masks.items()}


def validate(model, cfg, rows, device, out_dir, initial=False):
    model.eval()
    loss = PaperLoss(cfg)
    scores = []
    baseline = []
    sums = Counter()
    fixed = {}
    region_regions = ("full", "blind", "interior", "depth_2_4", "depth_4_6",
                      "depth_ge6", "boundary", "non_blind")
    region_acc = {r: {"spatial_n": 0, "spatial_sse": 0.0,
                      "full_n": 0, "full_sse": 0.0} for r in region_regions}
    region_per_image = []
    ds = Frames(rows)
    for i in range(len(ds)):
        x, y, mask, name = ds[i]
        x, y, mask = [v.unsqueeze(0).to(device) for v in (x, y, mask)]
        act_sink = {}
        if i == 0:
            with geometry(model) as cap, capture_head_activations(model) as act_sink:
                pred = infer_window(model, x, "original_fp32", cfg)
        else:
            with geometry(model) as cap:
                pred = infer_window(model, x, "original_fp32", cfg)
        check_output(pred)
        if initial:
            require(
                not torch.count_nonzero(pred["delta_T"]) and torch.equal(pred["Y_Res"], pred["Y_final"]),
                "Non-identity at initialization",
            )
        _, parts = loss(pred, y, mask)
        sums.update(parts)
        gt = uint8(raw_image(y))
        blind = raw_image(mask)
        raw_res = raw_image(pred["Y_Res"])
        raw_full = raw_image(pred["Y_final"])
        base = general_row(name, raw_res, gt, blind)
        row = general_row(name, raw_full, gt, blind)
        baseline.append(base)
        scores.append(dict(**row, **parts, spatial_blind_psnr=base["blind_psnr"]))
        masks, _ = masks_for(blind)
        rs_res = _region_sums(raw_res, gt, masks)
        rs_full = _region_sums(raw_full, gt, masks)
        for reg in region_regions:
            n_r, s_r = rs_res[reg]
            n_f, s_f = rs_full[reg]
            region_acc[reg]["spatial_n"] += n_r
            region_acc[reg]["spatial_sse"] += s_r
            region_acc[reg]["full_n"] += n_f
            region_acc[reg]["full_sse"] += s_f
            region_per_image.append(dict(
                image=name, node="spatial_res", region=reg, pixels=n_r,
                sse=s_r, psnr=official._psnr_from_sse(s_r, n_r) if n_r else None))
            region_per_image.append(dict(
                image=name, node="full", region=reg, pixels=n_f,
                sse=s_f, psnr=official._psnr_from_sse(s_f, n_f) if n_f else None))
        if i == 0:
            fixed = dict(
                image=name,
                **advanced_diagnostics(model, pred, cap["valid"], y, mask,
                                       activations=act_sink),
                frozen_outputs={k: tensor_hash(pred[k]) for k in ("Y_Res", "blind_detect", "M_b")},
                spatial_blind_psnr=base["blind_psnr"],
                net_blind_psnr=row["blind_psnr"],
            )
            if base["blind_psnr"] is not None:
                fixed["gain_db"] = row["blind_psnr"] - base["blind_psnr"]
    require([r["image"] for r in scores] == [r["image"] for r in rows], "Validation centers changed")
    summary = general_summary(scores)[-1]
    spatial = general_summary(baseline)[-1]
    require(summary["blind_count"] > 0 and math.isfinite(summary["blind_psnr"]), "Empty validation masks")
    region_summary = {}
    for reg in region_regions:
        a = region_acc[reg]
        assert a["spatial_n"] == a["full_n"], f"Unpaired region pixels: {reg}"
        ps = official._psnr_from_sse(a["spatial_sse"], a["spatial_n"]) if a["spatial_n"] else None
        pf = official._psnr_from_sse(a["full_sse"], a["full_n"]) if a["full_n"] else None
        region_summary[reg] = dict(
            pixels=a["spatial_n"],
            spatial_res_psnr=ps,
            full_psnr=pf,
            gain_db=(pf - ps) if (ps is not None and pf is not None) else None,
        )
    values = {
        ("val_full_psnr" if k == "psnr" else "val_" + k): v for k, v in summary.items() if k != "sequence"
    }
    values.update(
        {k: sums[k] / len(ds) for k in LOSS_KEYS},
        spatial_blind_psnr=spatial["blind_psnr"],
        val_spatial_blind_psnr=spatial["blind_psnr"],
        blind_gain_db=summary["blind_psnr"] - spatial["blind_psnr"],
        val_spatial_full_psnr=spatial["psnr"],
        full_gain_db=summary["psnr"] - spatial["psnr"],
        val_spatial_full_pooled_psnr=spatial["full_pooled_psnr"],
        full_pooled_gain_db=summary["full_pooled_psnr"] - spatial["full_pooled_psnr"],
        region_psnr_vs_spatial_res=region_summary,
        region_protocol="float32 prediction x255 vs uint8 GT, float64 SSE pooled PSNR; "
                        "full_gain_db/blind_gain_db above use Table-I definitions",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    official.write_csv(out_dir / "per_image.csv", scores)
    if region_per_image:
        official.write_csv(out_dir / "regions_per_image.csv", region_per_image)
    _atomic_json(out_dir / "region_summary.json", region_summary)
    _atomic_json(out_dir / "metrics.json", values)
    return values, fixed
