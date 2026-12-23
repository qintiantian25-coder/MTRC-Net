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
def validate(model, cfg, rows, device, out_dir, initial=False):
    model.eval()
    loss = PaperLoss(cfg)
    scores = []
    baseline = []
    sums = Counter()
    fixed = {}
    ds = Frames(rows)
    for i in range(len(ds)):
        x, y, mask, name = ds[i]
        x, y, mask = [v.unsqueeze(0).to(device) for v in (x, y, mask)]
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
        base = general_row(name, raw_image(pred["Y_Res"]), gt, blind)
        row = general_row(name, raw_image(pred["Y_final"]), gt, blind)
        baseline.append(base)
        scores.append(dict(**row, **parts, spatial_blind_psnr=base["blind_psnr"]))
        if i == 0:
            fixed = dict(
                image=name,
                **diagnostics(model, pred, cap["valid"], y, mask),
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
    values = {
        ("val_full_psnr" if k == "psnr" else "val_" + k): v for k, v in summary.items() if k != "sequence"
    }
    values.update(
        {k: sums[k] / len(ds) for k in LOSS_KEYS},
        spatial_blind_psnr=spatial["blind_psnr"],
        blind_gain_db=summary["blind_psnr"] - spatial["blind_psnr"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    official.write_csv(out_dir / "per_image.csv", scores)
    _atomic_json(out_dir / "metrics.json", values)
    return values, fixed
