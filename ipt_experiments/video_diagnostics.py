"""Observe a fixed validation center without sampling or calling the model again."""

import json
import math

import numpy as np
import torch

from .evaluation import _psnr_from_sse
from .training import _atomic_json, _save_checkpoint, sha256


def scheduled(epoch):
    return epoch in (1, 5, 10, 20, 30, 40) or (epoch > 40 and epoch % 20 == 0)


def identity_metrics(source, output, gt, mask):
    # Output is the clamped float32 validation prediction. Work in gray levels.
    x = np.rint(source * 255).astype(np.float64)
    raw = output.astype(np.float64) * 255
    y = np.rint(output * 255).astype(np.float64)
    residual = np.abs(raw - x)

    def psnr(array):
        return (
            _psnr_from_sse(float(np.square((array - gt)[mask]).sum()), int(mask.sum()))
            if mask.any()
            else None
        )

    return dict(
        input_blind_psnr=psnr(x),
        output_blind_psnr=psnr(y),
        float_blind_psnr=psnr(raw),
        blind_mean_abs_residual=float(residual[mask].mean()) if mask.any() else None,
        normal_mean_abs_residual=float(residual[~mask].mean()) if (~mask).any() else None,
        blind_uint8_changed_ratio=float((x[mask] != y[mask]).mean()) if mask.any() else None,
    )


@torch.no_grad()
def record(root, epoch, model, sample, gradients):
    directory = root / "diagnostics"
    path = directory / "epoch1_parameters.pt"
    params = {name: p.detach().cpu() for name, p in model.named_parameters()}
    if epoch == 1:
        _save_checkpoint(path, params)
        delta = 0.0
    else:
        first = json.loads((directory / "E001.json").read_text())
        if first["reference_sha256"] != sha256(path) or first["image"] != sample["image"]:
            raise ValueError("Changed identity diagnostic reference")
        initial = torch.load(path, map_location="cpu", weights_only=True)
        delta = math.sqrt(sum((p.double() - initial[k]).square().sum().item() for k, p in params.items()))
    _atomic_json(
        directory / f"E{epoch:03d}.json",
        dict(
            epoch=epoch,
            **sample,
            parameter_delta_l2=delta,
            reference_sha256=sha256(path),
            gradient_norm_max=max(r["gradient_norm"] for r in gradients),
            abnormal_gradient=False,
            nonfinite=not math.isfinite(delta),
        ),
    )
