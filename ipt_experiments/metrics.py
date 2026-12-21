from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reconstruction_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    if prediction.shape != target.shape:
        prediction = F.interpolate(prediction, size=target.shape[-2:], mode="bilinear", align_corners=False)
    prediction = prediction.detach().float().clamp(0, 1)
    target = target.detach().float().clamp(0, 1)
    mse = F.mse_loss(prediction, target).item()
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    mae = F.l1_loss(prediction, target).item()
    return {"psnr": psnr, "mae": mae}
