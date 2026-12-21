from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def reconstruction_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError(f"Validation shape mismatch {prediction.shape} and {target.shape}")
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Non-finite validation prediction")
    prediction = prediction.detach().float().clamp(0, 1)
    target = target.detach().float().clamp(0, 1)
    mse = F.mse_loss(prediction, target).item()
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    mae = F.l1_loss(prediction, target).item()
    return {"psnr": psnr, "mae": mae}
