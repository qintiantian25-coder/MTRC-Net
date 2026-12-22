"""Center-frame supervision for the two opt-in video experiments."""

import torch


def region_balanced_l1(prediction, target, mask, lambda_normal=1.0):
    if prediction.shape != target.shape or mask.shape != target.shape or target.ndim != 4:
        raise ValueError("Expected matching BCHW predictions, targets and center masks")
    if mask.dtype != torch.bool:
        raise ValueError("Expected a binary boolean center mask")
    error = (prediction.float() - target.float()).abs().flatten(1)
    blind = mask.flatten(1)
    counts = blind.sum(1)
    normal = error.shape[1] - counts

    def mean(region, pixels):
        return (error.masked_fill(~region, 0).sum(1) / pixels.clamp_min(1).float()).mean()

    lb, ln = mean(blind, counts), mean(~blind, normal)
    loss = lb + lambda_normal * ln
    return loss, dict(
        loss_total=loss.detach().item(),
        loss_blind=lb.detach().item(),
        loss_normal=ln.detach().item(),
        blind_pixel_count=counts.sum().item(),
        normal_pixel_count=normal.sum().item(),
    )


def epoch_metrics(records):
    result = {}
    for key in records[0]:
        total = sum(r[key] for r in records)
        result[key] = total if key.endswith("_count") else total / len(records)
    blind = result["blind_pixel_count"]
    result["blind_pixel_ratio"] = blind / (blind + result["normal_pixel_count"])
    return result
