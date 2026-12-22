"""Shared validation windows and the two existing dataset-specific statistics."""

import math
from pathlib import Path

import numpy as np
import torch

from . import manifest
from .data import _read_gray, _to_tensor
from .models import image_output


class ValidationFrames(torch.utils.data.Dataset):
    def __init__(self, root, video):
        self.mask_root = root / "val_mask"
        self.rows = manifest.build(
            root / "val_blur", root / "val_sharp", self.mask_root, "val", check_images=False
        )
        self.video = video

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        def read(key):
            return _to_tensor(_read_gray(Path(row[key])))

        x = (
            torch.stack([read(k) for k in ("previous_2", "previous_1", "input_path", "next_1", "next_2")])
            if self.video
            else read("input_path")
        )
        return x, read("gt_path"), row["image"]


@torch.inference_mode()
def validate(model, loader, device, dataset, generator=None, diagnostic=None):
    from .evaluation import _ground_truth_blind_mask, _psnr_from_sse, formal_metrics

    if dataset not in ("general", "block_v1"):
        raise ValueError(dataset)
    model.eval()
    if generator is not None:
        generator.eval()
    cache, psnr, seen = {}, [], []
    full_abs = full_sse = blind_abs = blind_sse = 0.0
    full_count = blind_count = 0
    for inputs, target, names in loader:
        inputs = inputs.to(device, non_blocking=True)
        pred = image_output(model(inputs))
        if generator is not None:
            pred = pred + generator(pred, inputs)
        if pred.shape != target.shape or not torch.isfinite(pred).all():
            raise ValueError(f"Invalid validation prediction: {names}")
        for index, (name, output, label) in enumerate(zip(names, pred, target)):
            seen.append(name)
            raw = output[0].float().clamp(0, 1).cpu().numpy()
            gt = np.rint(label[0].numpy() * 255).astype(np.uint8)
            if dataset == "general":
                restored = np.rint(raw * 255).astype(np.uint8)
                score = formal_metrics.calculate_psnr(gt, restored)
                if math.isfinite(score):
                    psnr.append(score)
            else:
                restored = raw.astype(np.float64) * 255
            error = restored.astype(np.float64) - gt
            mask = _ground_truth_blind_mask(
                loader.dataset.mask_root, Path(name), Path(name).name, *gt.shape, cache
            )
            if diagnostic is not None and name == loader.dataset.rows[0]["image"]:
                from .video_diagnostics import identity_metrics

                source = inputs[index, 2, 0].cpu().numpy()
                diagnostic.update(image=name, **identity_metrics(source, raw, gt, mask))
            blind = error[mask]
            full_abs += float(np.abs(error).sum())
            full_sse += float(np.square(error).sum())
            full_count += error.size
            blind_abs += float(np.abs(blind).sum())
            blind_sse += float(np.square(blind).sum())
            blind_count += blind.size
    if not seen or seen != manifest.ids(loader.dataset.rows) or not blind_count:
        raise ValueError("Validation requires every center exactly once and nonempty blind labels")
    if dataset == "general":
        if not psnr:
            raise ValueError("No finite General validation PSNR")
        full_psnr = float(np.mean(psnr))
        blind_psnr = formal_metrics.blind_psnr_from_stats(blind_abs, blind_sse, blind_count)
    else:
        full_psnr = _psnr_from_sse(full_sse, full_count)
        blind_psnr = _psnr_from_sse(blind_sse, blind_count)
    # Preserve the original full-image MAE scale [0,1]. Blind MAE and RMSE use grayscale units.
    mae = full_abs / (255 * full_count)
    return dict(
        val_full_mae=mae,
        val_full_psnr=full_psnr,
        val_blind_mae=blind_abs / blind_count,
        val_blind_rmse=math.sqrt(blind_sse / blind_count),
        val_blind_psnr=blind_psnr,
        val_blind_count=blind_count,
        val_centers=len(seen),
        val_mae=mae,
        val_psnr=full_psnr,
    )
