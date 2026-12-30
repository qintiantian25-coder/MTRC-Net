"""Metric and mask helpers shared by training, validation and evaluation."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np

from evaluation import evaluate as formal_metrics


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read grayscale image: {path}")
    return image


def _ground_truth_blind_mask(
    mask_root: Path,
    relative: Path,
    frame_name: str,
    height: int,
    width: int,
    mask_cache: dict[str, tuple[np.ndarray | None, dict[str, list[tuple[int, int]]]]],
) -> np.ndarray:
    sequence = relative.parent.as_posix()
    if sequence == ".":
        sequence = "001"
    if sequence not in mask_cache:
        mask_dir = mask_root / sequence
        mask_cache[sequence] = (
            formal_metrics.load_blind_coords(mask_dir / "blind_pixel_coords.csv"),
            formal_metrics.load_flash_map(mask_dir / "flash_pixel_coords.csv"),
        )
    blind_coords, flash_map = mask_cache[sequence]
    points: list[tuple[int, int]] = []
    if blind_coords is not None:
        for x, y in blind_coords:
            if 0 <= x < width and 0 <= y < height:
                points.append((int(x), int(y)))
    points.extend((x, y) for x, y in flash_map.get(frame_name, []) if 0 <= x < width and 0 <= y < height)
    mask = np.zeros((height, width), dtype=bool)
    if points:
        coords = np.unique(np.asarray(points, dtype=np.int32), axis=0)
        mask[coords[:, 1], coords[:, 0]] = True
    return mask


def _psnr_from_sse(squared_error: float, count: int) -> float:
    if count == 0:
        return float("nan")
    mse = squared_error / count
    return 10.0 * math.log10(255.0**2 / max(mse, 1e-12))


def _region_masks(blind: np.ndarray) -> dict[str, np.ndarray]:
    from models.mtrc_net import blind_region_gate_np

    interior, depth, _ = blind_region_gate_np(blind.astype(np.float32))
    return {
        "full": np.ones_like(blind, dtype=bool),
        "blind": blind,
        "interior": interior,
        "depth_2_4": blind & (depth >= 2) & (depth < 4),
        "depth_4_6": blind & (depth >= 4) & (depth < 6),
        "depth_ge6": blind & (depth >= 6),
        "boundary": blind & ~interior,
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
