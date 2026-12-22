from __future__ import annotations

import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def _image_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    return sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda path: _natural_key(path.relative_to(root)),
    )


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return image.astype(np.float32) / 255.0


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)


def _pad_to_patch(image: np.ndarray, patch_size: int) -> np.ndarray:
    height, width = image.shape[-2:]
    pad_h, pad_w = max(0, patch_size - height), max(0, patch_size - width)
    if not pad_h and not pad_w:
        return image
    mode = "reflect" if height > 1 and width > 1 else "edge"
    return np.pad(
        image,
        ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        mode=mode,
    )


class PairedFrameDataset(Dataset):
    """Read the formal MTRC ``{split}_blur`` / ``{split}_sharp`` tree."""

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        patch_size: int = 0,
        frame_count: int = 5,
        sequence: bool = False,
        minimum_frame_size: int = 1,
        training_mask: bool = False,
    ) -> None:
        self.root = Path(data_root)
        self.split = split
        self.patch_size = int(patch_size) if split == "train" else 0
        self.frame_count = int(frame_count)
        self.sequence = sequence
        self.training_mask = training_mask
        if training_mask:
            if split != "train" or not sequence or frame_count != 5:
                raise ValueError("Static+flash supervision requires five-frame training")
            self.mask_cache = {}
        self.minimum_frame_size = int(minimum_frame_size)
        if self.sequence and (self.frame_count < 1 or self.frame_count % 2 == 0):
            raise ValueError(f"Sequence frame_count must be a positive odd number, got {self.frame_count}")
        self.blur_root = self.root / f"{split}_blur"
        self.sharp_root = self.root / f"{split}_sharp"
        blur_files = _image_files(self.blur_root)
        sharp_files = {p.relative_to(self.sharp_root): p for p in _image_files(self.sharp_root)}

        missing = [
            p.relative_to(self.blur_root)
            for p in blur_files
            if p.relative_to(self.blur_root) not in sharp_files
        ]
        if missing:
            sample = ", ".join(str(p) for p in missing[:5])
            raise FileNotFoundError(
                f"{len(missing)} blurred frames have no sharp target under {self.sharp_root}: {sample}"
            )
        self.pairs = [(path, sharp_files[path.relative_to(self.blur_root)]) for path in blur_files]
        if not self.pairs:
            raise ValueError(f"No paired images found in {self.blur_root} and {self.sharp_root}")

        self.sequences: dict[str, list[tuple[Path, Path]]] = {}
        if self.sequence:
            for pair in self.pairs:
                relative = pair[0].relative_to(self.blur_root)
                self.sequences.setdefault(str(relative.parent), []).append(pair)
            self.pairs = []
            self.sequence_windows = []
            radius = self.frame_count // 2
            for name, pairs in sorted(self.sequences.items()):
                pairs.sort(key=lambda pair: _natural_key(pair[0].name))
                from .manifest import continuous

                continuous([blur for blur, _ in pairs])
                for start in range(max(0, len(pairs) - self.frame_count + 1)):
                    center = start + radius
                    self.sequence_windows.append((name, center, pairs[start : start + self.frame_count]))
            if not self.sequence_windows:
                raise ValueError(
                    f"No complete {self.frame_count}-frame temporal windows found under {self.blur_root}"
                )
        else:
            self.sequence_windows = []

    def __len__(self) -> int:
        return len(self.sequence_windows) if self.sequence else len(self.pairs)

    def _crop_pair(self, inputs: list[np.ndarray], target: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        if any(image.shape != target.shape for image in inputs):
            raise ValueError(
                f"Paired sequence/input/target shapes differ: {[image.shape for image in inputs]} vs {target.shape}"
            )
        if min(target.shape) < self.minimum_frame_size:
            raise ValueError(
                f"Frames must be at least {self.minimum_frame_size}x{self.minimum_frame_size}; "
                f"got {target.shape}"
            )
        if not self.patch_size:
            return inputs, target
        patch = self.patch_size
        inputs = [_pad_to_patch(image, patch) for image in inputs]
        target = _pad_to_patch(target, patch)
        height, width = target.shape
        top = random.randint(0, height - patch)
        left = random.randint(0, width - patch)
        inputs = [image[top : top + patch, left : left + patch] for image in inputs]
        target = target[top : top + patch, left : left + patch]
        if random.random() < 0.5:
            inputs = [np.fliplr(image) for image in inputs]
            target = np.fliplr(target)
        if random.random() < 0.5:
            inputs = [np.flipud(image) for image in inputs]
            target = np.flipud(target)
        return inputs, target

    def __getitem__(self, index: int):
        if self.sequence:
            sequence_name, center_index, window = self.sequence_windows[index]
            inputs = [_read_gray(blur) for blur, _ in window]
            target = _read_gray(window[self.frame_count // 2][1])
            name = f"{sequence_name}/{window[self.frame_count // 2][0].name}"
            if self.training_mask:
                from .evaluation import _ground_truth_blind_mask

                relative = Path(name)
                mask_root = self.root / "train_mask"
                if not (mask_root / sequence_name / "blind_pixel_coords.csv").is_file():
                    raise FileNotFoundError(f"Missing training mask for {name}")
                inputs.append(
                    _ground_truth_blind_mask(
                        mask_root, relative, relative.name, *target.shape, self.mask_cache
                    )
                )
            inputs, target = self._crop_pair(inputs, target)
            mask = (_to_tensor(inputs.pop()),) if self.training_mask else ()
            return (torch.stack([_to_tensor(image) for image in inputs]), _to_tensor(target), name, *mask)

        blur_path, sharp_path = self.pairs[index]
        noisy, target = _read_gray(blur_path), _read_gray(sharp_path)
        inputs, target = self._crop_pair([noisy], target)
        return (
            _to_tensor(inputs[0]),
            _to_tensor(target),
            str(blur_path.relative_to(self.blur_root)).replace("\\", "/"),
        )
