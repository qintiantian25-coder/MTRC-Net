"""Phase 4 split boundary. Training never enumerates the parent of a split."""

from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from . import manifest
from .data import _read_gray, _to_tensor, PairedFrameDataset
from .evaluation import _ground_truth_blind_mask
from .phase4_init import require
from .provenance import training_manifests

ARCHIVE = Path("/root/Qtt/MTRC-Net_Research_Archive_20261217")
GENERAL = ARCHIVE / "data"
BLOCK = ARCHIVE / "data_block_v1"
RESULTS = Path("/root/Qtt/MTRC-IPT-Results/phase4")
TARGETS = ("general", *manifest.SEVERITIES)
KEYS = ("previous_2", "previous_1", "input_path", "next_1", "next_2")
# Relative-file SHA256 inventory of the released General train/val splits.
PIN = {
    "train": "a4f44910d4ca299bfcc01e0b3ff50e96029aa6ba35264f2b096e6a70d81c5308",
    "val": "f898f88f3c0e9114f25e3ab3db080708ba30cb3c2adff7e63bc9fa9a71caf44a",
}


def guard(folder, training=True):
    require(
        folder.is_absolute() and folder.resolve() == folder and folder.is_dir(),
        f"Missing or redirected split {folder}",
    )
    for item in folder.rglob("*"):
        require(not item.is_symlink(), f"Split symlink {item}")
        if item.is_file() and training:
            require(item.stat().st_nlink == 1, f"Hard link in General training/validation {item}")


def audit_general(root):
    require(
        not any(
            s in ("test_blur", "test_sharp", "test_mask", "test_severity") or s.startswith("data_block")
            for s in root.parts
        ),
        "Not a General training root",
    )
    for split in ("train", "val"):
        for part in ("blur", "sharp", "mask"):
            guard(root / f"{split}_{part}")
    files = training_manifests(root)
    for split in files:
        require(manifest.digest(files[split]) == PIN[split], f"Unverified General {split} files")
    require(not set(files["train"].values()).intersection(files["val"].values()), "General train/val overlap")
    rows = {
        split: manifest.build(*(root / f"{split}_{part}" for part in ("blur", "sharp", "mask")), split, n)
        for split, n in (("train", 1057), ("val", 316))
    }
    for split, batch in rows.items():
        require(all(r["flash_path"] for r in batch), f"Missing flash annotations: {split}")
        require(cv2.imread(batch[0]["gt_path"], 0).shape == (512, 640), "Unexpected General dimensions")
    return rows, files


def training_set(root, rows, patch):
    data = PairedFrameDataset(
        root, "train", patch_size=patch, sequence=True, training_mask=True, minimum_frame_size=patch
    )
    ids = [str(window[2][0].relative_to(data.blur_root)) for _, _, window in data.sequence_windows]
    require(ids == manifest.ids(rows), "Training centers differ from audited manifest")
    return data


class Frames(Dataset):
    """Five degraded inputs. GT and combined mask are returned separately for scoring."""

    def __init__(self, rows):
        self.rows = rows
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = torch.stack([_to_tensor(_read_gray(Path(row[k]))) for k in KEYS], dim=1)
        y = _to_tensor(_read_gray(Path(row["gt_path"])))
        mask = _ground_truth_blind_mask(
            Path(row["mask_path"]).parents[1],
            Path(row["image"]),
            row["center_frame"],
            *y.shape[-2:],
            self.cache,
        )
        return x, y, _to_tensor(mask), row["image"]


def final_manifests(general, block, files):
    # Called exclusively after the selected training generation is sealed.
    seen = {h for split in files.values() for f, h in split.items() if f.endswith(".png")}
    from .training import sha256

    groups = {}
    for target in TARGETS:
        base = general if target == "general" else block / "test_severity" / target
        sharp = (general if target == "general" else block) / "test_sharp"
        paths = (base / "test_blur", sharp, base / "test_mask")
        for folder in paths:
            guard(folder, training=False)
        for folder in paths[:2]:
            for path in folder.rglob("*.png"):
                require(sha256(path) not in seen, f"Training or validation frame reused for test: {path}")
        rows = manifest.build(*paths, target, 461)
        require(len(set(r["sequence"] for r in rows)) == 6, "Expected six test sequences")
        require(len(set(manifest.ids(rows))) == 461, "Duplicate test centers")
        if groups:
            require(manifest.ids(rows) == manifest.ids(groups["general"]), "Unpaired 461 test centers")
        groups[target] = rows
    return groups
