"""Five-frame test manifest construction for Block-v1 and General datasets."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2

from .data import _image_files

SEVERITIES = ("Q06", "Q12", "Q18", "Q30")


def continuous(frames):
    indices = []
    for frame in frames:
        match = re.fullmatch(r"(.*?)(\d+)([^\d]*)", frame.stem)
        if not match:
            raise ValueError(f"Cannot verify numeric frame order: {frame}")
        indices.append((match[1], int(match[2]), match[3]))
    for left, right in zip(indices, indices[1:]):
        if right != (left[0], left[1] + 1, left[2]):
            raise ValueError(f"Duplicate, missing or unordered frames in {frames[0].parent}: {left}, {right}")


def validate_mask(folder, names, shape):
    blind = folder / "blind_pixel_coords.csv"
    flash = folder / "flash_pixel_coords.csv"
    if not blind.is_file():
        raise FileNotFoundError(f"Missing blind-pixel coordinate file: {blind}")
    for path in (blind, flash):
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = {"x", "y"} | ({"frame_name"} if path == flash else set())
            if not fields.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing coordinate fields: {path}")
            for row in reader:
                if not (0 <= int(row["x"]) < shape[1] and 0 <= int(row["y"]) < shape[0]):
                    raise ValueError(f"Out-of-range mask coordinate in {path}: {row}")
                if path == flash and Path(row["frame_name"]).name not in names:
                    raise ValueError(f"Unknown flash frame in {path}: {row}")
    return str(blind), str(flash) if flash.exists() else ""


def build(blur, sharp, masks, severity, expected=None, *, check_images=True):
    sequences = defaultdict(list)
    for path in _image_files(blur):
        relative = path.relative_to(blur)
        if sharp and (len(relative.parts) != 2 or path.suffix != ".png"):
            raise ValueError(f"Expected <sequence>/<frame>.png: {path}")
        sequences[relative.parent.as_posix()].append(path)
    if sharp:
        gt = {p.relative_to(sharp) for p in _image_files(sharp)}
        inputs = {p.relative_to(blur) for files in sequences.values() for p in files}
        if inputs != gt:
            raise ValueError(f"GT/input ID mismatch: {sorted(inputs ^ gt)[:5]}")
    rows = []
    for seq, files in sequences.items():
        continuous(files)
        if len(files) < 5:
            raise ValueError(f"Short sequence: {seq}")
        shape = None
        for frame in files if check_images else files[:1]:
            for path in [frame, sharp / seq / frame.name] if sharp else [frame]:
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
                if image is None or (shape and image.shape != shape):
                    raise ValueError(f"Corrupt or inconsistent frame size: {path}")
                if image.dtype.name != "uint8":
                    raise ValueError(f"Unconfirmed input bit depth {image.dtype}: {path}")
                shape = image.shape
        mask, flash = validate_mask(masks / seq, {p.name for p in files}, shape) if masks else ("", "")
        content = hashlib.sha256()
        if check_images:
            for path in [
                *files,
                *([sharp / seq / f.name for f in files] if sharp else []),
                *([Path(f) for f in (mask, flash) if f]),
            ]:
                with path.open("rb") as source:
                    content.update(hashlib.file_digest(source, "sha256").digest())
        for i in range(2, len(files) - 2):
            frame = files[i]
            rows.append(
                dict(
                    sequence=seq,
                    center_frame=frame.name,
                    sequence_sha256=content.hexdigest(),
                    previous_2=str(files[i - 2]),
                    previous_1=str(files[i - 1]),
                    next_1=str(files[i + 1]),
                    next_2=str(files[i + 2]),
                    input_path=str(frame),
                    gt_path=str(sharp / seq / frame.name) if sharp else "",
                    mask_path=mask,
                    flash_path=flash,
                    severity=severity,
                    image=frame.relative_to(blur).as_posix(),
                )
            )
    if not rows or (expected is not None and len(rows) != expected):
        raise ValueError(f"{severity}: found {len(rows)} centers, expected {expected or 'nonempty'}")
    return rows


def ids(rows):
    return [row["image"] for row in rows]


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
