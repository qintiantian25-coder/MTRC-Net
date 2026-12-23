"""Single source of five-frame test IDs, independent of the model."""

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2

from .data import _image_files
from .settings import TABLE_MATRIX_CONFIG, load_experiment_config, load_toml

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
        raise FileNotFoundError(f"Missing formal blind-pixel coordinate file: {blind}")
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
        # Detect data changes at the same paths, including non-centre inputs.
        content = hashlib.sha256()
        if check_images:
            for path in [
                *files,
                *([sharp / seq / f.name for f in files] if sharp else []),
                *(Path(f) for f in (mask, flash) if f),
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


def test_manifest(paths, target):
    if target == "real_ir":
        if not paths.real_ir_root:
            raise ValueError("Configure real_ir_root (directory containing the real sequences)")
        return build(paths.real_ir_root, None, None, target)
    if target == "general":
        root = paths.general_root
        return build(root / "test_blur", root / "test_sharp", root / "test_mask", target)
    if target not in SEVERITIES:
        raise ValueError(f"Unknown test target {target}")
    expected = load_toml(TABLE_MATRIX_CONFIG)["protocols"]["block_v1_expected_centers"]
    if load_experiment_config().get("verification_only"):
        expected = 1
    sharp = paths.block_v1_root / "test_sharp"
    root = paths.severity_root / target
    rows = build(root / "test_blur", sharp, root / "test_mask", target, expected)
    # Every severity must match the shared, independently sorted GT tree, including the edges.
    reference = defaultdict(list)
    for path in _image_files(sharp):
        reference[path.parent.name].append(path.relative_to(sharp).as_posix())
    if ids(rows) != [name for files in reference.values() for name in files[2:-2]]:
        raise ValueError("Center IDs differ from shared test_sharp")
    return rows


def check_training(paths, exp):
    root = paths.dataset_root
    if (
        paths.general_root
        and paths.block_v1_root
        and paths.general_root.resolve() == paths.block_v1_root.resolve()
    ):
        raise ValueError("General and Block-v1 must have distinct roots")
    if "test_severity" in root.resolve().parts:
        raise ValueError("Severity data cannot be used for training")
    if exp.get("phase3_id"):
        # Protect against linked directories and files crossing split boundaries.
        used = {}
        for split in ("train", "val"):
            for part in ("blur", "sharp", "mask"):
                folder = root / f"{split}_{part}"
                for path in folder.rglob("*"):
                    if path.is_symlink() and path.is_dir():
                        raise ValueError(f"Untracked nested training directory: {path}")
                    if path.is_file():
                        stat = path.stat()
                        if used.setdefault((stat.st_dev, stat.st_ino), split) != split:
                            raise ValueError(f"Overlapping train/validation data: {path}")
        for folder in [
            root / "test_sharp",
            *(paths.severity_root / q / part for q in SEVERITIES for part in ("test_blur", "test_mask")),
        ]:
            for path in folder.rglob("*"):
                if path.is_file():
                    stat = path.stat()
                    if (stat.st_dev, stat.st_ino) in used:
                        raise ValueError(f"Overlapping training and test data: {path}")
    seen = set()
    for split in ("train", "val"):
        for part in ("blur", "sharp", "mask"):
            path = (root / f"{split}_{part}").resolve()
            if (
                path in seen
                or path == (root / f"test_{part}").resolve()
                or "test_severity" in path.parts
                or path.name.startswith("test_")
            ):
                raise ValueError(f"Overlapping or test path in training: {path}")
            seen.add(path)
        if exp["model"] == "trcm" or exp.get("loss") == "region_balanced_l1" or exp.get("phase3_id"):
            rows = build(
                root / f"{split}_blur",
                root / f"{split}_sharp",
                root / f"{split}_mask",
                split,
                check_images=False,
            )
            if (
                exp.get("loss") == "region_balanced_l1"
                and paths.training_dataset == "general"
                and not all(row["flash_path"] for row in rows)
            ):
                raise FileNotFoundError(f"Missing General flash_pixel_coords.csv for {split}")
