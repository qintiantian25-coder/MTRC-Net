import cv2
import numpy as np

from ipt_experiments.data import PairedFrameDataset


def _write_gray(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((12, 14), value, dtype=np.uint8))


def test_paired_frame_dataset_builds_temporal_windows_and_crops(tmp_path):
    for frame in range(1, 7):
        relative = f"seq/frame_{frame:03d}.png"
        _write_gray(tmp_path / "train_blur" / relative, frame)
        _write_gray(tmp_path / "train_sharp" / relative, frame + 1)

    dataset = PairedFrameDataset(tmp_path, "train", patch_size=8, frame_count=5, sequence=True)

    assert len(dataset) == 2
    inputs, target, relative = dataset[0]
    assert tuple(inputs.shape) == (5, 1, 8, 8)
    assert tuple(target.shape) == (1, 8, 8)
    assert relative == "seq/frame_003.png"


def test_pairing_fails_explicitly_when_a_target_is_missing(tmp_path):
    _write_gray(tmp_path / "val_blur" / "seq" / "frame.png", 1)
    (tmp_path / "val_sharp" / "seq").mkdir(parents=True)

    try:
        PairedFrameDataset(tmp_path, "val")
    except FileNotFoundError as error:
        assert "no sharp target" in str(error)
    else:
        raise AssertionError("Expected missing sharp ground truth to fail")


def test_dataset_enforces_model_minimum_input_size(tmp_path):
    _write_gray(tmp_path / "val_blur" / "seq" / "frame.png", 1)
    _write_gray(tmp_path / "val_sharp" / "seq" / "frame.png", 2)
    dataset = PairedFrameDataset(tmp_path, "val", minimum_frame_size=256)

    try:
        dataset[0]
    except ValueError as error:
        assert "at least 256x256" in str(error)
    else:
        raise AssertionError("Expected the BasicVSR++ minimum input size to be enforced")
