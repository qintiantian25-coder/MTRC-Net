import csv

import cv2
import numpy as np

from evaluation import evaluate as formal_metrics
from ipt_experiments.evaluation import evaluate_predictions
from ipt_experiments.settings import Paths


def _write_gray(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image.astype(np.uint8))


def _paths(root):
    return Paths(
        profile="test",
        project_root=root,
        formal_root=root,
        archive_root=None,
        results_root=root / "results",
        dataset_root=root / "dataset",
        stage1_checkpoint=root / "stage1.pt",
        trcm_init_checkpoint=root / "init.pt",
        stage2_checkpoint=root / "stage2.pt",
    )


def test_general_evaluation_matches_formal_image_and_blind_metrics(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    target = np.full((16, 16), 100, dtype=np.uint8)
    source = np.full((16, 16), 80, dtype=np.uint8)
    prediction = np.full((16, 16), 110, dtype=np.uint8)
    relative = "seq/frame_000.png"
    _write_gray(dataset_root / "test_blur" / relative, source)
    _write_gray(dataset_root / "test_sharp" / relative, target)
    _write_gray(tmp_path / "predictions" / relative, prediction)
    mask_dir = dataset_root / "test_mask" / "seq"
    mask_dir.mkdir(parents=True)
    with (mask_dir / "blind_pixel_coords.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y"))
        writer.writerows((x, y) for y in range(4, 11) for x in range(4, 11))
    (mask_dir / "flash_pixel_coords.csv").write_text(
        "frame_name,x,y\nframe_000.png,2,2\n", encoding="utf-8"
    )

    outputs = evaluate_predictions(
        "exp01_bpcnet", tmp_path / "predictions", paths,
        dataset_root=dataset_root, checkpoint_id="checkpoint-a",
    )

    with outputs["full_precision_csv"].open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["psnr"]) == formal_metrics.calculate_psnr(target, prediction)
    assert float(row["ssim"]) == formal_metrics.calculate_ssim(target, prediction)
    assert int(row["blind_count"]) == 50
    assert float(row["blind_operable_rate_5"]) == 0
    assert float(row["blind_operable_rate_10"]) == 0
    assert float(row["blind_operable_rate_20"]) == 100
    assert int(row["interior_count"]) > 0
    assert int(row["boundary_count"]) > 0
    with outputs["pooled_csv"].open(encoding="utf-8", newline="") as stream:
        pooled = {row["region"]: row for row in csv.DictReader(stream)}
    assert float(pooled["full"]["pooled_psnr"]) == formal_metrics.calculate_psnr(target, prediction)
    assert "blind_operable_rate_20" in outputs["markdown"].read_text(encoding="utf-8")

    distinct = evaluate_predictions(
        "exp01_bpcnet", tmp_path / "predictions", paths,
        dataset_root=dataset_root, checkpoint_id="checkpoint-b",
    )
    assert distinct["full_precision_csv"] != outputs["full_precision_csv"]


def test_evaluation_rejects_missing_centers_and_wrong_q30_count(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    _write_gray(dataset_root / "val_blur" / "seq" / "frame.png", np.zeros((16, 16), np.uint8))
    _write_gray(dataset_root / "val_sharp" / "seq" / "frame.png", np.zeros((16, 16), np.uint8))
    (dataset_root / "val_mask" / "seq").mkdir(parents=True)
    predictions = tmp_path / "predictions"
    _write_gray(predictions / "seq" / "extra.png", np.zeros((16, 16), np.uint8))

    try:
        evaluate_predictions("exp03_edvr", predictions, paths, split="val", dataset_root=dataset_root)
    except ValueError as error:
        assert "coverage mismatch" in str(error)
    else:
        raise AssertionError("Expected incomplete prediction coverage to fail")

    _write_gray(predictions / "seq" / "frame.png", np.zeros((16, 16), np.uint8))
    try:
        evaluate_predictions(
            "exp03_edvr", predictions, paths, split="val", dataset_root=dataset_root,
            expected_samples=461,
        )
    except ValueError as error:
        assert "expected 461" in str(error)
    else:
        raise AssertionError("Expected a Q30 sample-count mismatch to fail")


def test_evaluation_requires_formal_blind_coordinate_file(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    relative = "seq/frame.png"
    image = np.zeros((16, 16), dtype=np.uint8)
    _write_gray(dataset_root / "test_blur" / relative, image)
    _write_gray(dataset_root / "test_sharp" / relative, image)
    _write_gray(tmp_path / "predictions" / relative, image)
    (dataset_root / "test_mask" / "seq").mkdir(parents=True)

    try:
        evaluate_predictions(
            "exp01_bpcnet", tmp_path / "predictions", paths, dataset_root=dataset_root
        )
    except FileNotFoundError as error:
        assert "blind-pixel coordinate" in str(error)
    else:
        raise AssertionError("Expected missing blind-pixel coordinates to fail")
