import csv

import cv2
import numpy as np
import pytest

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


def _sequence(root, image, names=range(5)):
    for i in names:
        for kind in ("sharp", "blur"):
            _write_gray(root / f"test_{kind}" / f"seq/frame_{i:03}.png", image)


def test_general_evaluation_matches_formal_image_and_blind_metrics(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    target = np.full((16, 16), 100, dtype=np.uint8)
    source = np.full((16, 16), 80, dtype=np.uint8)
    prediction = np.full((16, 16), 110, dtype=np.uint8)
    _sequence(dataset_root, target)
    relative = "seq/frame_002.png"
    _write_gray(dataset_root / "test_blur" / relative, source)
    _write_gray(dataset_root / "test_sharp" / relative, target)
    _write_gray(tmp_path / "predictions" / relative, prediction)
    mask_dir = dataset_root / "test_mask" / "seq"
    mask_dir.mkdir(parents=True)
    with (mask_dir / "blind_pixel_coords.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y"))
        writer.writerows((x, y) for y in range(4, 11) for x in range(4, 11))
    (mask_dir / "flash_pixel_coords.csv").write_text("frame_name,x,y\nframe_002.png,2,2\n", encoding="utf-8")

    outputs = evaluate_predictions(
        "exp01_bpcnet",
        tmp_path / "predictions",
        paths,
        dataset_root=dataset_root,
        checkpoint_id="checkpoint-a",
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
        "exp01_bpcnet",
        tmp_path / "predictions",
        paths,
        dataset_root=dataset_root,
        checkpoint_id="checkpoint-b",
    )
    assert distinct["full_precision_csv"] != outputs["full_precision_csv"]


def test_evaluation_rejects_missing_centers_and_wrong_q30_count(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    _sequence(dataset_root, np.zeros((16, 16), np.uint8))
    mask = dataset_root / "test_mask/seq"
    mask.mkdir(parents=True)
    (mask / "blind_pixel_coords.csv").write_text("x,y\n1,2\n")
    predictions = tmp_path / "predictions"
    _write_gray(predictions / "seq" / "extra.png", np.zeros((16, 16), np.uint8))
    with pytest.raises(ValueError, match="Only test"):
        evaluate_predictions("exp03_edvr", predictions, paths, split="val")
    with pytest.raises(ValueError, match="coverage mismatch"):
        evaluate_predictions("exp03_edvr", predictions, paths)
    with pytest.raises(ValueError, match="expected 461"):
        evaluate_predictions("exp03_edvr", predictions, paths, expected_samples=461)


def test_evaluation_requires_formal_blind_coordinate_file(tmp_path):
    paths = _paths(tmp_path)
    dataset_root = paths.dataset_root
    relative = "seq/frame_002.png"
    image = np.zeros((16, 16), dtype=np.uint8)
    _sequence(dataset_root, image)
    _write_gray(dataset_root / "test_blur" / relative, image)
    _write_gray(dataset_root / "test_sharp" / relative, image)
    _write_gray(tmp_path / "predictions" / relative, image)
    (dataset_root / "test_mask" / "seq").mkdir(parents=True)

    try:
        evaluate_predictions("exp01_bpcnet", tmp_path / "predictions", paths, dataset_root=dataset_root)
    except FileNotFoundError as error:
        assert "blind-pixel coordinate" in str(error)
    else:
        raise AssertionError("Expected missing blind-pixel coordinates to fail")


def test_pooled_and_image_means_and_strict_blind_pooling(tmp_path):
    paths = _paths(tmp_path)
    root = paths.dataset_root
    image = np.full((16, 16), 30, np.uint8)
    _sequence(root, image, range(6))
    folder = root / "test_mask/seq"
    folder.mkdir(parents=True)
    (folder / "blind_pixel_coords.csv").write_text("x,y\n1,1\n")
    (folder / "flash_pixel_coords.csv").write_text("frame_name,x,y\nframe_003.png,3,3\n")
    for i, error in enumerate((5, 20), 2):
        _write_gray(tmp_path / f"pred/seq/frame_{i:03}.png", image + error)
    outputs = evaluate_predictions("exp", tmp_path / "pred", paths)
    with outputs["paper_csv"].open() as stream:
        average = list(csv.DictReader(stream))[-1]
    with outputs["pooled_csv"].open() as stream:
        full = next(csv.DictReader(stream))
    assert float(average["psnr"]) != float(full["pooled_psnr"])
    assert float(average["blind_mae"]) == 15
    assert float(average["blind_operable_rate_5"]) == 0
    assert float(average["blind_operable_rate_20"]) == pytest.approx(100 / 3)


def test_tiny_component_is_boundary_even_at_depth_two():
    from ipt_experiments.evaluation import _region_masks

    mask = np.zeros((16, 16), bool)
    mask[3:6, 3:6] = True
    regions = _region_masks(mask)
    assert regions["boundary"].sum() == 9
    assert not regions["interior"].any()
    assert regions["depth_2_4"].sum() == 1


def test_severity_manifest_uses_shared_gt_and_all_461_ids(tmp_path):
    from dataclasses import replace

    from ipt_experiments import manifest

    paths = replace(
        _paths(tmp_path),
        block_v1_root=tmp_path,
        severity_root=tmp_path / "test_severity",
    )
    image = np.ones((12, 12), np.uint8)
    _sequence(tmp_path, image, range(465))
    for q in manifest.SEVERITIES:
        root = paths.severity_root / q
        mask = root / "test_mask/seq"
        mask.mkdir(parents=True)
        (mask / "blind_pixel_coords.csv").write_text("x,y\n1,1\n")
        (root / "test_blur").symlink_to(tmp_path / "test_blur")
        rows = manifest.test_manifest(paths, q)
        assert len(rows) == 461
        assert rows[0]["gt_path"] == str(tmp_path / "test_sharp/seq/frame_002.png")
        assert q in rows[0]["input_path"] and q in rows[0]["mask_path"]
        assert manifest.ids(rows) == [f"seq/frame_{i:03}.png" for i in range(2, 463)]


@pytest.mark.parametrize("indices", [[0, 1, 3, 4, 5], [0, 1, 1, 2, 3], [0, 2, 1, 3, 4]])
def test_invalid_temporal_indices(tmp_path, indices):
    from ipt_experiments.manifest import continuous

    with pytest.raises(ValueError, match="Duplicate"):
        continuous([tmp_path / f"frame{i}.png" for i in indices])


def test_trcm_never_falls_back_to_latest(tmp_path):
    from ipt_experiments.evaluation import evaluate_experiment

    paths = _paths(tmp_path)
    exp = dict(model="trcm", variant="point_sampling")
    paths.stage1_checkpoint.touch()
    paths.trcm_init_checkpoint.touch()
    folder = paths.run(exp) / "model_stage2"
    folder.mkdir(parents=True)
    (folder / "latest.pt").touch()
    (folder / "model_best.pt").touch()
    with pytest.raises(FileNotFoundError, match="model_best_blockv1_trc"):
        evaluate_experiment("exp05", exp, paths, "Q30")


def test_unconfirmed_real_bit_depth_is_rejected(tmp_path):
    from ipt_experiments import manifest

    seq = tmp_path / "real/s"
    seq.mkdir(parents=True)
    for i in range(5):
        assert cv2.imwrite(str(seq / f"{i}.png"), np.ones((16, 16), np.uint16))
    with pytest.raises(ValueError, match="bit depth"):
        manifest.build(seq.parent, None, None, "real_ir")


def test_general_all_eight_columns_match_original_evaluator(tmp_path, monkeypatch):
    import sys

    paths = _paths(tmp_path)
    root = paths.dataset_root
    rng = np.random.default_rng(2026)
    clean = rng.integers(30, 220, (48, 64), dtype=np.uint8)
    _sequence(root, clean, range(7))
    folder = root / "test_mask/seq"
    folder.mkdir(parents=True)
    (folder / "blind_pixel_coords.csv").write_text("x,y\n1,1\n2,2\n")
    (folder / "flash_pixel_coords.csv").write_text("frame_name,x,y\nframe_002.png,3,4\nframe_003.png,1,1\n")
    for i, error in enumerate((4, 10, 21), 2):
        _write_gray(tmp_path / f"pred/seq/frame_{i:03}.png", clean + error)
    measured = evaluate_predictions("test", tmp_path / "pred", paths)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--output",
            str(tmp_path / "pred"),
            "--save",
            str(tmp_path / "reference"),
            "--gt",
            str(root / "test_sharp"),
            "--input",
            str(root / "test_blur"),
            "--mask",
            str(root / "test_mask"),
        ],
    )
    formal_metrics.main()
    with (tmp_path / "reference/test_blind_summary_by_seq.csv").open() as f:
        reference = list(csv.DictReader(f))[-1]
    with measured["paper_csv"].open() as f:
        average = list(csv.DictReader(f))[-1]
    precision = dict(psnr=4, ssim=6, blind_mae=6, blind_rmse=6, blind_psnr=4)
    precision.update({f"blind_operable_rate_{t}": 2 for t in (5, 10, 20)})
    for metric, digits in precision.items():
        assert round(float(average[metric]), digits) == float(reference[metric])
