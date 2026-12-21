import csv

from ipt_experiments.settings import Paths
from ipt_experiments.tables import evaluate_table_ix, write_measured_evaluation_index


def _paths(root):
    return Paths(
        profile="test",
        project_root=root,
        formal_root=root,
        archive_root=None,
        results_root=root / "results",
        dataset_root=root / "data",
        stage1_checkpoint=root / "stage1.pt",
        trcm_init_checkpoint=root / "init.pt",
        stage2_checkpoint=root / "stage2.pt",
    )


def test_evaluation_index_lists_measured_rows_only(tmp_path):
    paths = _paths(tmp_path)
    eval_dir = paths.results_root / "evaluation" / "dataset"
    eval_dir.mkdir(parents=True)
    (eval_dir / "paper_format.csv").write_text(
        "sequence,images,psnr,ssim,blind_mae,blind_rmse,blind_psnr\n"
        "AVERAGE,2,31.25,0.9,3,4,36\n",
        encoding="utf-8",
    )

    output = write_measured_evaluation_index(paths)

    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert "UNCONFIGURED" not in output.read_text(encoding="utf-8")


def test_motion_group_table_pools_regions_and_requires_all_manifest_sequences(tmp_path):
    paths = _paths(tmp_path)
    baseline = tmp_path / "spatial_res.csv"
    manifest = tmp_path / "motion.csv"
    header = (
        "sequence,full_sse,full_count,blind_sse,blind_count,"
        "interior_sse,interior_count,depth_ge6_sse,depth_ge6_count\n"
    )
    baseline.write_text(
        header
        + "seq_a,100,100,20,10,10,5,4,2\n"
        + "seq_b,200,100,40,10,20,5,8,2\n",
        encoding="utf-8",
    )
    methods = {
        "spatial_res": baseline,
        "learned_direct": tmp_path / "learned_direct.csv",
        "edvr": tmp_path / "edvr.csv",
        "basicvsrpp": tmp_path / "basicvsrpp.csv",
        "mtrc_net": tmp_path / "mtrc.csv",
    }
    improved = (
        header
        + "seq_a,50,100,10,10,5,5,2,2\n"
        + "seq_b,100,100,20,10,10,5,4,2\n"
    )
    for method, path in methods.items():
        if method != "spatial_res":
            path.write_text(improved, encoding="utf-8")
    manifest.write_text(
        "sequence,motion_group\nseq_a,low\nseq_b,high\n",
        encoding="utf-8",
    )

    output = evaluate_table_ix(
        paths,
        motion_manifest=manifest,
        method_csvs=methods,
    )

    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 * 2 * 4
    mtrc_full = next(
        row for row in rows
        if row["method"] == "mtrc_net" and row["motion_group"] == "low" and row["region"] == "full"
    )
    assert float(mtrc_full["psnr"]) > float(mtrc_full["baseline_psnr"])


def test_motion_group_table_rejects_missing_required_method(tmp_path):
    paths = _paths(tmp_path)
    baseline = tmp_path / "spatial_res.csv"
    manifest = tmp_path / "motion.csv"
    baseline.write_text(
        "sequence,full_sse,full_count,blind_sse,blind_count,"
        "interior_sse,interior_count,depth_ge6_sse,depth_ge6_count\n"
        "seq_a,100,100,20,10,10,5,4,2\n",
        encoding="utf-8",
    )
    manifest.write_text("sequence,motion_group\nseq_a,low\n", encoding="utf-8")

    try:
        evaluate_table_ix(paths, manifest, {"spatial_res": baseline})
    except ValueError as error:
        assert "missing required methods" in str(error)
    else:
        raise AssertionError("Expected incomplete Table IX methods to fail")
