import csv
import json

import pytest

from ipt_experiments.settings import Paths
from ipt_experiments.tables import evaluate_table_ix, write_measured_evaluation_index
from ipt_experiments.training import sha256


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
        "sequence,images,psnr,ssim,blind_mae,blind_rmse,blind_psnr\nAVERAGE,2,31.25,0.9,3,4,36\n",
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
        "sequence,image,severity,full_sse,full_count,blind_sse,blind_count,"
        "interior_sse,interior_count,depth_ge6_sse,depth_ge6_count\n"
    )
    baseline.write_text(
        header
        + "seq_a,seq_a/002.png,Q30,100,100,20,10,10,5,4,2\n"
        + "seq_b,seq_b/002.png,Q30,200,100,40,10,20,5,8,2\n",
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
        + "seq_a,seq_a/002.png,Q30,50,100,10,10,5,5,2,2\n"
        + "seq_b,seq_b/002.png,Q30,100,100,20,10,10,5,4,2\n"
    )
    for method, path in methods.items():
        if method != "spatial_res":
            path.write_text(improved, encoding="utf-8")
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    experiment_id=method,
                    model=method,
                    git_revision="test",
                    training_dataset="block_v1",
                    checkpoint="test",
                    manifest="test",
                    protocol="fixture",
                    metrics_sha256=sha256(path),
                )
            )
        )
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
        row
        for row in rows
        if row["method"] == "mtrc_net" and row["motion_group"] == "low" and row["region"] == "full"
    )
    assert float(mtrc_full["psnr"]) > float(mtrc_full["baseline_psnr"])
    assert int(mtrc_full["centers"]) == 1
    for method in ("edvr", "basicvsrpp"):
        meta = methods[method].with_suffix(".json")
        source = json.loads(meta.read_text())
        source.update(
            training_dataset="general",
            adaptation="none",
            severity="Q30",
            test_dataset="block_v1",
            checkpoint_sha256="a" * 64,
        )
        meta.write_text(json.dumps(source))
    direct = evaluate_table_ix(paths, manifest, methods, adaptation="none")
    for method in ("edvr", "basicvsrpp"):
        meta = methods[method].with_suffix(".json")
        source = json.loads(meta.read_text())
        source.update(training_dataset="block_v1", adaptation="block_v1_finetune", checkpoint_sha256="b" * 64)
        meta.write_text(json.dumps(source))
        if method == "edvr":
            with pytest.raises(ValueError, match="adaptation"):
                evaluate_table_ix(paths, manifest, methods)
    tuned = evaluate_table_ix(paths, manifest, methods, adaptation="block_v1_finetune")
    assert tuned != direct
    assert "block_v1_finetune" in tuned.read_text() and "block_v1_finetune" not in direct.read_text()
    methods["edvr"].write_text(improved.replace("Q30", "Q12"))
    with pytest.raises(ValueError, match="requires Q30"):
        evaluate_table_ix(paths, manifest, methods)
    methods["edvr"].write_text(improved + "\n")
    with pytest.raises(ValueError, match="Unverified"):
        evaluate_table_ix(paths, manifest, methods)
    methods["edvr"].write_text(improved.replace("002.png", "003.png"))
    with pytest.raises(ValueError, match="center IDs"):
        evaluate_table_ix(paths, manifest, methods)


def test_motion_group_table_rejects_missing_required_method(tmp_path):
    paths = _paths(tmp_path)
    baseline = tmp_path / "spatial_res.csv"
    manifest = tmp_path / "motion.csv"
    baseline.write_text(
        "sequence,image,full_sse,full_count,blind_sse,blind_count,"
        "interior_sse,interior_count,depth_ge6_sse,depth_ge6_count\n"
        "seq_a,seq_a/002.png,100,100,20,10,10,5,4,2\n",
        encoding="utf-8",
    )
    manifest.write_text("sequence,motion_group\nseq_a,low\n", encoding="utf-8")

    try:
        evaluate_table_ix(paths, manifest, {"spatial_res": baseline})
    except ValueError as error:
        assert "missing required methods" in str(error)
    else:
        raise AssertionError("Expected incomplete Table IX methods to fail")


def test_no_measurements_no_paper_tables(tmp_path):
    import json

    from ipt_experiments.tables import generate_tables

    report = generate_tables(_paths(tmp_path))
    assert json.loads(report.read_text())["incomplete"]
    assert not list(tmp_path.rglob("Table_*.csv"))


def test_real_ir_adapter_verifies_ids_and_outputs(tmp_path):
    import json
    from dataclasses import replace

    from ipt_experiments.evaluation import real_metrics

    script = tmp_path / "external.py"
    # Fixture exercises the interchange contract only. No proposed metric definition.
    payload = dict.fromkeys(("R5", "R10", "R20", "R30", "R50", "LocalStd"), 0.0)
    data = dict(per_image=[dict(image="s/f.png", **payload)], pooled=payload)
    script.write_text(
        "import sys, pathlib\npathlib.Path(sys.argv[-1]).write_text(" + repr(json.dumps(data)) + ")"
    )
    paths = replace(_paths(tmp_path), real_evaluator=script)
    assert real_metrics(paths, tmp_path, [{"image": "s/f.png"}]) == payload
    with pytest.raises(ValueError, match="ID mismatch"):
        real_metrics(paths, tmp_path, [{"image": "s/other.png"}])
