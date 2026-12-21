import csv

from ipt_experiments.settings import Paths
from ipt_experiments.tables import generate_table_templates


def test_requested_table_slots_are_emitted_without_fabricated_values(tmp_path):
    paths = Paths(
        profile="test",
        project_root=tmp_path,
        formal_root=tmp_path,
        archive_root=None,
        results_root=tmp_path / "results",
        dataset_root=tmp_path / "data",
        stage1_checkpoint=tmp_path / "stage1.pt",
        trcm_init_checkpoint=tmp_path / "init.pt",
        stage2_checkpoint=tmp_path / "stage2.pt",
    )
    counts = generate_table_templates(paths)

    assert counts == {"I": 32, "II": 16, "IV": 20, "V": 12, "VIII": 24, "IX": 3}
    for table, count in (("i", 32), ("ii", 16), ("iv", 20), ("v", 12), ("viii", 24)):
        with (paths.results_root / "tables" / f"table_{table}.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        assert all(row["value"] == "" and row["status"] == "UNCONFIGURED" for row in rows)


def test_template_generation_preserves_existing_table_ix_results(tmp_path):
    paths = Paths(
        profile="test",
        project_root=tmp_path,
        formal_root=tmp_path,
        archive_root=None,
        results_root=tmp_path / "results",
        dataset_root=tmp_path / "data",
        stage1_checkpoint=tmp_path / "stage1.pt",
        trcm_init_checkpoint=tmp_path / "init.pt",
        stage2_checkpoint=tmp_path / "stage2.pt",
    )
    generate_table_templates(paths)
    table_path = paths.results_root / "tables" / "table_ix.csv"
    measured = (
        "motion_group,baseline_experiment,experiment,metric,sequences,"
        "baseline_value,target_value,gain\n"
        "high,baseline,exp01_bpcnet,mae,4,0.2,0.1,0.1\n"
    )
    table_path.write_text(measured, encoding="utf-8")

    generate_table_templates(paths)

    assert table_path.read_text(encoding="utf-8") == measured
