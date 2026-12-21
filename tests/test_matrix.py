from dataclasses import replace

import pytest

from ipt_experiments.scheduler import _choose_free_gpu
from ipt_experiments.settings import jobs, load_experiment_config, load_paths, targets


def test_matrix_and_overrides(tmp_path, monkeypatch):
    for name in (
        "GENERAL_ROOT",
        "BLOCK_V1_ROOT",
        "REAL_IR_ROOT",
        "CHECKPOINT_ROOT",
        "RESULTS_ROOT",
    ):
        monkeypatch.setenv("MTRC_IPT_" + name, str(tmp_path / name))
    monkeypatch.delenv("MTRC_IPT_SEVERITY_ROOT", raising=False)
    paths = load_paths()
    evaluator = tmp_path / "evaluator.py"
    evaluator.touch()
    matrix = list(jobs(paths))
    assert len(matrix) == 6
    assert len({bound.run(exp) for key, exp, bound in matrix}) == 6
    assert paths.stage1_checkpoint == tmp_path / "CHECKPOINT_ROOT/stage1_model.pt"
    assert paths.severity_root == tmp_path / "BLOCK_V1_ROOT/test_severity"
    for key, exp, bound in matrix:
        if bound.training_dataset == "general":
            assert bound.dataset_root == paths.general_root
            expected = ["general", "Q06", "Q12", "Q18", "Q30"]
            assert targets(bound, exp) == expected

            assert targets(replace(bound, real_evaluator=evaluator), exp) == [
                *expected,
                "real_ir",
            ]
        elif exp["model"] == "trcm":
            assert targets(bound, exp) == ["Q30"]
        else:
            pytest.fail("External Block-v1 training was scheduled")
    with pytest.raises(ValueError):
        paths.bind("general", "../outside")


def test_scheduler_gpu_limits(monkeypatch):
    devices = [
        dict(
            index=index,
            memory_used_mib=used,
            memory_total_mib=8000,
            utilization_percent=util,
        )
        for index, used, util in [(0, 7000, 0), (1, 0, 90), (2, 0, 0)]
    ]
    monkeypatch.setattr("ipt_experiments.scheduler.gpu_inventory", lambda: devices)
    cfg = load_experiment_config()["runtime"]
    assert _choose_free_gpu(set(), cfg, "auto") == 2
    assert _choose_free_gpu({2}, cfg, "auto") is None
    assert _choose_free_gpu(set(), cfg, "cuda:1") is None
    assert _choose_free_gpu(set(), cfg, "cuda:2") == 2


def test_launch_waits_and_keeps_independent_jobs_after_failure(monkeypatch, tmp_path):
    from ipt_experiments import scheduler

    monkeypatch.setenv("MTRC_IPT_RESULTS_ROOT", str(tmp_path))
    launched, sleeps = [], []
    gpu = dict(index=0, memory_used_mib=0, memory_total_mib=10000, utilization_percent=0)
    calls = iter([gpu, dict(gpu, utilization_percent=100)])
    monkeypatch.setattr(scheduler, "gpu_inventory", lambda: [next(calls, gpu)])
    monkeypatch.setattr(scheduler.time, "sleep", sleeps.append)

    class Worker:
        def __init__(self, command, **kwargs):
            self.pid = len(launched) + 1
            launched.append(command[command.index("--experiment") + 1])
            assert "--with-evaluation" in command

        def poll(self):
            return int(self.pid == 1)

    monkeypatch.setattr(scheduler.subprocess, "Popen", Worker)
    tasks = ["exp01_bpcnet", "exp02_wbtsn"]
    assert scheduler.launch_all(load_paths(), ids=tasks, datasets=["general"]) == 1
    assert launched == tasks and len(sleeps) == 3


def test_monitor_filters_run(tmp_path, monkeypatch, capsys):
    from ipt_experiments import cli, scheduler

    monkeypatch.setenv("MTRC_IPT_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(scheduler, "gpu_inventory", lambda: [])
    for run in ["requested-run", "other-run"]:
        folder = tmp_path / "runs/bpcnet/general/default" / run
        folder.mkdir(parents=True)
        (folder / "status.json").write_text('{"state":"failed","oom":true}')
    assert cli.main(["monitor", "--run-id", "requested-run"]) == 0
    text = capsys.readouterr().out
    assert "oom=True" in text and "requested-run" in text and "other-run" not in text


def test_general_initialization_checks_source_budget_and_verification_flag(tmp_path, monkeypatch):
    import json

    from ipt_experiments import runner

    monkeypatch.setenv("MTRC_IPT_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("MTRC_IPT_INIT_GENERAL_RUN", "reference")
    paths = load_paths().bind("block_v1", "trial")
    key = "exp03_edvr"
    with pytest.raises(ValueError, match="finetune"):
        runner.prepare(key, paths)
    target = runner.prepare(key, paths, dict(from_general_run="reference", epochs=5))
    general = paths.bind("general", "reference")
    source = runner.prepare(key, general)
    target["epochs"] = 5
    root = general.run(source)
    root.mkdir(parents=True)
    snapshot = dict(
        experiment_id=key,
        experiment=source,
        training_dataset="general",
        run_id="reference",
        verification_only=True,
    )
    (root / "config_snapshot.json").write_text(json.dumps(snapshot))
    (root / "status.json").write_text(json.dumps(dict(state="completed", sha256={"test": "digest"})))

    def check(bound, config):
        assert config == source and config["epochs"] != target["epochs"]
        return {"test": "digest"}

    monkeypatch.setattr(runner, "require_complete", check)
    assert runner._general_initialization(paths, key, target, True) == [root / "best.pt"]
    with pytest.raises(ValueError, match="Incompatible"):
        runner._general_initialization(paths, key, target, False)
    with pytest.raises(ValueError, match="Incompatible"):
        runner._general_initialization(paths, key, dict(target, num_features=7), True)
