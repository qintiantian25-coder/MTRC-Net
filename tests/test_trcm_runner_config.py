import configparser

from ipt_experiments.runner import _trcm_config
from ipt_experiments.settings import Paths, load_experiment_config


def _paths(root):
    formal = root / "formal"
    formal.mkdir()
    (formal / "stage3.cfg").write_text("[training]\n", encoding="utf-8")
    return Paths(
        profile="test",
        project_root=root,
        formal_root=formal,
        archive_root=None,
        results_root=root / "results",
        dataset_root=root / "data",
        stage1_checkpoint=formal / "stage1.pt",
        trcm_init_checkpoint=formal / "stage3_init.pt",
        stage2_checkpoint=formal / "stage2.pt",
    )


def _read_config(path):
    parser = configparser.ConfigParser()
    parser.read(path)
    return parser["training"]


def test_exp05_and_exp06_training_settings_are_isolated_and_resume_correctly(tmp_path):
    paths = _paths(tmp_path)
    experiments = load_experiment_config()["experiments"]

    exp05 = _read_config(
        _trcm_config(
            "exp05_trcm_point_sampling",
            experiments["exp05_trcm_point_sampling"],
            paths,
            resume=False,
            gpu="cuda:0",
        )
    )
    assert exp05["resume_mode"] == "finetune"
    assert exp05["resume_from"] == str(paths.trcm_init_checkpoint)
    assert exp05["lr"] == "5e-05"
    assert exp05["trcm_sampling_mode"] == "point_sampling"
    assert exp05.getboolean("trcm_explicit_differences")

    exp06 = _read_config(
        _trcm_config(
            "exp06_trcm_without_explicit_differences",
            experiments["exp06_trcm_without_explicit_differences"],
            paths,
            resume=False,
            gpu="cuda:0",
        )
    )
    assert exp06["trcm_sampling_mode"] == "dense"
    assert not exp06.getboolean("trcm_explicit_differences")
    assert exp06["ablation_mode"] == "without_explicit_differences"

    latest = paths.run(experiments["exp05_trcm_point_sampling"]) / "model_stage2" / "latest.pt"
    latest.parent.mkdir(parents=True)
    latest.touch()
    resumed = _read_config(
        _trcm_config(
            "exp05_trcm_point_sampling",
            experiments["exp05_trcm_point_sampling"],
            paths,
            resume=True,
            gpu="cuda:0",
        )
    )
    assert resumed["resume_mode"] == "resume"
    assert resumed["resume_from"] == str(latest)


def test_cuda_oom_before_native_backtrace_is_reported_only_for_current_launch(tmp_path):
    from ipt_experiments.runner import _last_log_lines

    log = tmp_path / "training.log"
    log.write_text("CUDA error: out of memory\n" + "native stack frame\n" * 90)
    offset = log.stat().st_size
    with log.open("a") as stream:
        stream.write("different error\n")
    assert "out of memory" in _last_log_lines(log).lower()
    assert "out of memory" not in _last_log_lines(log, offset=offset).lower()
