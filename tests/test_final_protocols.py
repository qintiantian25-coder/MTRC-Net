"""Regression tests for the IPT training protocol. Never use the paper output roots."""

import configparser
import csv
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from ipt_experiments import evaluation, gpu, provenance, runner, scheduler, selection, spynet, validation
from ipt_experiments.models import build_model
from ipt_experiments.settings import EXPERIMENTS_CONFIG, load_experiment_config, load_paths
from ipt_experiments.training import sha256
from scripts import verify_pipeline


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("MTRC_IPT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("MTRC_IPT_RESULTS_ROOT", str(tmp_path / "output"))
    monkeypatch.setenv("MTRC_IPT_GENERAL_ROOT", str(tmp_path / "general"))
    monkeypatch.setenv("MTRC_IPT_BLOCK_V1_ROOT", str(tmp_path / "block"))
    return load_paths().bind("block_v1", "audit")


@pytest.mark.parametrize(
    "variant,features,groups,counts",
    [
        ("standard", 64, 8, (4040545, 7396783)),
        ("light", 32, 4, (1077105, 3249999)),
    ],
)
def test_actual_video_models(isolated, variant, features, groups, counts):
    env = {"MTRC_IPT_SPYNET": "random"}
    if variant == "light":
        env["MTRC_IPT_CAPACITY"] = variant
    entries = load_experiment_config(env)["experiments"]
    assert entries["exp03_edvr"]["deformable_groups"] == groups
    assert entries["exp04_basicvsrpp"]["num_blocks"] == 7
    for key, expected in zip(("exp03_edvr", "exp04_basicvsrpp"), counts):
        exp = entries[key]
        assert isolated.run(exp).parent.name == exp["variant"] == variant
        assert exp["num_features"] == features
        model = build_model(exp["model"], exp, 5)
        assert sum(p.numel() for p in model.parameters()) == expected
        if exp["model"] == "basicvsrpp":
            assert model.model.spynet_audit == {"initialization": "random"}


def test_official_spynet():
    exp = load_experiment_config()["experiments"]["exp04_basicvsrpp"]
    if not exp["spynet_pretrained"] or not Path(exp["spynet_pretrained"]).exists():
        pytest.skip("Official weight is a separate download")
    model = build_model("basicvsrpp", exp, 5).model
    assert model.spynet_audit == dict(
        url=spynet.URL, sha256=spynet.SHA256, tensors=60, parameters=1440300, missing=[], unexpected=[]
    )
    assert all(p.requires_grad for p in model.spynet.parameters())
    with pytest.raises(ValueError, match="unexpected"):
        spynet.verify_loaded(model.spynet, {"wrong": torch.zeros(1)})


def test_spynet_never_silently_random(tmp_path):
    path = tmp_path / "absent.pth"
    exp = load_experiment_config({"MTRC_IPT_SPYNET": str(path)})["experiments"]["exp04_basicvsrpp"]
    with pytest.raises(FileNotFoundError, match="Missing official"):
        build_model("basicvsrpp", exp, 5)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA256"):
        build_model("basicvsrpp", exp, 5)
    with pytest.raises(ValueError, match="Empty"):
        load_experiment_config({"MTRC_IPT_SPYNET": ""})


@pytest.mark.parametrize("dataset", ["general", "block_v1"])
def test_validation_matches_formal_scoring(tmp_path, isolated, dataset):
    root = tmp_path / dataset
    for part in ("blur", "sharp", "mask"):
        folder = root / f"val_{part}" / "seq"
        folder.mkdir(parents=True)
        if part == "mask":
            (folder / "blind_pixel_coords.csv").write_text("x,y\n4,6\n11,8\n")
            (folder / "flash_pixel_coords.csv").write_text("frame_name,x,y\nf03.png,3,9\n")
        else:
            for index in range(6):
                level = index**2 + 1 if part == "blur" else 23
                assert cv2.imwrite(str(folder / f"f{index:02d}.png"), np.full((32, 32), level, np.uint8))
        shutil.copytree(folder, root / f"test_{part}" / "seq")

    single = validation.ValidationFrames(root, False)
    video = validation.ValidationFrames(root, True)
    assert single.rows == video.rows
    assert [r["image"] for r in single.rows] == ["seq/f02.png", "seq/f03.png"]
    for i in range(2):
        x, y, name = single[i]
        assert video[i][0].shape == (5, 1, 32, 32)
        torch.testing.assert_close(video[i][0][2], x)
        for base in ("pred", "raw"):
            (tmp_path / base / "seq").mkdir(parents=True, exist_ok=True)
        raw = (x[0] + 0.001).numpy()
        np.save(tmp_path / "raw" / (name + ".npy"), raw)
        assert cv2.imwrite(str(tmp_path / "pred" / name), np.rint(raw * 255).astype(np.uint8))

    class Center(torch.nn.Module):
        def forward(self, x):
            return (x[:, 2] if x.ndim == 5 else x) + 0.001

    def metrics(frames):
        return validation.validate(
            Center(), torch.utils.data.DataLoader(frames, batch_size=2), "cpu", dataset
        )

    scores = metrics(single)
    assert scores == metrics(video)
    assert scores["val_centers"] == 2 and scores["val_blind_count"] == 5
    out = evaluation.evaluate_predictions(
        "comparison",
        tmp_path / "pred",
        isolated,
        dataset_root=root,
        output_dir=tmp_path / "scores",
        raw_root=tmp_path / "raw" if dataset == "block_v1" else None,
    )
    with out["paper_csv"].open() as stream:
        summary = list(csv.DictReader(stream))[-1]
    with out["pooled_csv"].open() as stream:
        pooled = {r["region"]: float(r["pooled_psnr"]) for r in csv.DictReader(stream)}
    for field in ("blind_mae", "blind_rmse", "blind_psnr", "full_psnr"):
        expected = float(summary["psnr" if field == "full_psnr" else field])
        if dataset == "block_v1" and field.endswith("psnr"):
            expected = pooled[field.split("_")[0]]
        assert scores["val_" + field] == pytest.approx(expected)
    assert scores["val_full_mae"] == pytest.approx(
        (15.5 if dataset == "general" else 15.5 - 0.255) / 255, abs=1e-7
    )


@pytest.mark.parametrize("metric", list(selection.NAMES))
def test_winners_and_wbtsn_binding(isolated, metric):
    exp = dict(
        load_experiment_config()["experiments"]["exp02_wbtsn"],
        selection_metric=metric,
        epochs_stage1=3,
        epochs_stage2=3,
    )
    root = isolated.run(exp)
    root.mkdir(parents=True)
    snapshot = root / "config_snapshot.json"
    snapshot.write_text(json.dumps(exp))
    opt = {"state": {1: {}}}

    def publish(stage, hash1=None):
        folder = root / stage
        folder.mkdir(exist_ok=True)
        wins, stop = {}, {}
        for epoch in range(3):
            state = dict(
                epoch=epoch,
                global_step=epoch + 1,
                optimizer_state_dict=opt,
                g_optimizer_state_dict=opt,
                d_optimizer_state_dict=opt,
                experiment_config=exp,
                stage1_sha256=hash1,
            )
            record = dict(
                stage=stage,
                val_full_mae=epoch + 1,
                val_full_psnr=[10, 15, 14][epoch],
                val_blind_psnr=11 + epoch,
            )
            selection.save(folder, state, record, wins, metric, sha256(snapshot), stop)
        assert [wins[k]["epoch"] for k in selection.NAMES] == [1, 2, 3]
        assert stop["monitor"] == "val_blind_psnr" and stop["best_epoch"] == 3
        assert sha256(folder / "best.pt") == wins[metric]["sha256"]
        assert torch.load(folder / "best.pt", weights_only=True)["epoch"] + 1 == wins[metric]["epoch"]
        return wins[metric]["sha256"]

    first = publish("stage1")
    publish("stage2", first)
    hashes = runner.require_complete(isolated, exp)
    assert hashes[str(root / "stage1/best.pt")] == first
    publish("stage2", "other")
    with pytest.raises(RuntimeError, match="Stage I and II mismatch"):
        runner.require_complete(isolated, exp)
    (root / "stage1/best_val_full_psnr.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Modified"):
        runner.require_complete(isolated, exp)


@pytest.mark.parametrize("mode", ["quick", "production-smoke"])
def test_fixture_inherits_actual_settings(isolated, monkeypatch, tmp_path, mode):
    config = tmp_path / "formal.toml"
    config.write_text(
        EXPERIMENTS_CONFIG.read_text()
        .replace('dcn_backend = "torchvision"', 'dcn_backend = "mmcv"')
        .replace("workers = 4", "workers = 5")
    )
    monkeypatch.setenv("MTRC_IPT_CONFIG", str(config))
    monkeypatch.setenv("MTRC_IPT_SPYNET", str(tmp_path / "official.pth"))
    monkeypatch.setenv("MTRC_IPT_CAPACITY", "standard")
    monkeypatch.setenv("MTRC_IPT_TRCM_INIT_CHECKPOINT", str(tmp_path / "real.pt"))
    monkeypatch.setenv("MTRC_IPT_INIT_GENERAL_RUN", "unrelated")
    monkeypatch.setattr(verify_pipeline, "block_subset", lambda *args, **kwargs: None)
    verify_pipeline.synthetic(tmp_path)
    temp = tmp_path / "smoke"
    temp.mkdir()
    env = verify_pipeline.fixtures(temp, True, mode=mode)
    assert "MTRC_IPT_INIT_GENERAL_RUN" not in env
    cfg = load_experiment_config(env)
    assert json.loads((temp / "effective.json").read_text()) == cfg
    basic = cfg["experiments"]["exp04_basicvsrpp"]
    assert (basic["num_features"], basic["num_blocks"], basic["dcn_backend"]) == (64, 7, "mmcv")
    assert basic["spynet_pretrained"] == str(tmp_path / "official.pth")
    assert selection.stage_policy(basic)["min_epochs"] == basic["epochs"] == 2
    assert load_experiment_config({})["experiments"]["exp04_basicvsrpp"]["min_epochs"] == 40
    assert cfg["runtime"]["workers"] == (5 if mode == "production-smoke" else 0)
    monkeypatch.delenv("MTRC_IPT_INIT_GENERAL_RUN")
    for key, value in env.items():
        if key.startswith("MTRC_IPT_"):
            monkeypatch.setenv(key, value)
    paths = load_paths()
    assert paths.results_root == temp / "results" and paths.dataset_root == temp / "block"
    assert paths.trcm_init_checkpoint == tmp_path / "real.pt"
    for key, exp in cfg["experiments"].items():
        if exp["model"] != "trcm":
            continue
        parser = configparser.ConfigParser()
        parser.read(runner._trcm_config(key, exp, paths, False, "cuda:0"))
        actual = parser["training"]
        expected = (4, 224, 12, True) if mode == "production-smoke" else (1, 64, 0, False)
        assert (
            actual.getint("batch_size"),
            actual.getint("patch_size"),
            actual.getint("nThreads"),
            actual.getboolean("persistent_workers"),
        ) == expected
        assert actual["resume_from"] == str(paths.trcm_init_checkpoint)
        assert actual.getfloat("lr") == 5e-5


def test_refuse_inplace_resume_drift(isolated, monkeypatch, tmp_path):
    verify_pipeline.synthetic(tmp_path)
    key = "exp01_bpcnet"
    isolated = isolated.bind("general", "audit")

    def interrupt(*args):
        raise InterruptedError("stop before training")

    monkeypatch.setattr(runner, "run_baseline", interrupt)
    with pytest.raises(InterruptedError):
        runner.run_experiment(key, isolated, "cpu")
    root = isolated.run(runner.prepare(key, isolated))
    snapshot = json.loads((root / "config_snapshot.json").read_text())
    original = snapshot["training_revision"]
    assert len(original["submodules"]) == 4
    for field, value in [("head", "different"), ("submodules", {}), ("code_sha256", "other")]:
        monkeypatch.setattr(provenance, "revision", lambda: dict(original, **{field: value}))
        with pytest.raises(ValueError, match="training_revision.*new --run-id"):
            runner.run_experiment(key, isolated, "cpu")
    monkeypatch.setattr(provenance, "revision", lambda: original)
    for name in ("train_blur/seq/frame0000.png", "val_mask/seq/blind_pixel_coords.csv"):
        source = isolated.dataset_root / name
        data = source.read_bytes()
        source.write_bytes(data + b"\n")
        with pytest.raises(ValueError, match="data_manifests.*new --run-id"):
            runner.run_experiment(key, isolated, "cpu")
        source.write_bytes(data)
    alternate = tmp_path / "alternate.toml"
    alternate.write_text(
        EXPERIMENTS_CONFIG.read_text().replace('general = "val_blind_psnr"', 'general = "val_full_psnr"')
    )
    monkeypatch.setenv("MTRC_IPT_CONFIG", str(alternate))
    with pytest.raises(ValueError, match="experiment.*new --run-id"):
        runner.run_experiment(key, isolated, "cpu")


def test_scheduling_and_gpu_reordering(monkeypatch):
    cfg = load_experiment_config({})
    thresholds = [scheduler.minimum_memory(cfg, exp) for exp in cfg["experiments"].values()]
    assert thresholds == [3072, 4096, 4096, 5120, 12288, 12288]
    pool = [
        dict(index=i, memory_total_mib=total, memory_used_mib=1024, utilization_percent=0)
        for i, total in enumerate([5120, 16384])
    ]

    def choose(active, minimum):
        return scheduler._choose_free_gpu(active, cfg["runtime"], "auto", minimum, pool)

    assert choose(set(), thresholds[2]) == 0
    assert choose(set(), thresholds[3]) == 1
    assert choose({1}, thresholds[4]) is None
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **kw: "0, GPU-aaa\n2, GPU-bbb\n")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(name="GPU", uuid=["bbb", "aaa"][i])
    )
    assert gpu.resolve("cuda:2") == torch.device("cuda:0")
    assert gpu.resolve("cuda:0") == torch.device("cuda:1")
    assert gpu.devices()[2]["uuid"] == "GPU-bbb"
    with pytest.raises(ValueError, match="not visible"):
        gpu.resolve("cuda:1")


def test_prediction_and_table_revision_chain(isolated, monkeypatch, tmp_path):
    from ipt_experiments.tables import generate_tables

    verify_pipeline.synthetic(tmp_path)
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        "verification_only = true\n" + EXPERIMENTS_CONFIG.read_text().replace("epochs = 100", "epochs = 1", 1)
    )
    monkeypatch.setenv("MTRC_IPT_CONFIG", str(cfg))
    paths = isolated.bind("general", "trace")
    key = "exp01_bpcnet"
    exp = runner.prepare(key, paths)
    assert exp["selection_metric"] == "val_blind_psnr"
    root = paths.run(exp)
    root.mkdir(parents=True)
    snapshot = root / "config_snapshot.json"
    snapshot.write_text(
        json.dumps(
            dict(
                experiment=exp,
                experiment_id=key,
                training_dataset="general",
                run_id="trace",
                verification_only=True,
                training_revision={"head": "train"},
            )
        )
    )
    (root / "git_revision.txt").write_text("train")
    state = dict(
        epoch=exp["epochs"] - 1,
        global_step=200,
        experiment_config=exp,
        optimizer_state_dict={"state": {1: {}}},
    )
    selection.save(
        root,
        state,
        dict(val_full_mae=1, val_full_psnr=9, val_blind_psnr=12),
        {},
        exp["selection_metric"],
        sha256(snapshot),
        {},
    )
    hashes = runner.require_complete(paths, exp)
    (root / "status.json").write_text(json.dumps(dict(state="completed", sha256=hashes)))

    def predict(exp, run, files, rows, out, device):
        with gpu.Peaks(out, torch.device("cpu")).measure("inference"):
            for row in rows:
                dest = out / "predictions" / row["image"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(row["input_path"], dest)

    monkeypatch.setattr(evaluation, "predict", predict)
    monkeypatch.setattr(provenance, "revision", lambda: dict(head="infer"))
    evaluation.evaluate_experiment(key, exp, paths, "general", "cpu", action="infer")
    monkeypatch.setattr(provenance, "revision", lambda: dict(head="score"))
    file = evaluation.evaluate_experiment(key, exp, paths, "general", "cpu", action="score")
    summary = json.loads(file.read_text())
    source = json.loads(generate_tables(paths).read_text())["sources"][key + "/general"]
    assert [source[k + "_revision"]["head"] for k in ("training", "inference", "evaluation")] == [
        "train",
        "infer",
        "score",
    ]
    assert source["selection"] == summary["selection"]
    assert source["selection"]["training"]["sha256"] == hashes[str(root / "best.pt")]
    summary["selection"]["training"]["metric"] = "val_full_mae"
    file.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Selection strategy"):
        generate_tables(paths)


def test_six_jobs_no_implicit_finetuning(isolated, monkeypatch):
    from ipt_experiments.settings import jobs

    monkeypatch.setenv("MTRC_IPT_INIT_GENERAL_RUN", "old-variable")
    rows = list(scheduler.plan_rows(isolated))
    assert len(rows) == 6
    assert [row["epochs"] for row in rows] == [100, 160, 100, 100, 10, 10]
    assert sum(row["epochs"] for row in rows) == 480
    assert sum(len(row["targets"]) for row in rows) == 22
    assert [row["dataset"] for row in rows] == ["general"] * 4 + ["block_v1"] * 2
    for row in rows[:4]:
        assert row["targets"] == ["general", "Q06", "Q12", "Q18", "Q30"]
        key = row["id"]
        assert not list(jobs(isolated, [key], ["block_v1"]))
        with pytest.raises(ValueError, match="finetune"):
            scheduler.run_job(key, isolated, "cpu")
    for row in rows[-2:]:
        assert row["targets"] == ["Q30"]
        exp = runner.prepare(row["id"], isolated)
        assert exp["epochs"] == 10 and "early_stopping" not in exp and "min_epochs" not in exp
    config = load_experiment_config()
    assert config["early_stopping"] == dict(
        monitor="val_blind_psnr", mode="max", patience=15, min_delta=0.01, recent_epochs=5
    )
    assert config["experiments"]["exp02_wbtsn"]["epochs_stage2"] == 60


@pytest.mark.parametrize(
    "key,stage,minimum,maximum",
    [
        ("exp01_bpcnet", "training", 40, 100),
        ("exp02_wbtsn", "stage1", 40, 100),
        ("exp02_wbtsn", "stage2", 20, 60),
        ("exp03_edvr", "training", 40, 100),
        ("exp04_basicvsrpp", "training", 40, 100),
    ],
)
def test_first_eligible_stop_on_plateau(key, stage, minimum, maximum):
    exp = load_experiment_config()["experiments"][key]
    policy = selection.stage_policy(exp, stage)
    assert (policy["min_epochs"], policy["max_epochs"]) == (minimum, maximum)
    stop = {}
    for epoch in range(1, minimum + 1):
        selection.advance(stop, policy, "val_blind_psnr", 30.0, epoch)
        assert stop["bad_epochs"] == epoch - 1
        assert stop["stopped"] == (epoch == minimum)
        assert stop["stop_reason"] == ("early_stopping" if epoch == minimum else None)
    assert stop["reference_epoch"] == stop["best_epoch"] == 1


@pytest.mark.parametrize("metric,sign", [("val_blind_psnr", 1), ("val_full_psnr", 1), ("val_full_mae", -1)])
def test_early_stopping_reset_and_ties(metric, sign):
    policy = dict(
        load_experiment_config()["early_stopping"],
        monitor=metric,
        mode="max" if sign == 1 else "min",
        min_epochs=40,
        max_epochs=100,
    )
    stop = {}
    for epoch in range(1, 46):
        selection.advance(stop, policy, metric, 5 + sign * (epoch >= 30), epoch)
        assert stop["stopped"] == (epoch == 45)
        assert stop["bad_epochs"] == (epoch - 1 if epoch < 30 else epoch - 30)


def test_small_gains_and_exact_threshold_keep_winners_and_patience(tmp_path):
    exp = load_experiment_config()["experiments"]["exp01_bpcnet"]
    policy = selection.stage_policy(exp)
    metric = "val_blind_psnr"
    wins, stop = {}, {}
    for epoch, score in enumerate([32.01, 32.015, 32.02, 32.0201, 32.021], 1):
        state = dict(epoch=epoch - 1, experiment_config=exp)
        record = dict(val_full_mae=epoch, val_full_psnr=20 - epoch, val_blind_psnr=score)
        selection.save(tmp_path, state, record, wins, metric, "cfg", stop)
        assert stop["reference_epoch"] == (1 if epoch < 4 else 4)
        assert stop["bad_epochs"] == (epoch - 1 if epoch < 4 else epoch - 4)
        assert stop["best_epoch"] == wins[metric]["epoch"] == epoch
        assert wins["val_full_mae"]["epoch"] == wins["val_full_psnr"]["epoch"] == 1
        assert (
            sha256(tmp_path / "best_val_blind_psnr.pt")
            == sha256(tmp_path / "best.pt")
            == wins[metric]["sha256"]
        )
        assert torch.load(tmp_path / "best.pt", weights_only=True)["validation"][metric] == score
    meta, _ = selection.verify(tmp_path, metric, "cfg", policy)
    assert (
        meta["early_stopping"]
        == torch.load(tmp_path / "last.pt", weights_only=True)["early_stopping"]
        == stop
    )
    assert not selection.finished(meta, 100, policy)
    for field, value in dict(
        min_epochs=16,
        min_delta=0,
        patience=2,
        bad_epochs=15,
        actual_epochs=40,
        best_epoch=4,
        stopped=True,
        stop_reason="early_stopping",
        reference_epoch=2,
        reference=31.0,
    ).items():
        wrong = dict(meta, early_stopping=dict(stop, **{field: value}))
        (tmp_path / "selection.json").write_text(json.dumps(wrong))
        assert not selection.finished(wrong, 100, policy)
        with pytest.raises(ValueError, match="early stopping"):
            selection.verify(tmp_path, metric, "cfg", policy)


@pytest.mark.parametrize(
    "last_gain,reason",
    [
        (85, "max_epochs_reached"),
        (95, "max_epochs_reached"),
        (96, "potentially_not_converged"),
        (100, "potentially_not_converged"),
    ],
)
def test_budget_cap_no_automatic_extension(last_gain, reason):
    policy = selection.stage_policy(load_experiment_config()["experiments"]["exp03_edvr"])
    metric = policy["monitor"]
    stop = {}
    score = 20.0
    for epoch in range(1, 101):
        if (epoch <= 85 and epoch % 10 == 5) or epoch == last_gain:
            score += 0.02
        selection.advance(stop, policy, metric, score, epoch)
        assert not stop["stopped"]
    assert stop["actual_epochs"] == 100 and stop["stop_reason"] == reason
    meta = dict(
        last=dict(epoch=100), early_stopping=stop, winners={metric: dict(epoch=last_gain, value=score)}
    )
    assert selection.finished(meta, 100, policy)
    with pytest.raises(ValueError, match="epoch"):
        selection.advance(stop, policy, metric, score + 1, 101)


def test_verification_budget_is_local_to_test_config(tmp_path):
    path = tmp_path / "short.toml"
    short = EXPERIMENTS_CONFIG.read_text().replace("epochs = 100", "epochs = 3", 1)
    path.write_text(short)
    env = {"MTRC_IPT_CONFIG": str(path)}
    with pytest.raises(ValueError, match="minimum epochs"):
        load_experiment_config(env)
    path.write_text("verification_only = true\n" + short)
    exp = load_experiment_config(env)["experiments"]["exp01_bpcnet"]
    policy = selection.stage_policy(exp)
    assert policy["min_epochs"] == policy["max_epochs"] == 3
    formal = load_experiment_config({})["experiments"]["exp01_bpcnet"]
    assert (formal["min_epochs"], formal["epochs"]) == (40, 100)


@pytest.mark.parametrize("key", ["exp01_bpcnet", "exp02_wbtsn"])
def test_resume_early_stop_and_automatic_cross_dataset_tables(isolated, monkeypatch, tmp_path, key):
    """One tiny CPU convolution exercises the actual trainer, checkpoint and scoring paths."""
    from ipt_experiments import inference, training, tables

    verify_pipeline.synthetic(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    paths = isolated.bind("general", "phase-one")
    two_stage = key == "exp02_wbtsn"
    cfg = tmp_path / "test.toml"
    cfg.write_text(
        "verification_only = true\n"
        + EXPERIMENTS_CONFIG.read_text()
        .replace("workers = 4", "workers = 0")
        .replace("patch_size = 256", "patch_size = 16", 2)
    )
    monkeypatch.setenv("MTRC_IPT_CONFIG", str(cfg))

    def model(*args):
        return torch.nn.Conv2d(1, 1, 1)

    class Residual(torch.nn.Conv2d):
        def forward(self, x, y):
            return super().forward(torch.cat([x, y], dim=1))

    def second_stage(*args):
        return Residual(2, 1, 1), model()

    monkeypatch.setattr(training, "build_wbtsn_stage2", second_stage)
    monkeypatch.setattr(inference, "build_wbtsn_stage2", second_stage)
    monkeypatch.setattr(training, "build_model", model)
    monkeypatch.setattr(inference, "build_model", model)
    monkeypatch.setattr(
        training, "_loss_baseline", lambda pred, y, *args: torch.nn.functional.l1_loss(pred, y)
    )

    def fixed(*args):
        return dict(
            val_full_mae=0.25,
            val_full_psnr=12.0,
            val_blind_psnr=15.0,
            val_blind_mae=10.0,
            val_blind_rmse=11.0,
            val_blind_count=10,
        )

    monkeypatch.setattr(training, "validate", fixed)

    def interrupt(stage, epoch):
        if epoch == 7:
            raise InterruptedError("pause at eight")

    monkeypatch.setattr(training, "pause_for_test", interrupt)
    root = paths.run(runner.prepare(key, paths))
    for stage in ("stage1", "stage2") if two_stage else ("",):
        with pytest.raises(InterruptedError, match="pause at eight"):
            scheduler.run_job(key, paths, "cpu", evaluate=True)
        assert json.loads((root / stage / "selection.json").read_text())["early_stopping"]["bad_epochs"] == 7
    if two_stage:
        first = json.loads((root / "stage1/selection.json").read_text())
        assert first["early_stopping"]["stopped"] and first["last"]["epoch"] == 40
        assert (
            json.loads((root / "stage2_model.json").read_text())["stage1_sha256"]
            == first["selected"]["sha256"]
        )
    with pytest.raises(RuntimeError, match="Incomplete"):
        runner.require_complete(paths, runner.prepare(key, paths))
    scheduler.run_job(key, paths, "cpu", evaluate=True)
    status = json.loads((root / "status.json").read_text())
    assert status["state"] == status["evaluation_state"] == "completed"
    assert (
        status["early_stopped"]
        and status["epoch"] == (20 if two_stage else 40)
        and status["total_epochs"] == (60 if two_stage else 100)
    )
    assert status["bad_epochs"] == status["epoch"] - 1
    assert status["actual_epochs"] == status["min_epochs"] == status["epoch"]
    assert status["stop_reason"] == "early_stopping" and status["best_epoch"] == 1
    for stage in ("stage1", "stage2") if two_stage else ("",):
        saved = json.loads((root / stage / "selection.json").read_text())["early_stopping"]
        expected_epochs = 20 if stage == "stage2" else 40
        assert saved["actual_epochs"] == expected_epochs and saved["bad_epochs"] == expected_epochs - 1
        assert saved["reference_epoch"] == saved["best_epoch"] == 1
        assert saved["min_delta"] == 0.01 and saved["patience"] == 15
        assert saved["stop_reason"] == "early_stopping"
    results = {k: json.loads(Path(v).read_text()) for k, v in status["evaluations"].items()}
    assert set(results) == {"general", "Q06", "Q12", "Q18", "Q30"}
    best = root / ("stage2" if two_stage else "") / "best.pt"
    digest = sha256(best)
    for level, summary in results.items():
        assert summary["training_dataset"] == "general" and summary["adaptation"] == "none"
        assert summary["test_dataset"] == ("general" if level == "general" else "block_v1")
        assert summary["checkpoint_sha256"] == digest
        assert all(winner["epoch"] == 1 for winner in summary["selection"].values())
        assert summary["severity"] == level and summary["run_id"] == "phase-one"
    report = tables.generate_tables(paths)
    for name, fields in [("II", ["Q06", "Q12", "Q18", "Q30"]), ("IV", ["interior", "boundary"])]:
        with (report.parent / f"Table_{name}.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert row["adaptation"] == "none" and row["checkpoint_sha256"] == digest
        for field in fields:
            target, col = (field, "full") if name == "II" else ("Q30", field)
            assert float(row[field]) == pytest.approx(results[target]["values"][col])

    # Explicit fine-tuning uses only this verified General best. Results must be separate.
    with pytest.raises(ValueError, match="new --run-id"):
        runner.prepare(key, paths.bind("block_v1", "phase-one"), dict(from_general_run="phase-one", epochs=1))
    from ipt_experiments import cli

    extra = ["--epochs-stage2", "1"] if two_stage else []
    assert (
        cli.main(
            [
                "finetune",
                "--from-general-run",
                "phase-one",
                "--run-id",
                isolated.run_id,
                "--experiment",
                key,
                "--epochs",
                "1",
                "--gpu",
                "cpu",
                "--with-evaluation",
                *extra,
            ]
        )
        == 0
    )
    adapted = runner.prepare(key, isolated, evaluation=True)
    tuned_root = isolated.run(adapted)
    tuned_status = json.loads((tuned_root / "status.json").read_text())
    tuned_file = Path(tuned_status["evaluations"]["Q30"])
    tuned = json.loads(tuned_file.read_text())
    assert tuned["training_dataset"] == "block_v1" and tuned["adaptation"] == "block_v1_finetune"
    assert tuned["init_sha256"][str(best)] == digest
    assert tuned_file != Path(status["evaluations"]["Q30"])
    assert sha256(best) == digest and tables.generate_tables(paths) == report
    assert not json.loads(tables.generate_tables(isolated).read_text())["generated"]
    assert (tables.generate_tables(isolated, "block_v1_finetune").parent / "Table_II.csv").exists()
    changed = results["Q30"]
    changed["checkpoint_sha256"] = "0" * 64
    Path(status["evaluations"]["Q30"]).write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="checkpoint"):
        tables.generate_tables(paths)
