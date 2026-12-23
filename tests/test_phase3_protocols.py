import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from ipt_experiments import evaluation, manifest, phase3, runner, scheduler, selection, settings, training
from ipt_experiments.balanced import region_balanced_l1
from ipt_experiments.data import PairedFrameDataset
from scripts import phase3_queue as queue
from scripts import phase3_reports as reports
from scripts.extend_phase2_config import extend

BPC, WB, EDVR, BASIC = phase3.MATRIX


@pytest.fixture
def paths(tmp_path, monkeypatch):
    config = tmp_path / "phase2.toml"
    extend(settings.EXPERIMENTS_CONFIG, config)
    for key, value in dict(
        CONFIG=config,
        PHASE3=1,
        BLOCK_V1_ROOT=tmp_path / "block",
        RESULTS_ROOT=tmp_path / "results",
        GENERAL_ROOT=tmp_path / "general",
    ).items():
        monkeypatch.setenv("MTRC_IPT_" + key, str(value))
    return settings.load_paths().bind("block_v1", "test-adaptation")


def test_opt_in_and_original_matrix(paths):
    base = settings.load_experiment_config({"MTRC_IPT_CONFIG": os.environ["MTRC_IPT_CONFIG"]})
    current = settings.load_experiment_config()
    assert len(base["experiments"]) == 9
    assert base["experiments"].items() <= current["experiments"].items()
    assert set(current["experiments"]) - set(base["experiments"]) == set(phase3.MATRIX)
    assert len(list(settings.jobs(paths))) == 6
    assert len(list(scheduler.plan_rows(paths))) == 6
    assert not any(k.startswith("exp10") for k in current["experiments"])
    with pytest.raises(ValueError, match="Phase 2"):
        settings.load_experiment_config({"MTRC_IPT_PHASE3": "1"})
    with pytest.raises(ValueError):
        settings.load_experiment_config(dict(os.environ, MTRC_IPT_CAPACITY="light"))


@pytest.mark.parametrize(
    "key,source,batch,patch,lr",
    [
        (BPC, "exp01_bpcnet", 2, 256, 3e-6),
        (WB, "exp02_wbtsn", 2, 256, 3e-6),
        (EDVR, "exp03_edvr", 1, 128, 1e-5),
        (BASIC, "exp09_basicvsrpp_balanced", 1, 256, 1e-5),
    ],
)
def test_fixed_recipe_and_source_dir(paths, key, source, batch, patch, lr):
    exp = runner.prepare(key, paths)
    (plan,) = scheduler.plan_rows(paths, [key])
    assert plan["epochs"] == 20 and tuple(plan["targets"]) == manifest.SEVERITIES
    assert exp["source_experiment"] == source and exp["adaptation"] == "block_v1_finetune"
    assert exp["selection_metric"] == phase3.METRIC and exp["selection_mode"] == "max"
    assert exp["patch_size"] == patch
    suffix = "_stage1" if key == WB else ""
    assert (exp["batch_size" + suffix], exp["learning_rate" + suffix]) == (batch, lr)
    original = settings.load_experiment_config()["experiments"][source]
    assert Path(exp["init_dir"]) == paths.bind("general", exp["source_run"]).run(original)
    assert paths.run(exp).relative_to(paths.results_root / "runs").parts[0] == key
    assert len(exp["hashes"]) == len(phase3.files(exp)) == (2 if key == WB else 1)
    assert all(len(h) == 64 for h in exp["hashes"])
    if key == WB:
        assert exp["epochs_stage1"] == exp["epochs_stage2"] == 10 and exp["batch_size_stage2"] == 2
        assert exp["learning_rate_stage2_generator"] == exp["learning_rate_stage2_discriminator"] == 2e-5
        for name in (
            "generator_base_channels",
            "discriminator_updates",
            "lambda_l1_residual",
            "lambda_l1_final",
            "lambda_adversarial",
        ):
            assert exp[name] == original[name]
    if key == EDVR:
        assert "loss" not in exp and exp["diagnostics"] and exp["deformable_groups"] == 8
    if key == BASIC:
        assert source in Path(exp["init_dir"]).parts and exp["source_epoch"] == 96
        assert exp["spynet_pretrained"] is None and exp["variant"] == "standard"
        assert exp["loss"] == "region_balanced_l1" and exp["lambda_normal"] == 1
    with pytest.raises(ValueError):
        runner.prepare(key, paths, dict(from_general_run="wrong", epochs=1))
    with pytest.raises(ValueError):
        runner.prepare(key, paths.bind("general", "wrong"))


@pytest.mark.parametrize(
    "key,stage", [(BPC, "training"), (WB, "stage1"), (WB, "stage2"), (EDVR, "training"), (BASIC, "training")]
)
def test_no_early_stop_even_on_plateau(paths, key, stage):
    policy = selection.stage_policy(runner.prepare(key, paths), stage)
    stop = {}
    for epoch in range(1, policy["max_epochs"] + 1):
        selection.advance(stop, policy, phase3.METRIC, 10.0, epoch)
        assert not stop["stopped"]
        if epoch < policy["max_epochs"]:
            assert stop["stop_reason"] is None
    assert stop["stop_reason"] == "max_epochs_reached"
    stop = {}
    for epoch in range(1, policy["max_epochs"] + 1):
        selection.advance(stop, policy, phase3.METRIC, float(epoch), epoch)
    assert stop["stop_reason"] == "potentially_not_converged"


def test_sha_rejected_before_load(paths, monkeypatch):
    exp = runner.prepare(BASIC, paths)
    (path,) = phase3.files(exp)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the Exp09 winner")
    monkeypatch.setattr(training, "_load_checkpoint", lambda *a: pytest.fail("unverified load"))
    with pytest.raises(ValueError, match="SHA256"):
        phase3.checked_source(exp, 0)


def test_fresh_optimizer_and_strict_spynet(paths, tmp_path, monkeypatch):
    exp = runner.prepare(BASIC, paths)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.spynet = torch.nn.Linear(3, 2)
    state = {k: torch.ones_like(p) for k, p in model.state_dict().items()}
    monkeypatch.setattr(
        phase3,
        "checked_source",
        lambda *a: dict(
            model_state_dict=state, optimizer_state_dict={"state": {"old": 1}}, epoch=95, global_step=1000
        ),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=exp["learning_rate"])
    phase3.import_weights(exp, tmp_path, model, optimizer, None)
    record = phase3.read(tmp_path / "initialization.json")
    assert record["spynet_sha256"] == phase3.tensor_hash(model.model.spynet.state_dict())
    assert record["start_epoch"] == record["global_step"] == 0 and not optimizer.state
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    optimizer.state[next(model.parameters())]["step"] = 2
    with pytest.raises(ValueError, match="fresh"):
        phase3.import_weights(exp, tmp_path, model, optimizer, None)
    state.pop("model.spynet.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        phase3.load_state(model, state)


def test_wbtsn_gan_import_preserves_frozen_stage1(paths, tmp_path, monkeypatch):
    exp = runner.prepare(WB, paths)
    first, g, d = [torch.nn.Linear(2, 1) for _ in range(3)]
    first.eval().requires_grad_(False)
    frozen = phase3.frozen_hash(first)
    payload = {
        name + "_state_dict": {k: torch.ones_like(v) for k, v in g.state_dict().items()}
        for name in ("generator", "discriminator", "model")
    }
    monkeypatch.setattr(phase3, "checked_source", lambda exp, i: payload if i == 1 else None)
    phase3.import_gan(exp, tmp_path, g, d)
    assert phase3.frozen_hash(first, frozen) == frozen
    assert all(torch.all(p == 1) for net in (g, d) for p in net.parameters())
    first.weight.add_(1)
    with pytest.raises(RuntimeError, match="frozen"):
        phase3.frozen_hash(first, frozen)


def test_resume_reconciles_committed_epoch_once(tmp_path):
    row = dict(stage="training", epoch=1, optimizer_updates=5, stop_reason=None)
    state = dict(validation=row, epoch=0, global_step=5)
    for _ in range(2):
        phase3.reconcile_history(tmp_path, state, "training")
    assert len(reports.rows(tmp_path / "epochs.csv")) == 1
    with pytest.raises(ValueError):
        phase3.reconcile_history(tmp_path, dict(state, global_step=4), "training")


def test_block_static_masks_and_split_isolation(paths):
    root = paths.dataset_root
    for split in ("train", "val"):
        for part in ("sharp", "blur"):
            folder = root / f"{split}_{part}" / "seq"
            folder.mkdir(parents=True)
            for n in range(5):
                assert cv2.imwrite(str(folder / f"{n}.png"), np.zeros((16, 16), np.uint8))
        mask = root / f"{split}_mask" / "seq"
        mask.mkdir(parents=True)
        (mask / "blind_pixel_coords.csv").write_text("x,y\n4,5\n")
    exp = runner.prepare(BASIC, paths)
    manifest.check_training(paths, exp)
    frames, gt, _, mask = PairedFrameDataset(root, "train", 16, 5, sequence=True, training_mask=True)[0]
    assert frames.shape == (5, 1, 16, 16) and gt.shape == mask.shape and mask.sum() == 1
    test = paths.severity_root / "Q06/test_blur/seq"
    test.mkdir(parents=True)
    (test / "0.png").hardlink_to(root / "train_blur/seq/0.png")
    with pytest.raises(ValueError, match="Overlapping"):
        manifest.check_training(paths, exp)


@pytest.mark.parametrize("mask,expected", [([0, 0, 0], 2.0), ([1, 1, 1], 2.0), ([1, 0, 0], 3.5)])
def test_block_balanced_empty_regions(paths, mask, expected):
    exp = runner.prepare(BASIC, paths)
    pred = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 1, 1, 3).requires_grad_()
    loss, _ = region_balanced_l1(
        pred, torch.zeros_like(pred), torch.tensor(mask).bool().view_as(pred), exp["lambda_normal"]
    )
    loss.backward()
    assert loss.item() == expected and torch.isfinite(pred.grad).all()


def test_region_pooling_weights_pixels():
    data = [dict(blind_count=1, blind_sse=4), dict(blind_count=3, blind_sse=0)]
    (pooled,) = evaluation.pooled_regions(data, ["blind"])
    assert pooled["pixels"] == 4 and pooled["sse"] == 4
    assert pooled["pooled_psnr"] == pytest.approx(20 * np.log10(255))


@pytest.mark.parametrize("field", ["images", "protocol", "ids_sha256", "manifest_sha256"])
def test_no_gain_for_different_protocol_or_list(field):
    old = dict(images=461, protocol="fp32", ids_sha256="ids", manifest_sha256="hash", values={"full": 14.25})
    new = dict(old, values={"full": 15.0})
    assert reports.compare("method", old, new, "full")["Gain"] == 0.75
    new[field] = "changed"
    row = reports.compare("method", old, new, "full")
    assert row["Reason"] == field and row["Gain"] is None and row["Before"] == 14.25 and row["After"] == 15


def test_report_sources_precision_and_consistency(paths, monkeypatch):
    values = {k: 11.345678 for k in reports.ALL}
    items = {
        q: dict(
            values=values,
            images=461,
            ids_sha256="common",
            manifest_sha256=q,
            checkpoint={"stage": "hash"},
            protocol=reports.PROTOCOL,
            path=q,
        )
        for q in manifest.SEVERITIES
    }
    monkeypatch.setattr(reports, "baseline", lambda root, exp, q, test: items[q])
    monkeypatch.setattr(reports, "completed", lambda *a: items)
    monkeypatch.setattr(phase3, "training_report", lambda *a: {})
    out = reports.generate(paths)
    assert not list(out.glob("Table_I.*"))
    for name, n in (("Table_II", 4), ("Table_IV", 4), ("Before_After", 16), ("Q30_Before_After", 28)):
        assert len(reports.rows(out / f"{name}.csv")) == n and (out / f"{name}.md").exists()
        payload = phase3.read(out / f"{name}.json")
        assert payload["sources"]["BasicVSR++"]["before"]["Q30"]["checkpoint"] == {"stage": "hash"}
    assert reports.rows(out / "Table_II_paper.csv")[0]["Q06"] == "11.346"
    assert reports.rows(out / "Table_II.csv")[0]["Q06"] == "11.345678"
    assert reports.generate(paths) == out
    (out / "Table_IV.md").write_text("tampered")
    with pytest.raises(ValueError, match="report changed"):
        reports.generate(paths)
    items["Q12"]["ids_sha256"] = "other"
    with pytest.raises(ValueError, match="Different Phase 3"):
        reports.generate(paths)


def test_job_lock_includes_evaluation(paths):
    exp = runner.prepare(BPC, paths)
    with queue.exclusive(paths.run(exp) / ".job.lock"), pytest.raises(BlockingIOError):
        scheduler.run_job(BPC, paths, "cpu", evaluate=True)


def test_memory_utilization_and_throughput_gate(tmp_path):
    card = dict(memory_total_mib=10000, memory_used_mib=100, utilization_percent=30)
    peaks = {
        k: dict(peak_reserved_mib=v)
        for k, v in (("training", 300), ("validation", 3200), ("inference", 2048))
    }
    assert queue.reserve(dict(peaks=peaks), 2048) == 5024
    assert not queue.admit(card, 9901, 1, 4, 2)
    assert not queue.admit(card, 5000, 2, 4, 1)
    assert not queue.admit(dict(card, utilization_percent=90), 5000, 2, 4, 2)
    assert queue.admit(card, 5000, 3, 4, 2)
    assert not queue.admit(card, 5000, 2, 2, 2)
    previous = {}
    job = dict(training=dict(stages=dict(training=dict(steps_per_second=2))))
    for now, step, healthy in [(0, 0, False), (10, 25, True), (20, 26, False), (30, 26, False)]:
        (tmp_path / "status.json").write_text(
            json.dumps(dict(stage="training", state="running", global_step=step))
        )
        assert queue.check_progress(tmp_path, BASIC, previous, now, job, 20)["healthy"] is healthy


def test_queue_failure_isolation_skip_and_order(paths, monkeypatch):
    jobs = {
        k: dict(peaks={p: dict(peak_reserved_mib=100) for p in ("training", "validation", "inference")})
        for k in phase3.ORDER
    }
    data = dict(jobs=jobs, device=dict(physical_gpu=0))
    called = []

    def start(paths, key, *args):
        called.append(key)
        return SimpleNamespace(pid=len(called), poll=lambda: None, returncode=0)

    def fake_start(*args):
        proc = start(*args)
        proc.returncode = int(args[1] == EDVR)
        proc.poll = lambda: proc.returncode
        return proc

    monkeypatch.setattr(queue, "start", fake_start)
    monkeypatch.setattr(queue.time, "sleep", lambda x: None)
    monkeypatch.setattr(
        queue, "inventory", lambda _: dict(memory_total_mib=90000, memory_used_mib=0, utilization_percent=5)
    )
    monkeypatch.setattr(reports, "completed", lambda *a: True)
    training._atomic_json(paths.run(runner.prepare(BPC, paths)) / "status.json", {"state": "completed"})
    with pytest.raises(RuntimeError, match="queue.json"):
        queue.queue(paths, data, "cuda:0", 4, 10)
    assert called == [BASIC, EDVR, WB]
    status = phase3.read(paths.results_root / "phase3" / paths.run_id / "queue.json")
    assert status["max_active"] == 2 and status["exit_codes"] == {BPC: 0, EDVR: 1, BASIC: 0, WB: 0}


def test_smoke_sources_never_in_production(paths, tmp_path):
    exp = runner.prepare(BPC, paths)
    cfg = settings.load_experiment_config()
    cfg.update(
        verification_only=True,
        phase3_smoke=dict(folder=str(tmp_path), fixture_weights=True, source_root=str(paths.results_root)),
    )
    with pytest.raises(ValueError, match="isolated"):
        phase3.source_dir(paths, exp, cfg)
    with pytest.raises(ValueError):
        runner.prepare(BPC, paths.bind("block_v1", "smoke"))


def test_real_launch_rejects_fixture_profile(paths, tmp_path, monkeypatch):
    file = tmp_path / "smoke.toml"
    file.write_text("verification_only=true")
    monkeypatch.setattr(queue.provenance, "revision", lambda: {"head": "test"})
    monkeypatch.setattr(queue.gpu, "describe", lambda _: {"physical_gpu": 0})
    monkeypatch.setattr(queue.gpu, "resolve", lambda _: 0)
    data = dict(
        jobs={k: {} for k in phase3.MATRIX},
        fixture_weights=True,
        source_root=str(paths.results_root),
        config_sha256=training.sha256(os.environ["MTRC_IPT_CONFIG"]),
        revision={"head": "test"},
        smoke_sha256=training.sha256(file),
        device=dict(physical_gpu=0),
    )
    training._atomic_json(tmp_path / "profile.json", data)
    with pytest.raises(ValueError, match="production-smoke"):
        queue.launch(tmp_path, paths, "cuda:0", 1, 30)


def test_sustained_progress_admits_third_and_fourth(paths, monkeypatch):
    jobs = {
        k: dict(peaks={p: dict(peak_reserved_mib=100) for p in ("training", "validation", "inference")})
        for k in phase3.ORDER
    }
    time = [0]
    launches = {}

    def start(paths, key, *args):
        launches[key] = time[0]
        return SimpleNamespace(pid=len(launches), returncode=0, poll=lambda: 0 if time[0] >= 6 else None)

    def tick(interval):
        time[0] += 1

    monkeypatch.setattr(queue, "start", start)
    monkeypatch.setattr(queue.time, "sleep", tick)
    monkeypatch.setattr(
        queue,
        "inventory",
        lambda _: dict(
            memory_total_mib=90000, memory_used_mib=10, utilization_percent=99 if time[0] == 1 else 30
        ),
    )
    monkeypatch.setattr(queue, "check_progress", lambda *a: dict(healthy=True))
    monkeypatch.setattr(reports, "generate", lambda p: p.run_id)
    data = dict(jobs=jobs, device=dict(physical_gpu=0))
    assert queue.queue(paths, data, "cuda:0", 4, 30) == paths.run_id
    assert launches == {BASIC: 0, EDVR: 0, BPC: 3, WB: 5}


def test_preflight_rejects_wrong_general_identity(paths):
    exp = runner.prepare(BASIC, paths)
    root = Path(exp["init_dir"])
    training._atomic_json(
        root / "config_snapshot.json", dict(experiment={}, experiment_id="exp04_basicvsrpp")
    )
    training._atomic_json(root / "status.json", dict(state="completed"))
    with pytest.raises(ValueError, match="Incompatible General"):
        phase3.verify_source(exp)


def test_smoke_protects_production_output_and_dataset(paths):
    from scripts.phase3_smoke import setup

    for folder in (
        paths.results_root / "evaluation" / "bad",
        paths.block_v1_root / "bad",
        paths.results_root / "runs" / "bad",
    ):
        with pytest.raises(ValueError, match="outside datasets"):
            setup(folder, paths, True)
        assert not folder.exists()
