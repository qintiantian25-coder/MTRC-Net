import configparser
import csv
import json
import math
import random

import cv2
import numpy as np
import pytest
import torch

from ipt_experiments import manifest, runner, scheduler, settings, stage3
from ipt_experiments.balanced import epoch_metrics, region_balanced_l1
from ipt_experiments.data import PairedFrameDataset
from ipt_experiments.inference import full_outputs
from ipt_experiments.paired_outputs import NODES, gain_rows, masks_for, pool, region_sums, score_pair
from ipt_experiments.training import _loss_baseline
from ipt_experiments.video_diagnostics import identity_metrics, record, scheduled
from models.mtrc_net import build_mtrc_net
from scripts.extend_phase2_config import extend
from scripts.phase2 import ABLATIONS, frozen_evidence, res_only
from scripts.verify_pipeline import fixtures

FULL, EDVR, BASIC = settings.PHASE2


@pytest.fixture
def extended(tmp_path, monkeypatch):
    source = tmp_path / "base.toml"
    source.write_text(
        settings.EXPERIMENTS_CONFIG.read_text().replace("edvr_standard = 4096", "edvr_standard = 17500")
    )
    output = tmp_path / "extended.toml"
    extend(source, output)
    for key, value in dict(
        CONFIG=output, RESULTS_ROOT=tmp_path / "results", CHECKPOINT_ROOT=tmp_path
    ).items():
        monkeypatch.setenv("MTRC_IPT_" + key, str(value))
    return settings.load_paths().bind("block_v1", "test")


def test_calibration_preserved_and_extension_exclusive(extended, tmp_path):
    base = tmp_path / "base.toml"
    old = settings.load_experiment_config({"MTRC_IPT_CONFIG": base})
    new = settings.load_experiment_config()
    assert len(old["experiments"]) == 6 and len(new["experiments"]) == 9
    for key, exp in old["experiments"].items():
        assert new["experiments"][key] == exp
    assert new["gpu_min_free_mib"] == dict(old["gpu_min_free_mib"], full=73728)
    output = tmp_path / "extended.toml"
    content = output.read_bytes()
    with pytest.raises(FileExistsError):
        extend(base, output)
    with pytest.raises(ValueError):
        extend(output, tmp_path / "duplicate.toml")
    assert output.read_bytes() == content
    assert [k for k, _, _ in settings.jobs(extended)] == list(old["experiments"])
    assert len(list(scheduler.plan_rows(extended))) == 6
    rows = list(scheduler.plan_rows(extended, list(settings.PHASE2)))
    assert [len(r["targets"]) for r in rows] == [4, 5, 5]
    assert [r["min_free_mib"] for r in rows] == [73728, 17500, 5120]
    assert [r["epochs"] for r in rows] == [10, 100, 100]
    assert any("train_mask" in f for f in rows[1]["missing"])
    assert (
        scheduler._choose_free_gpu(
            set(),
            new["runtime"],
            "auto",
            73728,
            [
                dict(index=0, utilization_percent=0, memory_total_mib=80000, memory_used_mib=6273),
                dict(index=1, utilization_percent=0, memory_total_mib=80000, memory_used_mib=6272),
            ],
        )
        == 1
    )


@pytest.mark.parametrize("key,parent,patch", [(EDVR, "exp03_edvr", 128), (BASIC, "exp04_basicvsrpp", 256)])
def test_videos_only_change_supervision(extended, key, parent, patch):
    bound = extended.bind("general", "test")
    exp, old = [runner.prepare(k, bound) for k in (key, parent)]
    assert bound.run(exp) != bound.run(old)
    assert exp["loss"] == "region_balanced_l1" and "loss" not in old
    assert exp["lambda_normal"] == 1.0 and exp["patch_size"] == patch
    assert exp["selection_metric"] == "val_blind_psnr" and exp["variant"] == "standard"
    assert exp["early_stopping"]["min_delta"] == 0.01 and exp["min_epochs"] == 40
    assert all(exp[k] == v for k, v in old.items() if k != "name")
    assert "init_dir" not in exp
    assert settings.targets(bound, exp) == ["general", *manifest.SEVERITIES]
    with pytest.raises(ValueError):
        runner.prepare(key, extended, finetune={"epochs": 1, "from_general_run": "phase1"})


@pytest.mark.parametrize("variable,value", [("CAPACITY", "light"), ("SPYNET", "random")])
def test_illegal_phase2_video_override(extended, monkeypatch, variable, value):
    monkeypatch.setenv("MTRC_IPT_" + variable, value)
    with pytest.raises(ValueError):
        settings.load_experiment_config()


def test_quick_config_does_not_change_official_budget(extended, tmp_path):
    env = fixtures(tmp_path / "quick", real_init=True, keys=[FULL, EDVR, BASIC])
    quick = settings.load_experiment_config(env)
    assert quick["verification_only"] and quick["experiments"][FULL]["epochs"] == 2
    assert quick["experiments"][EDVR]["batch_size"] == 1
    assert (
        quick["experiments"][BASIC]["spynet_pretrained"]
        == settings.load_experiment_config()["experiments"][BASIC]["spynet_pretrained"]
    )
    assert settings.load_experiment_config()["experiments"][FULL]["epochs"] == 10


def test_full_variant_entry_and_single_forward(extended):
    exp = runner.prepare(FULL, extended)
    assert stage3.MODES["full"] == ("dense", True)
    assert settings.targets(extended, exp) == list(manifest.SEVERITIES)
    assert not exp.get("early_stopping")
    path = runner._trcm_config(FULL, exp, extended, False, "cuda:0")
    cfg, model = build_mtrc_net(path, verbose=False)
    stage3.verify(model, cfg, "full")
    assert (cfg.batch_size, cfg.patch_size, cfg.num_epochs) == (4, 224, 10)
    calls = []
    model.register_forward_hook(lambda *args: calls.append(1))
    model.eval()
    x = torch.rand(1, 5, 1, 32, 32)
    with torch.inference_mode():
        paired = full_outputs(model, x, cfg)
        expected = res_only(model.restoration_network, x[:, 2])
        assert len(calls) == 1 and torch.equal(paired["spatial_res"], expected)
        outputs = model.mtrc_outputs()
        assert torch.equal(outputs["Y_final"], paired["full"])
        assert torch.equal(paired["input"], x[:, 2])
    model.restoration_network.trcm_module.explicit_differences = False
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        stage3.verify(model, cfg, "full")
    for key in ABLATIONS:
        old = runner.prepare(key, extended)
        old_cfg = configparser.ConfigParser()
        old_cfg.read(runner._trcm_config(key, old, extended, False, "cuda:0"))
        assert "ipt_experiment_id" not in old_cfg["training"]
        assert settings.targets(extended, old) == ["Q30"]


def test_mixed_regions_use_sample_then_batch_mean_and_fp32():
    pred = torch.tensor([1, 2, 3, 4, 1, 3, 8, 4], dtype=torch.float16).reshape(2, 1, 1, 4).requires_grad_()
    mask = torch.tensor([1, 0, 0, 0, 1, 1, 1, 0], dtype=torch.bool).reshape_as(pred)
    target = torch.zeros_like(pred)
    loss, metrics = region_balanced_l1(pred, target, mask, 0.5)
    assert loss.dtype == torch.float32
    assert metrics["loss_blind"] == 2.5 and metrics["loss_normal"] == 3.5
    assert loss.item() == 4.25
    assert epoch_metrics([metrics, metrics])["blind_pixel_count"] == 8
    assert epoch_metrics([metrics])["blind_pixel_ratio"] == 0.5
    assert _loss_baseline(pred, target, "edvr", pred.device).item() == pred.mean().item()
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0, 0, 0, 0] == 0.5


@pytest.mark.parametrize("all_blind", [True, False])
def test_empty_region_is_zero_with_finite_gradient(all_blind):
    x = torch.ones(2, 1, 3, 3, requires_grad=True)
    loss, stats = region_balanced_l1(x, torch.zeros_like(x), torch.full_like(x, all_blind, dtype=torch.bool))
    assert loss.item() == 1 and stats["loss_normal" if all_blind else "loss_blind"] == 0
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_center_static_flash_union_and_synchronized_augmentation(tmp_path, monkeypatch):
    array = np.zeros((10, 10), np.uint8)
    array[4, 4] = array[3, 5] = 255
    for f in range(5):
        for part in ("blur", "sharp"):
            path = tmp_path / f"train_{part}/seq/{f}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), array)
    ds = PairedFrameDataset(tmp_path, "train", 6, sequence=True, training_mask=True)
    with pytest.raises(FileNotFoundError):
        ds[0]
    root = tmp_path / "train_mask/seq"
    root.mkdir(parents=True)
    (root / "blind_pixel_coords.csv").write_text("x,y\n4,4\n")
    (root / "flash_pixel_coords.csv").write_text("frame_name,x,y\n2.png,5,3\n2.png,4,4\n1.png,3,3\n")
    offsets = iter([2, 1])
    monkeypatch.setattr(random, "randint", lambda a, b: next(offsets))
    monkeypatch.setattr(random, "random", lambda: 0.1)
    frames, gt, name, mask = ds[0]
    assert frames.shape == (5, 1, 6, 6) and name == "seq/2.png"
    assert mask.sum() == 2 and mask.dtype == torch.bool and mask[0, 3, 2] and mask[0, 4, 1]
    assert torch.equal(mask, gt.bool()) and torch.equal(frames[2], gt)
    assert len(PairedFrameDataset(tmp_path, "train", sequence=True)[0]) == 3


def test_depth_partition_is_conditional_and_zero_regions_are_explicit():
    blind = np.zeros((14, 14), bool)
    blind[3:6, 3:6] = True
    masks, parts = masks_for(blind)
    assert not masks["interior"].any() and masks["depth_2_4"].any() and "interior" not in parts
    zero = np.zeros(blind.shape)
    stats = region_sums(zero, zero, masks, parts)
    rows = {r["region"]: r for r in pool([stats])}
    assert rows["full"]["sse_ratio"] is None and rows["interior"]["psnr"] is None
    assert rows["interior"]["pixels"] == 0
    blind[1:12, 1:12] = True
    assert "interior" in masks_for(blind)[1]


def test_pooled_statistics_are_not_means_of_psnr():
    a, b = [{"full": (n, sse), "blind": (n, sse)} for n, sse in [(1, 16.0), (3, 3.0)]]
    spatial = pool([a, b])
    full = pool([{"full": (4, 8.0), "blind": (4, 8.0)}])
    gain = list(gain_rows(spatial, full))[0]
    assert spatial[0]["sse"] == 19.0 and spatial[0]["pixels"] == 4
    assert gain["psnr_gain_db"] == pytest.approx(10 * math.log10(19 / 8))
    assert gain["sse_reduction"] == 11 and gain["relative_sse_reduction"] == pytest.approx(11 / 19)
    with pytest.raises(ValueError):
        list(gain_rows(spatial, full[::-1]))


def test_paired_score_uses_raw_fp32_and_per_sequence_sse(tmp_path):
    rows = []
    for seq in ("a", "b"):
        mask = tmp_path / "test_mask" / seq / "blind_pixel_coords.csv"
        mask.parent.mkdir(parents=True)
        mask.write_text("x,y\n1,1\n")
        for i in range(2):
            name = f"{seq}/{i}.png"
            target = tmp_path / name
            target.parent.mkdir(exist_ok=True)
            assert cv2.imwrite(str(target), np.zeros((5, 5), np.uint8))
            rows.append(
                dict(
                    sequence=seq,
                    image=name,
                    mask_path=str(mask),
                    gt_path=str(target),
                    center_frame=target.name,
                    input_path=str(target),
                )
            )
            for node, value in zip(NODES, (0, 0.4, 0.2), strict=True):
                root = tmp_path / node
                for prefix in ("float", "predictions"):
                    (root / prefix / seq).mkdir(parents=True, exist_ok=True)
                raw = np.full((5, 5), value / 255, dtype=np.float32)
                np.save(root / "float" / (name + ".npy"), raw)
                assert cv2.imwrite(str(root / "predictions" / name), np.rint(raw * 255).astype(np.uint8))
    marker = score_pair(tmp_path, rows, dict(severity="Q06", ids_sha256="centers", checkpoint_sha256="best"))
    assert len(json.loads(marker.read_text())["summaries"]) == 3
    meta = json.loads((tmp_path / "spatial_res/summary.json").read_text())
    assert meta["method"] == "Spatial Res"
    with open(meta["per_sequence"]) as stream:
        records = [r for r in csv.DictReader(stream) if r["region"] == "full"]
    assert [r["sequence"] for r in records] == ["a", "b"]
    assert all(int(r["pixels"]) == 50 and float(r["sse"]) == pytest.approx(8.0) for r in records)
    with (tmp_path / "pooled_gains.csv").open() as stream:
        gain = next(csv.DictReader(stream))
    assert float(gain["sse_reduction"]) == pytest.approx(12)
    assert float(gain["relative_sse_reduction"]) == pytest.approx(0.75)
    assert float(gain["psnr_gain_db"]) == pytest.approx(10 * math.log10(4))


def test_identity_diagnostics_no_rng_or_parameter_changes(tmp_path):
    assert [k for k in range(1, 101) if scheduled(k)] == [1, 5, 10, 20, 30, 40, 60, 80, 100]
    source = np.zeros((2, 2), np.float32)
    target = np.full((2, 2), 20, np.uint8)
    mask = np.array([[1, 0], [0, 1]], bool)
    sample = identity_metrics(source, source + 0.4 / 255, target, mask)
    sample["image"] = "fixed"
    assert sample["input_blind_psnr"] == sample["output_blind_psnr"] < sample["float_blind_psnr"]
    assert sample["blind_uint8_changed_ratio"] == 0 and sample["blind_mean_abs_residual"] == pytest.approx(
        0.4
    )
    model = torch.nn.Linear(2, 1)
    rng = torch.get_rng_state()
    gradients = [dict(gradient_norm=0.1)]
    record(tmp_path, 1, model, sample, gradients)
    with torch.no_grad():
        model.bias.add_(1)
    bias = model.bias.clone()
    record(tmp_path, 5, model, sample, gradients)
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(model.bias, bias)
    assert json.loads((tmp_path / "diagnostics/E005.json").read_text())[
        "parameter_delta_l2"
    ] == pytest.approx(1)
    with pytest.raises(ValueError):
        record(tmp_path, 10, model, dict(sample, image="shifted"), gradients)


def test_spatial_audit_accepts_legacy_frozen_hash_and_rejects_change(extended):
    for path in (extended.stage1_checkpoint, extended.trcm_init_checkpoint):
        path.write_text(path.name)
    for key in (*ABLATIONS, FULL):
        root = extended.run(runner.prepare(key, extended))
        root.mkdir(parents=True)
        init = {str(p): runner.sha256(p) for p in (extended.stage1_checkpoint, extended.trcm_init_checkpoint)}
        (root / "config_snapshot.json").write_text(
            json.dumps(
                dict(
                    experiment_id=key,
                    run_id="test",
                    verification_only=False,
                    init_sha256=init,
                    training_revision={},
                )
            )
        )
        (root / "status.json").write_text('{"state":"completed"}')
        for name in ("start_0", "end"):
            audit = dict(frozen_sha256="same", trainable_sha256=name)
            if key == FULL:
                audit["res_sha256"] = "res"
            (root / f"parameters_{name}.json").write_text(json.dumps(audit))
    assert frozen_evidence(extended, ["test"] * 3)[FULL]["res_sha256"] == "res"
    (root / "parameters_end.json").write_text(json.dumps(dict(audit, res_sha256="wrong")))
    with pytest.raises(ValueError, match="Spatial Res changed"):
        frozen_evidence(extended, ["test"] * 3)


def test_stage3_hash_tampering_detected(tmp_path):
    directory = tmp_path / "model_stage2"
    directory.mkdir()
    (tmp_path / "inference.cfg").write_text("full")
    hashes = {"inference.cfg": runner.sha256(tmp_path / "inference.cfg")}
    for name in ("latest.pt", "model_best_blockv1_trc.pt"):
        (directory / name).write_text("checkpoint")
        hashes[name] = runner.sha256(directory / name)
    (tmp_path / "stage3_hashes.json").write_text(json.dumps(hashes))
    stage3.check_files(tmp_path)
    (directory / "latest.pt").write_text("modified")
    with pytest.raises(ValueError, match="Changed"):
        stage3.check_files(tmp_path)


def test_exp07_formal_history_uses_strict_minimum_and_earliest_tie(tmp_path):
    from scripts.phase2 import stage3_selection

    folder = tmp_path / "model_stage2"
    folder.mkdir()
    path = folder / "model_best_blockv1_trc.pt"
    values = {1: 0.2500000001, 5: 0.25, 10: 0.25}
    with (tmp_path / "epochs.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "global_step", "val_trc"))
        for i in range(1, 11):
            writer.writerow((i, i * 264, values.get(i)))
    torch.save(dict(epoch=4, best_blockv1_trc=0.25), path)
    assert stage3_selection(tmp_path, "best", False)["epoch"] == 5
    torch.save(dict(epoch=9, best_blockv1_trc=0.25), path)
    with pytest.raises(ValueError, match="validation history"):
        stage3_selection(tmp_path, "best", False)


def test_phase2_production_smoke_inherits_both_batch_sizes(extended, tmp_path, monkeypatch):
    from scripts import verify_pipeline

    calls = []
    monkeypatch.setattr(
        verify_pipeline, "block_subset", lambda path, batch, **kwargs: calls.append((batch, kwargs))
    )
    folder = tmp_path / "production"
    folder.mkdir()
    env = fixtures(folder, mode="production-smoke", keys=[FULL, EDVR, BASIC])
    cfg = settings.load_experiment_config(env)
    assert calls[0][0] == 4 and calls[0][1]["general_batch"] == 1 and calls[0][1]["all_levels"]
    experiments = cfg["experiments"]
    assert [experiments[key]["patch_size"] for key in (FULL, EDVR, BASIC)] == [224, 128, 256]
    assert all(experiments[key]["epochs"] == 2 for key in (FULL, EDVR, BASIC))
    assert cfg["runtime"]["workers"] == settings.load_experiment_config()["runtime"]["workers"]


def test_training_mask_rejects_missing_flash(extended, tmp_path):
    folder = tmp_path / "quick"
    env = fixtures(folder, real_init=True, keys=[EDVR])
    exp = settings.load_experiment_config(env)["experiments"][EDVR]
    from dataclasses import replace

    bound = replace(extended, general_root=folder / "general").bind("general", "test")
    manifest.check_training(bound, exp)
    (folder / "general/train_mask/seq/flash_pixel_coords.csv").unlink()
    with pytest.raises(FileNotFoundError, match="flash_pixel_coords"):
        manifest.check_training(bound, exp)
