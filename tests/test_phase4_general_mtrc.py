"""Isolated Exp10 protocol tests. No release assets or model scores required."""

import csv
from pathlib import Path
import math
import random

import cv2
import numpy as np
import pytest
import torch

from ipt_experiments import manifest, phase4, phase4_data as data, phase4_init as init
from ipt_experiments import phase4_metrics as metrics, phase4_evaluation as scoring
from ipt_experiments import selection, settings
from ipt_experiments.gpu import Peaks
from ipt_experiments.training import _atomic_json, sha256
from models.stage3_trcm import TRCM_TRAINABLE_TOP
from training import train_trcm_general as trainer


@pytest.fixture(scope="module")
def cfgpath(tmp_path_factory):
    path = tmp_path_factory.mktemp("general") / "model.cfg"
    init.make_config(path, init.protocol())
    return path


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def frames(root, split="val", total=6):
    for part in ("blur", "sharp", "mask"):
        (root / f"{split}_{part}/001").mkdir(parents=True)
    for i in range(1, total + 1):
        img = np.full((32, 32), 100 + i, np.uint8)
        cv2.imwrite(str(root / f"{split}_sharp/001/{i}.png"), img)
        img[2:26, 2:26] = i
        img[30, 30] = i if i == 3 else img[30, 30]
        cv2.imwrite(str(root / f"{split}_blur/001/{i}.png"), img)
    mask = root / f"{split}_mask/001"
    (mask / "blind_pixel_coords.csv").write_text(
        "x,y\n" + "".join(f"{x},{y}\n" for x in range(2, 26) for y in range(2, 26))
    )
    (mask / "flash_pixel_coords.csv").write_text("frame_name,x,y\n3.png,30,30\n3.png,2,2\n")
    return manifest.build(*(root / f"{split}_{k}" for k in ("blur", "sharp", "mask")), split, total - 4)


def test_whitelist_rejects_unclassified():
    for k in ("restoration_network.unknown.weight", "x.detect_net.weight"):
        with pytest.raises(ValueError, match="Unclassified"):
            init.category(k)


def test_all_trcm_fresh_and_auxiliary_frozen(cfgpath):
    _, model = init.native(cfgpath)
    state = model.restoration_network.state_dict()
    d = model.degradation_learning_network.state_dict()
    spatial = {k: t for k, t in state.items() if k.split(".")[0] in init.SPATIAL}

    class OnlyDetector(dict):
        def __getitem__(self, k):
            assert k.split(".")[0] in init.DETECT
            return super().__getitem__(k)

    legacy = OnlyDetector({k: torch.full_like(v, 1) for k, v in state.items()})
    audit = init.assemble(model, d, spatial, legacy)
    rows = audit["tensors"]
    assert len(rows) == 1323
    assert sum(x["trainable"] for x in rows.values()) == 476
    assert sum(x["elements"] for x in rows.values() if x["trainable"]) == 3535819
    assert all(
        x["source"] == "native" and not x["changed"]
        for x in rows.values()
        if x["trainable"] or x["group"] == "r_conv"
    )
    assert sum(x["source"] == "stage3_init.pt" for x in rows.values()) == 14
    assert sum(m["buffers"] for m in audit["modules"].values()) == len(list(model.buffers()))
    with pytest.raises(ValueError, match="Spatial Res"):
        init.assemble(model, d, {**spatial, "trc_head.extra": torch.zeros(1)}, legacy)
    with torch.no_grad():
        model.restoration_network.blind_res_conv1.weight.zero_()
    assert init.frozen(model) != audit["frozen_sha256"]


def test_source_sha_checked_before_deserialization(tmp_path, monkeypatch):
    (tmp_path / "stage1_model.pt").write_bytes(b"missing source")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("premature load"))
    with pytest.raises(ValueError, match="changed"):
        init.build(tmp_path, tmp_path / "init")


def test_zero_head_and_unused_kr(cfgpath):
    cfg, m = init.native(cfgpath)
    m.eval()
    x = torch.rand(1, 1, 5, 32, 32)
    with torch.inference_mode():
        o = metrics.infer_window(m, x, "original_fp32", cfg)
        assert torch.equal(o["Y_Res"], o["Y_final"]) and not torch.count_nonzero(o["delta_T"])
        # Make the head nonzero first, so the KR check is meaningful.
        m.restoration_network.trc_head.net[-1].weight.fill_(0.05)
        before = metrics.infer_window(m, x, "original_fp32", cfg)
        assert torch.count_nonzero(before["delta_T"])
        for p in m.restoration_network.r_conv.parameters():
            p.add_(10.0)
        after = metrics.infer_window(m, x, "original_fp32", cfg)
        assert all(torch.equal(before[k], after[k]) for k in ("Y_Res", "Y_final", "M_b", "delta_T"))


def test_optimizer_scope_and_frozen_modes(cfgpath):
    _, m = init.native(cfgpath)
    trainer.train_mode(m)
    opt, sched = trainer.optimizer(m, init.protocol())
    assert len(opt.param_groups) == len(TRCM_TRAINABLE_TOP) == 7 and not opt.state
    assert not m.restoration_network.detect_net.training and not m.degradation_learning_network.training
    assert m.restoration_network.trc_head.training and sched.T_max == 100 and sched.eta_min == 1e-6
    opt.param_groups[0]["params"].append(next(m.degradation_learning_network.parameters()))
    with pytest.raises(ValueError):
        trainer.verify_groups(m, opt)


def test_full_window_loss(cfgpath):
    cfg, _ = init.native(cfgpath)
    x = torch.zeros(1, 1, 224, 224)
    mask = x.bool()
    mask[..., 0, 0] = True
    d = x + 0.25
    loss, parts = metrics.PaperLoss(cfg)(dict(delta_T=d, res=x - 1), x + 0.75, mask)
    assert cfg.s2_blockv1_central_size == 0
    assert parts["L_target"] == 0.5 and parts["L_zero"] == 0.25 and float(loss) == pytest.approx(0.55)


def test_flash_static_five_frames_and_flip(tmp_path, monkeypatch):
    rows = frames(tmp_path, "train")
    d = data.training_set(tmp_path, rows, 32)
    monkeypatch.setattr(random, "random", lambda: 0.0)
    x, y, name, blind = d[0]
    assert name == "001/3.png" and x.shape == (5, 1, 32, 32) and y[0, 0, 0] == pytest.approx(103 / 255)
    assert torch.equal((x[:, 0, 1, 1] * 255).round(), torch.tensor([101.0, 102.0, 3.0, 104.0, 105.0]))
    assert int(blind.sum()) == 577 and blind[0, 1, 1] and not d[1][3][0, 1, 1]
    a, b, m, n = data.Frames(rows)[0]
    assert n == name and a.shape == (1, 5, 32, 32) and torch.equal(m.flip((1, 2)), blind)


def test_train_isolation_and_overrides(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        data.audit_general(tmp_path / "data_block_v1")
    path = tmp_path / "train_blur"
    path.mkdir()
    f = path / "frame.png"
    f.write_bytes(b"example")
    (tmp_path / "other").hardlink_to(f)
    with pytest.raises(ValueError, match="Hard link"):
        data.guard(path)
    f.unlink()
    f.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="symlink"):
        data.guard(path)
    monkeypatch.setenv("MTRC_IPT_DATASET_ROOT", "/wrong")
    monkeypatch.setattr("sys.argv", ["phase4", "preflight"])
    with pytest.raises(ValueError, match="overrides"):
        phase4.main()


def test_no_test_traversal(tmp_path, monkeypatch):
    frames(tmp_path, "train")
    frames(tmp_path, "val")
    (tmp_path / "test_blur").symlink_to(tmp_path / "train_blur")
    original = Path.rglob

    def protected(self, pattern):
        assert self.name.startswith(("train_", "val_"))
        return original(self, pattern)

    monkeypatch.setattr(Path, "rglob", protected)
    with pytest.raises(ValueError, match="Unverified General"):
        data.audit_general(tmp_path)


def test_general_pooled_psnr_and_strict_or():
    rows = []
    for d, n in ((5, 1), (10, 3)):
        y = np.zeros((32, 32), np.uint8)
        m = np.zeros_like(y, bool)
        m[0, :n] = True
        pred = np.full_like(y, (d + 0.4) / 255, dtype=np.float32)
        rows.append(metrics.general_row(f"001/{d}.png", pred, y, m))
    r = metrics.general_summary(rows)[-1]
    assert r["blind_count"] == 4 and r["blind_psnr"] == pytest.approx(10 * math.log10(255**2 * 4 / 325))
    assert r["psnr"] == pytest.approx(np.mean([x["psnr"] for x in rows]))
    assert [r[f"blind_operable_rate_{k}"] for k in (5, 10, 20)] == [0, 25, 100]


def test_selection_independent_of_patience():
    p = init.protocol()
    stop, winners = {}, {}
    for i in range(1, 31):
        trainer.advance(stop, winners, p, dict(epoch=i, val_blind_psnr=30.0 + 0.01 * (i > 1), val_L_TRC=i))
        assert stop["stopped"] == (i == 30)
    assert stop["reference_epoch"] == 1 and stop["bad_epochs"] == 29 and stop["best_epoch"] == 2
    assert winners[trainer.TRC]["epoch"] == 1 and winners[init.METRIC]["epoch"] == 2
    assert selection.finished(
        dict(early_stopping=stop, winners=winners, last=dict(epoch=30)), 100, trainer.policy(p)
    )


def test_cumulative_reset_and_budget():
    p = init.protocol()
    a, b = {}, {}
    for i in range(1, 101):
        trainer.advance(a, b, p, dict(epoch=i, val_blind_psnr=25.0 + i * 0.004, val_L_TRC=1.0))
        if i == 4:
            assert a["bad_epochs"] == 0
    assert a["actual_epochs"] == 100 and a["stop_reason"] == "potentially_not_converged"


def test_region_consistency():
    b = np.zeros((40, 40), bool)
    b[2:20, 2:20] = True
    b[29:32, 29:32] = True
    masks, _ = scoring.paired_outputs.masks_for(b)
    s = scoring.topology(masks)
    assert s["depth_outside_interior"] == s["depth_boundary_overlap"] == 1
    assert s["depth_overlap"] == s["interior_uncovered"] == 0


def test_five_targets_one_forward_tables(tmp_path, cfgpath, monkeypatch):
    rows = frames(tmp_path)
    cfg, m = init.native(cfgpath)
    calls = []
    h = m.register_forward_pre_hook(lambda module, inputs: calls.append(inputs[0].shape))
    for target in data.TARGETS:
        info = dict(ids_sha256=manifest.digest(manifest.ids(rows)), checkpoint_sha256="s", severity=target)
        scoring.target_scores(
            m, cfg, rows, target, torch.device("cpu"), tmp_path / target, info, shape=(32, 32)
        )
        assert (tmp_path / target / "spatial_res/float/001/3.png.npy").exists()
    h.remove()
    assert len(calls) == 10 and all(tuple(x) == (1, 1, 5, 32, 32) for x in calls)
    scoring.tables(tmp_path, "s")
    for k in ("I", "II", "IV"):
        with (tmp_path / f"Table_{k}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["Method"] for r in rows] == ["Input", "Spatial Res", "MTRC-Net"]
        if k == "I":
            assert len(rows[0]["SSIM"].split(".")[1]) == 4 and rows[0]["Blind OR@5"].endswith("%")
    with pytest.raises(ValueError, match="Unpaired"):
        scoring.tables(tmp_path, "wrong")


def test_checkpoint_and_resume_integrity(tmp_path, cfgpath):
    rows = frames(tmp_path)
    train = data.training_set(tmp_path, frames(tmp_path, "train"), 32)
    device = torch.device("cpu")
    p = dict(init.protocol(), epochs=2, min_epochs=2, workers=0, batch_size=1, patch_size=32)

    def run(folder, pause=None, resume=False):
        random.seed(111)
        torch.manual_seed(211)
        cfg, model = init.native(cfgpath)
        return trainer.fit(
            folder,
            cfg,
            model,
            train,
            rows,
            p,
            device,
            "cfg",
            init.frozen(model),
            Peaks(folder, device),
            steps=1,
            pause_after=pause,
            resume=resume,
        )

    r = tmp_path / "resumed"
    assert run(r, 1) is None
    with pytest.raises(ValueError, match="Training not finished"):
        trainer.verified(r, p, "cfg")
    with pytest.raises(ValueError, match="Snapshot"):
        trainer.verified(r, p, "wrong", False)
    result = run(r, resume=True)
    base = tmp_path / "base"
    continuous = run(base)
    a, b = trainer.load_state(r, result, "last"), trainer.load_state(base, continuous, "last")
    assert a["scheduler"] == b["scheduler"] and a["early_stopping"] == b["early_stopping"]
    assert a["global_step"] == 2 and all(torch.equal(t, b["model"][k]) for k, t in a["model"].items())
    assert a["scheduler"]["last_epoch"] == 2
    assert sha256(r / "best_val_blind_psnr.pt") == result["winners"][init.METRIC]["sha256"]
    report = init.read(r / "diagnostics/E001.json")
    assert report["training"]["modules"]["mgdf_feature_extractor"]["first_nonzero"] == 0
    assert report["training"]["modules"]["trc_head"]["delta_l2"] > 0
    (r / "best_val_blind_psnr.pt").unlink()
    with pytest.raises(ValueError, match="Wrong published"):
        trainer.verified(r, p, "cfg")
    (r / "selection.json").unlink()
    with pytest.raises(ValueError, match="Published state without selection"):
        run(r, resume=True)


def test_isolated_protocol():
    assert init.ID not in settings.load_experiment_config()["experiments"]
    assert len(data.TARGETS) == 5 and init.protocol()["batch_size"] == 4
    assert init.protocol()["epochs"] == 100 and init.protocol()["patch_size"] == 224
    assert phase4.eta([dict(epoch_seconds=360)])["total_hours"] == {
        "10": 1.0,
        "30": 3.0,
        "50": 5.0,
        "100": 10.0,
    }


def test_reject_wrong_smoke(tmp_path):
    _atomic_json(tmp_path / "smoke_pass.json", dict(snapshot="bad"))
    _atomic_json(tmp_path / "snapshot.json", dict(mode="formal"))
    with pytest.raises(ValueError, match="incompatible"):
        phase4.check_smoke(tmp_path, {})


def test_exclusive_and_lock(tmp_path, monkeypatch):
    with phase4.lock(tmp_path / "run.lock"):
        with pytest.raises(BlockingIOError):
            with phase4.lock(tmp_path / "run.lock"):
                pytest.fail("duplicate launch")
    monkeypatch.setattr(phase4.subprocess, "check_output", lambda *a, **k: "9999999\n")
    with pytest.raises(ValueError, match="in use"):
        phase4.exclusive(0)
    with pytest.raises(ValueError):
        phase4.identifier("../overwrite")


def test_unfinished_run_never_reaches_evaluation(tmp_path, monkeypatch):
    def reject(*_args):
        pytest.fail("premature traversal of tests")

    monkeypatch.setattr(phase4, "final_manifests", reject)
    with pytest.raises(FileNotFoundError, match="selection.json"):
        phase4.run_final(tmp_path, {"snapshot": "missing"}, None, None, None, None, {}, None, None, None)


def test_complete_seal_before_opening_test_data(tmp_path, monkeypatch):
    stub = tmp_path / "selection.json"
    _atomic_json(stub, dict(example=True))
    meta = dict(snapshot="s", winners={init.METRIC: dict(epoch=30, sha256="hash")})
    monkeypatch.setattr(phase4, "verified", lambda *_: meta)
    monkeypatch.setattr(phase4, "load_state", lambda *_: {"model": {}})

    def stop_at_boundary(*args):
        seal = init.read(tmp_path / "sealed.json")
        assert seal["epoch"] == 30 and seal["sha256"] == "hash"
        assert seal["selection_sha256"] == sha256(stub)
        raise RuntimeError("sealed before manifest")

    monkeypatch.setattr(phase4, "final_manifests", stop_at_boundary)
    with pytest.raises(RuntimeError, match="sealed before manifest"):
        phase4.run_final(
            tmp_path, meta, None, torch.nn.Identity(), None, {"tensors": {}}, {}, None, None, None
        )
