import copy
import csv
import json

import numpy as np
import pytest
import torch

from inference.mtrc_inference import infer_window
from ipt_experiments import exp15 as ex, manifest, stage3
from ipt_experiments.exp15_diagnostics import Diagnostics
from ipt_experiments.exp15_evaluation import PROTOCOL, check_archive, score_rows
from ipt_experiments.evaluation import write_csv
from ipt_experiments.paired_outputs import masks_for
from models import candidate_reliability as cr
from models.model import ImageBWarp
from models.mtrc_net import build_mtrc_net
from models.stage3_trcm import compose_trcm_features, neighbor_slots, unfold_taps


def config(tmp_path, mode=None):
    cfg = ex.base_config(tmp_path, tmp_path / "s1.pt", tmp_path / "init.pt", tmp_path)
    if mode:
        cfg.read(ex.OVERLAY)
        cfg["exp15"]["candidate_reliability"] = mode
    path = tmp_path / f"{mode}.cfg"
    path.write_text(ex.render(cfg))
    return path


def test_protocol_and_legacy_defaults(tmp_path):
    original = ex.parser(config(tmp_path))
    soft = ex.parser(config(tmp_path, ex.SOFT))
    assert dict(soft["exp15"])["experiment_id"] == ex.EXPERIMENT
    del soft["exp15"]
    ex.compare_configs(original, soft)
    soft["training"]["patch_size"] = "160"
    with pytest.raises(ValueError, match="patch_size"):
        ex.compare_configs(original, soft)
    with pytest.raises(ValueError, match="candidate_reliability"):
        build_mtrc_net(config(tmp_path, "unknown"))


def test_same_rng_full_model_and_detector(tmp_path, monkeypatch):
    x = torch.rand(1, 1, 5, 32, 32)
    runs = []
    for mode in (None, ex.BASE, ex.SOFT):
        torch.manual_seed(1234)
        cfg, model = build_mtrc_net(config(tmp_path, mode), False)
        stage3.verify(model, cfg, "full")
        assert cfg.candidate_reliability == (mode or ex.BASE)
        rn = model.restoration_network
        assert not any(p.requires_grad for p in rn.detect_net.parameters())
        # Exercise a non-degenerate head even without external checkpoints.
        with torch.no_grad():
            rn.trcm_head.net[-1].weight.fill_(0.01)
            rn.trcm_head.net[-1].bias.fill_(0.05)
        state = ex.identity(model)
        rng = torch.get_rng_state()
        model.eval()
        features = []
        rn.trcm_head.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().clone()))
        if mode == ex.SOFT:
            rn.trcm_module.capture_reliability = True
            logits = []
            rn.detect_net.head.register_forward_hook(lambda _, args, out: logits.append(out.detach().clone()))
        result = infer_window(model, x, cfg=cfg)
        assert torch.equal(torch.get_rng_state(), rng)
        if mode != ex.SOFT:
            runs.append((state, rng, features[0], result["Y_final"]))
    for a, b in zip(*runs, strict=True):
        assert torch.equal(a, b) if torch.is_tensor(a) else a == b
    assert state == runs[0][0] and torch.equal(rng, runs[0][1])
    probs, p, v, r = rn.trcm_module.last["reliability"]
    assert len(logits) == 5 and torch.equal(result["blind_detect"], logits[-1].sigmoid())
    for i, t in enumerate(cr.NEIGHBORS):
        assert torch.equal(probs[:, :, t], logits[i].sigmoid())
        assert torch.equal(probs[:, :, t], cr.frame_probability(rn, x[:, :, t : t + 1]))
    assert torch.equal(cr.frame_probability(rn, x[:, :, 2:3]), result["blind_detect"])
    assert torch.equal(features[0][:, 36:], r)
    assert torch.equal(r, v * (1 - p)) and not r.requires_grad
    assert torch.equal(features[0][:, :36], runs[0][2][:, :36] * (1 - p))
    assert ex.identity(model) == state
    for value in (0.0, 1.0):
        monkeypatch.setattr(
            cr, "neighbor_probabilities", lambda owner, frames: torch.full_like(frames, value)
        )
        out = infer_window(model, x, cfg=cfg)
        if value == 0:
            assert torch.equal(features[-1], runs[0][2])
            assert torch.equal(out["Y_final"], runs[0][3])
        else:
            assert not features[-1].any() and out["delta_T"].abs().max() > 0
    monkeypatch.undo()
    # A trainer calls train() again every epoch. Include BN running state in this test.
    rn.detect_net.head.add_module("probe_bn", torch.nn.BatchNorm2d(1, affine=False))
    before = ex.identity(model)
    model.train()
    cr.neighbor_probabilities(rn, x)
    assert not rn.detect_net.training and not rn.detect_net.head.probe_bn.training
    assert ex.identity(model) == before and torch.equal(rng, torch.get_rng_state())
    native = cr.native_trcm_state(model)
    with torch.no_grad():
        rn.trcm_head.net[-1].bias.add_(2)
    cr.restore_native_trcm(model, native)
    assert ex.identity(model) == before


def test_probability_alignment_and_gradients():
    # A rectangular grid, nonzero fractional motion and nonuniform photometry.
    warp = ImageBWarp(1, 5)
    source = (torch.arange(5 * 5 * 7, dtype=torch.float32).reshape(1, 1, 5, 5, 7) / 200).requires_grad_()
    fx = torch.zeros(1, 5, 5, 5, 7)
    fx[:, 0] = 0.25
    fx[:, 1] = -0.5
    fx[:, 2] = 1.2
    fx[:, 3] = -0.6
    fx[:, 0, :, 2, 2] = 0.75
    fx.requires_grad_()
    indices = torch.tensor(neighbor_slots(5, 3)[0])
    _, valid = warp.flow_only(source, fx, return_valid=True)
    v = unfold_taps(valid, 3).index_select(-1, indices)[:, 0].permute(0, 3, 1, 2)
    p, r = cr.weights(warp, source, fx, v, indices)
    assert not p.requires_grad and not r.requires_grad
    assert (r[v == 0] == 0).all() and (v == 0).any()
    for i, t in enumerate(cr.NEIGHBORS):
        for dy in range(3):
            for dx in range(3):
                a, b = dy + 1, dx + 1
                u = 0.75 if (a, b) == (2, 2) else 0.25
                expected = sum(
                    ((1 - u) * source[0, 0, t, y, b] + u * source[0, 0, t, y, b + 1]) / 2 for y in (a - 1, a)
                )
                k = i * 9 + dy * 3 + dx
                torch.testing.assert_close(p[0, k, 2, 2], expected)
                torch.testing.assert_close(r[0, k, 2, 2], 1 - expected)
    assert torch.equal(r[:, 0, 0, 0], r[:, 4, 0, 0])
    _, image = warp(source, fx)
    corr = image * fx[:, 3:4].exp()
    c = unfold_taps(corr, 3).index_select(-1, indices)[:, 0].permute(0, 3, 1, 2)
    head = compose_trcm_features(c, 0.3, r)
    assert torch.isfinite(head).all()
    head[:, :36].square().sum().backward()
    assert torch.isfinite(fx.grad).all() and torch.isfinite(source.grad).all()
    for ch in (0, 1, 2, 3):
        assert fx.grad[:, ch].abs().sum() > 0
    assert source.grad.abs().sum() > 0
    for value in (0.0, 1.0):
        _, edge = cr.weights(warp, torch.full_like(source, value), fx, v, indices)
        assert torch.equal(edge, v * (1 - value))


def test_offline_masks_count_and_sse(tmp_path):
    folder = tmp_path / "mask/001"
    folder.mkdir(parents=True)
    (folder / "blind_pixel_coords.csv").write_text("x,y\n0,0\n")
    (folder / "flash_pixel_coords.csv").write_text("frame_name,x,y\n1.png,1,1\n")
    row = dict(
        mask_path=str(folder / "blind_pixel_coords.csv"),
        image="001/3.png",
        previous_2="1.png",
        previous_1="2.png",
        next_1="4.png",
        next_2="5.png",
    )
    gt = np.zeros((8, 8), np.float64)
    masks, _ = masks_for(np.eye(8, dtype=bool))
    v = torch.ones(1, 36, 8, 8)
    p = torch.full_like(v, 0.5)
    p[:, :, 0, 0] = 1
    p[:, :, 1, 1] = 0
    source = torch.zeros(1, 1, 5, 8, 8)
    source[:, :, :, 0, 0] = 0.5
    source[:, :, 0, 1, 1] = 1
    d = Diagnostics()
    d.add(row, (source, p, v, v * (1 - p)), gt + 0.2, masks, gt, gt + 2, gt + 1)
    stats = d.save(tmp_path)
    assert stats["ibpd"]["all"]["tp"] == 5 and stats["ibpd"]["all"]["iou"] == 1
    assert stats["all_zero_ratio"] == 1 / 64 and stats["no_reliable_ratio"] == 63 / 64
    assert stats["all_zero_mean_abs_delta"] == 0.2
    assert stats["distributions"]["R_valid"]["mean"] == 0.5
    with (tmp_path / "count_vs_gain.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["region"] == "full" and r["count_type"] == "V" and r["candidates"] == "36"
        )
        assert float(row["gain_db"]) == pytest.approx(10 * np.log10(4))
    scores = list(
        score_rows(
            {
                k: [{"full": (1, a)}, {"full": (4, b)}]
                for k, a, b in (("spatial_res", 5, 5), ("exp07", 1, 7), ("exp15", 3, 6))
            }
        )
    )
    assert scores[0]["exp15_vs_exp07_gain_db"] == pytest.approx(10 * np.log10(8 / 9))


def test_archive_requires_original_protocol_and_ids(tmp_path):
    path = tmp_path / "full"
    path.mkdir()
    rows = [dict(image="001/3.png")]
    write_csv(path / "manifest.csv", rows)
    proof = dict(selection=dict(sha256="best"), init_sha256={"init": "original"})
    meta = dict(
        protocol=PROTOCOL,
        severity="Q06",
        images=461,
        split="test",
        test_dataset="block_v1",
        ids_sha256=manifest.digest(manifest.ids(rows)),
        checkpoint_sha256="best",
        init_sha256=proof["init_sha256"],
        verification_only=False,
        manifest_sha256=ex.sha256(path / "manifest.csv"),
    )
    for k in (None, "protocol", "checkpoint_sha256", "ids_sha256", "init_sha256", "manifest_sha256"):
        modified = copy.deepcopy(meta)
        if k:
            modified[k] = "different"
        (path / "summary.json").write_text(json.dumps(modified))
        (tmp_path / "paired.json").write_text(
            json.dumps(
                dict(
                    ids_sha256=meta["ids_sha256"],
                    checkpoint_sha256="best",
                    summaries=dict(full=ex.sha256(path / "summary.json")),
                )
            )
        )
        if k:
            with pytest.raises(ValueError):
                check_archive(tmp_path, rows, proof, "Q06")
        else:
            check_archive(tmp_path, rows, proof, "Q06")


def test_selection_strict_and_resume(tmp_path):
    weights = tmp_path / "model_stage2"
    weights.mkdir()
    (tmp_path / "inference.cfg").write_text("test")
    history = []
    for i in range(1, 11):
        val = {1: 0.51, 5: 0.5, 10: 0.5}.get(i)
        history.append(dict(epoch=i, global_step=i * 264, val_trc=val))
        state = dict(
            variant="full",
            candidate_reliability=ex.SOFT,
            epoch=i - 1,
            global_step=i * 264,
            best_blockv1_trc_epoch=0 if i < 5 else 4,
            best_blockv1_trc=0.51 if i < 5 else 0.5,
            optimizer_R_state_dict={"state": {"x": 1}},
            scheduler_R_state_dict={"last_epoch": i},
        )
        if i in (1, 5):
            torch.save(state, weights / ex.BEST)
        if i in (3, 10):
            torch.save(state, weights / "latest.pt")
            write_csv(tmp_path / "epochs.csv", history)
            hashes = {
                p.name: ex.sha256(p)
                for p in (tmp_path / "inference.cfg", weights / ex.BEST, weights / "latest.pt")
            }
            (tmp_path / "stage3_hashes.json").write_text(json.dumps(hashes))
            selected = ex.verify_selection(tmp_path, i, 264, ex.SOFT, partial=i < 10)
            assert selected["epoch"] == (1 if i == 3 else 5)
    with pytest.raises(ValueError):
        ex.verify_selection(tmp_path, 10, 264, ex.BASE)
    (weights / "latest.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint"):
        ex.verify_selection(tmp_path, 10, 264, ex.SOFT)


def test_formal_resume_proof_and_frozen_guard(tmp_path, monkeypatch):
    cfg = ex.parser(config(tmp_path, ex.SOFT))
    snap = dict(verification_only=False, archive=dict(data_manifests={"val": "a"}), revision=dict(head="1"))
    (tmp_path / "config_snapshot.json").write_text(json.dumps(snap))
    (tmp_path / "inference.cfg").write_text(ex.render(cfg))
    ex.check_snapshot(tmp_path, cfg, snap)
    for key in ("revision", "archive", "verification_only"):
        with pytest.raises(ValueError, match="protocol"):
            ex.check_snapshot(tmp_path, cfg, dict(snap, **{key: "changed"}))
    init = dict(frozen_sha256="f", res_sha256="r", trainable_sha256="t", buffers_sha256="b")
    monkeypatch.setattr(ex, "identity", lambda m: m)
    for f in ("parameters_start_0.json", "parameters_end.json"):
        (tmp_path / f).write_text(json.dumps(init))
    ex.check_frozen(tmp_path, init, dict(init, trainable_sha256="changed"))
    for key in ("frozen_sha256", "res_sha256", "buffers_sha256"):
        with pytest.raises(ValueError):
            ex.check_frozen(tmp_path, init, dict(init, **{key: "changed"}))


def test_resumption_and_formal_test_split_are_isolated(tmp_path, monkeypatch):
    from ipt_experiments import exp15_evaluation as ev

    monkeypatch.setattr(ev, "split_rows", lambda *args: [{"image": "001/3.png"}])

    def forbidden(*args, **kwargs):
        pytest.fail("Touched formal test assets")

    monkeypatch.setattr(manifest, "build", forbidden)
    groups, refs = ev.targets(tmp_path, {}, "local")
    assert set(groups) == {"val", "Q06", "Q12", "Q18", "Q30"} and not refs
    (tmp_path / "config_snapshot.json").write_text(
        json.dumps(dict(archive={}, smoke="local", verification_only=True))
    )
    with pytest.raises(ValueError, match="source"):
        ev.evaluate(tmp_path, tmp_path / "reports", tmp_path, {}, None, None, smoke=None)
    assert not (tmp_path / "reports").exists()
