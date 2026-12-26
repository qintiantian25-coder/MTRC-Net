"""Targeted CPU regression tests for the paper-finalization controls and metrics."""
import configparser
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ipt_experiments import exp16_matched as exm
from ipt_experiments.general_aux_metrics import (
    activation_summary, last_conv_summary, tensor_stats,
)
from models.candidate_reliability import weights as reliability_weights
from models.stage3_trcm import (
    TRCM, TRCMResidualHead, compose_trcm_features, point_sample_taps, neighbor_slots, unfold_taps,
)
from training.train_blockv1 import Trainer_BlockV1

ROOT = Path(__file__).resolve().parents[1]


def test_direct_head_bias_and_rng_and_loss():
    torch.manual_seed(0)
    base = TRCMResidualHead(72, aux_in_ch=0)
    torch.manual_seed(0)
    direct = TRCMResidualHead(72, aux_in_ch=36, reconstruction_mode="direct")
    # RNG preservation for aux_proj must remain exact.
    assert direct.aux_proj.bias is None
    assert direct.net[0].bias is not None
    torch.manual_seed(123)
    _ = TRCMResidualHead(72, aux_in_ch=0)
    r0 = torch.get_rng_state().clone()
    torch.manual_seed(123)
    _ = TRCMResidualHead(72, aux_in_ch=36, reconstruction_mode="direct")
    assert torch.equal(r0, torch.get_rng_state())
    x = torch.randn(1, 72, 8, 8)
    a = torch.randn(1, 36, 8, 8)
    y = direct(x, aux=a)
    assert y.shape == (1, 1, 8, 8) and torch.isfinite(y).all()
    assert float(y.min()) >= 0 and float(y.max()) <= 1

    # Analytic loss equivalence on CPU.
    shape = (1, 1, 128, 128)
    res = (torch.rand(*shape) - 0.5) * 1.5
    y_res = res.clamp(0, 1)
    y_d = torch.rand(*shape)
    gt = torch.rand(*shape)
    mask = (torch.rand(*shape) > 0.7).float()
    cfg = SimpleNamespace(
        s2_trc_region_mode="blind", s2_blockv1_central_size=128, s2_trc_lambda0=0.2)
    dummy = SimpleNamespace(config=cfg)
    l_direct = Trainer_BlockV1._paper_direct_loss(dummy, y_d, res, gt, mask)
    l_res = Trainer_BlockV1._paper_trc_loss(dummy, y_d - y_res, res, gt, mask)
    assert torch.allclose(l_direct, l_res, atol=1e-6, rtol=1e-5)


def test_point_sampling_zero_slots_and_q_weights(monkeypatch):
    tensor = torch.randn(1, 1, 5, 4, 6)
    dense = unfold_taps(tensor, 3)
    sparse = point_sample_taps(tensor, 3)
    slots, _, _ = neighbor_slots(5, 3)
    centers = [i for i, original in enumerate(slots) if original % 9 == 4]
    assert centers == [4, 13, 22, 31]
    d36 = dense.index_select(-1, torch.tensor(slots)).permute(0, 4, 1, 2, 3).reshape(1, 36, 4, 6)
    s36 = sparse.index_select(-1, torch.tensor(slots)).permute(0, 4, 1, 2, 3).reshape(1, 36, 4, 6)
    inactive = [i for i in range(36) if i not in centers]
    assert torch.count_nonzero(s36[:, inactive]) == 0
    assert torch.equal(s36[:, centers], d36[:, centers])

    class FakeWarp:
        def flow_only(self, source, fx):
            return source
    source = torch.zeros(1, 1, 5, 4, 6)
    for t in (0, 1, 3, 4):
        source[:, :, t] = 0.4
    fx = torch.zeros(1, 5, 5, 4, 6)
    geometry = torch.ones(1, 36, 4, 6)
    p, rel = reliability_weights(FakeWarp(), source, fx, geometry, torch.tensor(slots),
                                 tap_sampler=point_sample_taps)
    assert p.shape == (1, 36, 4, 6)
    assert torch.count_nonzero(p[:, inactive]) == 0
    assert torch.allclose(p[:, centers], torch.full_like(p[:, centers], 0.4))


def test_nodiff_composition_formula():
    neighbors = torch.ones(1, 36, 3, 3)
    residual = torch.full((1, 1, 3, 3), 2.0)
    geometry = torch.ones(1, 36, 3, 3)
    full = compose_trcm_features(neighbors, residual, geometry, True)
    nodiff = compose_trcm_features(neighbors, residual, geometry, False)
    assert torch.equal(full[:, :36], (neighbors - residual) * geometry)
    assert torch.equal(nodiff[:, :36], neighbors * geometry)
    assert torch.equal(full[:, 36:], geometry) and torch.equal(nodiff[:, 36:], geometry)


def test_activation_and_quantile_helpers():
    t = torch.tensor([[0.0, 1.0, 0.0, 2.0]])
    s = activation_summary(t)
    assert s["zero_frac"] == pytest.approx(0.5)
    assert s["active_channels"] == 2
    z = torch.zeros(1, 1, 2, 2)
    lc = last_conv_summary(z, torch.tensor([2.0]))
    assert lc["bias_share"] == pytest.approx(0.5)
    st = tensor_stats(torch.tensor([[1.0, 2.0, 3.0]]))
    assert st["mean"] == pytest.approx(2.0)
    assert len(st["quantiles_01_50_99"]) == 3


def test_matched_control_specs_single_flag():
    assert len(exm.ARMS) == 4 and set(exm.ARMS) == set(exm.SPECS)
    for arm, spec in exm.SPECS.items():
        assert (ROOT / "ipt_experiments/config" / spec["overlay"]).is_file()
        flags = [spec["sampling_mode"] != "dense", not spec["explicit_differences"],
                 spec["zero_motion_flow"], spec["reconstruction_mode"] == "direct"]
        assert sum(flags) == 1, arm
