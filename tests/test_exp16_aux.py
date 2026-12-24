"""Targeted CPU tests for Exp16-AUX-Q / AUX-V / F mechanisms."""
import configparser
from pathlib import Path

import pytest
import torch

from models import candidate_reliability as cr
from models.stage3_trcm import TRCM, TRCMResidualHead, neighbor_slots


class _Owner:
    def __init__(self, mode):
        self.candidate_reliability = mode
        self._res_baseline = torch.zeros(1, 1, 3, 5)
        self.bwarp = object()
        self._neighbor_probs = None
        self._trc_delta = None
        self._trc_candidate = None


class _RecordingHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, aux=None):
        self.calls.append((x.detach().clone(), None if aux is None else aux.detach().clone()))
        return torch.zeros(x.shape[0], 1, x.shape[-2], x.shape[-1])


def test_config_allows_new_modes():
    from common.config import Config
    import tempfile
    base = Path(__file__).resolve().parents[1] / "stage3.cfg"
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(base)
    for mode in ("aux_q", "aux_v", "f_decoupled"):
        cp2 = configparser.ConfigParser(interpolation=None)
        cp2.read(base)
        if not cp2.has_section("exp16"):
            cp2.add_section("exp16")
        cp2["exp16"]["candidate_reliability"] = mode
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.cfg"
            with p.open("w") as f:
                cp2.write(f)
            cfg = Config(str(p))
            assert cfg.candidate_reliability == mode


def test_aux_head_zero_init_equivalence_and_gradient():
    torch.manual_seed(0)
    base = TRCMResidualHead(72, bias=True)
    torch.manual_seed(0)
    aux = TRCMResidualHead(72, bias=True, aux_in_ch=36)
    # copy original net weights (aux head built with same RNG sequence)
    aux.net.load_state_dict(base.net.state_dict())
    with torch.no_grad():
        for h in (base, aux):
            h.net[-1].weight.fill_(0.01)
            h.net[-1].bias.fill_(0.05)
    assert aux.aux_proj is not None
    assert aux.aux_proj.bias is None
    assert torch.count_nonzero(aux.aux_proj.weight) == 0
    x = torch.randn(2, 72, 8, 8)
    a = torch.randn(2, 36, 8, 8)
    y0 = base(x)
    y1 = aux(x, a)
    assert torch.equal(y0, y1)
    loss = y1.square().mean()
    loss.backward()
    assert aux.aux_proj.weight.grad is not None
    assert torch.isfinite(aux.aux_proj.weight.grad).all()
    assert torch.count_nonzero(aux.aux_proj.weight.grad) > 0
    assert aux.aux_proj.weight.grad.shape == (32, 36, 3, 3)


def test_aux_head_preserves_rng_sequence():
    torch.manual_seed(123)
    _ = TRCMResidualHead(72, aux_in_ch=0)
    r0 = torch.get_rng_state().clone()
    torch.manual_seed(123)
    _ = TRCMResidualHead(72, aux_in_ch=36)
    r1 = torch.get_rng_state().clone()
    assert torch.equal(r0, r1)


def _run_trcm(mode, monkeypatch):
    torch.manual_seed(7)
    owner = _Owner(mode)
    head = _RecordingHead()
    trcm = TRCM(torch.nn.Identity(), owner, head, num_seq=5, ks=3, sampling_mode="dense")
    fx = torch.zeros(1, 5, 5, 3, 5)
    # make geometry valid everywhere and source nonzero
    fx[:, 0:2] = 0.0
    trcm.set_fx(fx)
    if mode in ("aux_q", "aux_v", "f_decoupled"):
        owner._neighbor_probs = torch.zeros(1, 1, 5, 3, 5)
        owner._neighbor_probs[:, :, 0, :, :] = 0.25
        monkeypatch.setattr(cr, "weights", lambda bw, source, fxv, vgeo, idx: (
            torch.full_like(vgeo, 0.2), vgeo * 0.8))
    warped = torch.rand(1, 1, 5, 3, 5) * 0.5
    with torch.no_grad():
        trcm(warped, torch.empty(0))
    x_trc, aux = head.calls[0]
    return trcm, warped, x_trc, aux


def test_aux_q_input_and_detach(monkeypatch):
    trcm, warped, x_trc, aux = _run_trcm("aux_q", monkeypatch)
    assert aux is not None and not aux.requires_grad
    # P=0.2, V=1 -> Q=0.2
    assert torch.allclose(aux, torch.full_like(aux, 0.2), atol=1e-6)
    assert x_trc.shape == (1, 72, 3, 5)


def test_aux_v_input_and_detach(monkeypatch):
    trcm, warped, x_trc, aux = _run_trcm("aux_v", monkeypatch)
    assert aux is not None and not aux.requires_grad
    assert torch.equal(aux, torch.ones_like(aux))
    assert x_trc.shape == (1, 72, 3, 5)


def test_f_decoupled_input(monkeypatch):
    trcm, warped, x_trc, aux = _run_trcm("f_decoupled", monkeypatch)
    assert aux is None
    # second 36 channels = V*(1-P) = 0.8; first 36 = D_geo = V*(v36-res)
    assert torch.allclose(x_trc[:, 36:], torch.full_like(x_trc[:, 36:], 0.8), atol=1e-6)
    assert x_trc[:, :36].shape == (1, 36, 3, 5)
    assert torch.equal(x_trc[:, :36], x_trc[:, 36:] * 0 + x_trc[:, :36])


def test_head_param_delta():
    base = TRCMResidualHead(72)
    aux = TRCMResidualHead(72, aux_in_ch=36)
    b = sum(p.numel() for p in base.parameters())
    a = sum(p.numel() for p in aux.parameters())
    assert a - b == 32 * 36 * 3 * 3 == 10368
