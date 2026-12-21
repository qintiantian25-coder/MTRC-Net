import torch
from torch import nn

from models.stage3_trcm import (
    TRCM,
    compose_trcm_features,
    neighbor_slots,
    point_sample_taps,
    unfold_taps,
)


def _noncenter_taps(sampled, frames=5, kernel_size=3):
    indices, _, _ = neighbor_slots(frames, kernel_size)
    selected = sampled.index_select(-1, torch.tensor(indices, device=sampled.device))
    return selected.permute(0, 4, 1, 2, 3).reshape(
        selected.shape[0], -1, selected.shape[2], selected.shape[3]
    )


def test_full_model_dense_sampling_preserves_all_replicated_taps_and_gradients():
    for shape in ((1, 1, 5, 9, 11), (2, 1, 3, 8, 8)):
        tensor = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        sampled = unfold_taps(tensor, 3)
        assert sampled.shape == (shape[0], shape[1], shape[3], shape[4], shape[2] * 9)

        sampled.sum().backward()
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_exp05_has_only_four_center_candidates_at_expected_slots():
    tensor = torch.arange(5 * 4 * 6, dtype=torch.float32).reshape(1, 1, 5, 4, 6)
    dense = unfold_taps(tensor, 3)
    sparse = point_sample_taps(tensor, 3)
    slots, _, _ = neighbor_slots(5, 3)
    center_slots = [index for index, original in enumerate(slots) if original % 9 == 4]

    assert center_slots == [4, 13, 22, 31]
    sparse_neighbors = _noncenter_taps(sparse)
    dense_neighbors = _noncenter_taps(dense)
    assert torch.count_nonzero(sparse_neighbors, dim=1).max().item() <= 4
    torch.testing.assert_close(
        sparse_neighbors[:, center_slots],
        dense_neighbors[:, center_slots],
    )


def test_exp05_noncenter_geometry_and_feature_slots_are_zero():
    tensor = torch.ones(1, 1, 5, 7, 9)
    sparse = point_sample_taps(tensor, 3)
    neighbors = _noncenter_taps(sparse)
    geometry = _noncenter_taps(point_sample_taps(torch.ones_like(tensor), 3))
    center_slots = torch.tensor([4, 13, 22, 31])
    noncenter_slots = torch.tensor([index for index in range(36) if index not in center_slots])

    assert torch.all(neighbors[:, noncenter_slots] == 0)
    assert torch.all(geometry[:, noncenter_slots] == 0)
    residual = torch.full((1, 1, 7, 9), 3.0)
    composed = compose_trcm_features(neighbors, residual, geometry)
    assert torch.all(composed[:, noncenter_slots] == 0)
    assert torch.all(composed[:, 36 + noncenter_slots] == 0)


def test_exp05_noncenter_spatial_perturbation_does_not_change_center_sample():
    source = torch.randn(1, 1, 5, 7, 9)
    perturbed = source.clone()
    perturbed[:, :, :, 3, 5] += 1000

    original_samples = point_sample_taps(source, 3)
    perturbed_samples = point_sample_taps(perturbed, 3)

    torch.testing.assert_close(original_samples[:, :, 3, 4], perturbed_samples[:, :, 3, 4])


def test_exp05_forward_backward_is_active_with_nonzero_head_weights():
    class Owner:
        bwarp = object()

        def __init__(self, height, width):
            self._res_baseline = torch.zeros(1, 1, height, width)

    torch.manual_seed(7)
    source = torch.rand(1, 1, 5, 6, 8, requires_grad=True)
    height, width = source.shape[-2:]
    head = nn.Conv2d(72, 1, kernel_size=1, bias=False)
    nn.init.constant_(head.weight, 1.0 / 72.0)
    owner = Owner(height, width)
    trcm = TRCM(nn.Identity(), owner, head, num_seq=5, ks=3, sampling_mode="point_sampling")
    trcm.set_fx(torch.zeros(1, 5, 5, height, width))

    output = trcm(source, torch.empty(0))
    output.sum().backward()

    assert output.shape == (1, 1, height, width)
    assert torch.isfinite(output).all()
    assert source.grad is not None and torch.isfinite(source.grad).all()
    assert head.weight.grad is not None and torch.count_nonzero(head.weight.grad) > 0


def test_exp05_sampling_ablation_changes_output_from_dense_with_nonzero_weights():
    source = torch.rand(1, 1, 5, 6, 8)
    height, width = source.shape[-2:]
    head = nn.Conv2d(72, 1, kernel_size=1, bias=False)
    nn.init.constant_(head.weight, 1.0 / 72.0)

    outputs = []
    for sampling_mode in ("dense", "point_sampling"):
        owner = type("Owner", (), {"bwarp": object(), "_res_baseline": torch.zeros(1, 1, height, width)})()
        trcm = TRCM(nn.Identity(), owner, head, num_seq=5, ks=3, sampling_mode=sampling_mode)
        trcm.set_fx(torch.zeros(1, 5, 5, height, width))
        outputs.append(trcm(source, torch.empty(0)))

    assert not torch.allclose(outputs[0], outputs[1])


def test_explicit_difference_ablation_changes_only_neighbor_feature_construction():
    neighbors = torch.tensor([[[[2.0]], [[5.0]]]])
    residual = torch.tensor([[[[1.0]]]])
    geometry = torch.tensor([[[[1.0]], [[0.0]]]])

    full = compose_trcm_features(neighbors, residual, geometry, explicit_differences=True)
    ablated = compose_trcm_features(neighbors, residual, geometry, explicit_differences=False)

    assert full.shape == ablated.shape == (1, 4, 1, 1)
    torch.testing.assert_close(full[:, :2], torch.tensor([[[[1.0]], [[0.0]]]]))
    torch.testing.assert_close(ablated[:, :2], torch.tensor([[[[2.0]], [[0.0]]]]))
    torch.testing.assert_close(full[:, 2:], geometry)
    torch.testing.assert_close(ablated[:, 2:], geometry)


def test_full_mtrc_feature_inputs_and_masked_signed_fusion():
    from inference.mtrc_inference import infer_window
    from ipt_experiments.settings import WORKSPACE_ROOT
    from ipt_experiments.stage3 import MODES
    from models.mtrc_net import build_mtrc_net
    from models.stage3_trcm import TRCM_TRAINABLE_TOP

    torch.manual_seed(3)
    cfg, model = build_mtrc_net(WORKSPACE_ROOT / "stage3.cfg", verbose=False)
    model.eval()
    rn = model.restoration_network
    module = rn.trcm_module
    assert (module.sampling_mode, module.explicit_differences) == ("dense", True)
    assert {name.split(".")[1] for name, p in model.named_parameters() if p.requires_grad} == set(
        TRCM_TRAINABLE_TOP
    )
    captured = []
    rn.trcm_head.register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))

    # A controlled binary detection map tests both sides of the final fusion.
    def detector(_, args, output):
        mask = torch.zeros_like(output)
        mask[..., 8:24, 8:24] = 1
        return mask

    rn.detect_net.register_forward_hook(detector)
    x = torch.rand(1, 1, 5, 32, 32)
    with torch.no_grad():
        rn.res_conv2.bias.fill_(0.5)
        rn.trcm_head.net[-1].bias.fill_(-0.1)
        for mode, differences in [("dense", True), *MODES.values()]:
            module.sampling_mode, module.explicit_differences = mode, differences
            out = infer_window(model, x, cfg=cfg)
            assert (out["delta_T"] < 0).all()
            assert out["M_b"].sum() == 16**2
            torch.testing.assert_close(
                out["Y_final"], (out["Y_Res"] + out["delta_T"] * out["M_b"]).clamp(0, 1)
            )
            features, geometry = captured[-1].chunk(2, dim=1)
            candidates = _noncenter_taps(unfold_taps(module.last["warped_corr"], 3))
            expected = candidates - rn._res_baseline if differences else candidates
            torch.testing.assert_close(features, expected * geometry)
            active = torch.where(geometry.any(dim=(0, 2, 3)))[0].tolist()
            assert active == ([4, 13, 22, 31] if mode == "point_sampling" else list(range(36)))
    torch.testing.assert_close(captured[0][:, 36:], captured[-1][:, 36:])
    assert not torch.equal(captured[0][:, :36], captured[-1][:, :36])
