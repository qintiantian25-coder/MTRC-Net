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
        trcm = TRCM(
            nn.Identity(), owner, head, num_seq=5, ks=3, sampling_mode=sampling_mode
        )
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
