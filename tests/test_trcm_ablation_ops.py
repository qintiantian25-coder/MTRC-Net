import torch

from models.stage3_trcm import (
    compose_trcm_features,
    point_sample_taps,
    unfold_taps,
)


def test_point_sampling_matches_dense_replicated_neighborhoods():
    for shape in ((1, 1, 5, 9, 11), (2, 1, 3, 8, 8)):
        tensor = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        dense = unfold_taps(tensor, 3)
        sampled = point_sample_taps(tensor, 3)
        torch.testing.assert_close(sampled, dense, rtol=0, atol=1e-6)

        dense.sum().backward()
        dense_gradient = tensor.grad.detach().clone()
        tensor.grad = None
        sampled.sum().backward()
        torch.testing.assert_close(tensor.grad, dense_gradient, rtol=0, atol=1e-6)


def test_explicit_difference_ablation_keeps_feature_shape_and_geometry():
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
