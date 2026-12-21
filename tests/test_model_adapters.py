import torch
from torch import nn

from ipt_experiments.models import VideoModelAdapter, adapt_edvr_grayscale


class _SequenceEcho(nn.Module):
    def forward(self, sequence):
        return sequence


def test_basicvsr_adapter_repeats_gray_input_selects_center_and_backpropagates():
    adapter = VideoModelAdapter(
        _SequenceEcho(),
        input_channels=3,
        output_channels=1,
        spatial_multiple=4,
        required_input_size=256,
    )
    source = torch.rand(1, 5, 1, 256, 260, requires_grad=True)

    output = adapter(source)
    output.sum().backward()

    assert output.shape == (1, 1, 256, 260)
    torch.testing.assert_close(output, source[:, 2])
    assert source.grad is not None
    assert torch.all(source.grad[:, 2] == 1)
    assert torch.all(source.grad[:, :2] == 0) and torch.all(source.grad[:, 3:] == 0)


def test_basicvsr_adapter_rejects_small_inputs_instead_of_padding_to_minimum():
    adapter = VideoModelAdapter(
        _SequenceEcho(),
        input_channels=3,
        output_channels=1,
        spatial_multiple=4,
        required_input_size=256,
    )
    try:
        adapter(torch.rand(1, 5, 1, 128, 128))
    except ValueError as error:
        assert "at least 256" in str(error)
    else:
        raise AssertionError("Expected BasicVSR++ input-size validation")


def test_edvr_predeblur_and_final_head_are_adapted_to_gray_same_resolution():
    class MockEDVR(nn.Module):
        hr_in = True
        with_predeblur = True

        def __init__(self):
            super().__init__()
            self.predeblur = nn.Module()
            self.predeblur.conv_first = nn.Conv2d(3, 32, 3, 1, 1)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

        def forward(self, sequence):
            return sequence[:, sequence.size(1) // 2]

    model = adapt_edvr_grayscale(MockEDVR(), num_features=32)
    adapter = VideoModelAdapter(model, spatial_multiple=16, minimum_size=64)
    source = torch.rand(1, 5, 1, 65, 77, requires_grad=True)

    output = adapter(source)
    output.mean().backward()

    assert model.predeblur.conv_first.in_channels == 1
    assert model.conv_last.out_channels == 1
    assert output.shape == (1, 1, 65, 77)
    assert source.grad is not None and torch.isfinite(source.grad).all()


def test_private_upstream_imports_preserve_mtrc_packages():
    import sys

    # pkg_resources adds its vendor directory on first import.
    import pytorch_wavelets  # noqa: F401
    import torchvision  # noqa: F401

    import models.mtrc_net
    from ipt_experiments.models import build_bpcnet, build_wbtsn_stage2

    old_path = list(sys.path)
    aliases = ("models", "models.FCSTN", "model", "config_stage2", "datasets_stage2")
    before = [sys.modules.get(key) for key in aliases]
    assert build_bpcnet().down1[1].__class__.__name__ == "FCSTN"
    generator, discriminator = build_wbtsn_stage2()
    assert generator and discriminator
    assert old_path == sys.path and [sys.modules.get(key) for key in aliases] == before
    assert models.mtrc_net.MTRCNet
