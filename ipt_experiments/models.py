from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from . import upstream
from .settings import WORKSPACE_ROOT

THIRD_PARTY = WORKSPACE_ROOT / "third_party"


def _require_repo(name: str, *files: str) -> Path:
    root = THIRD_PARTY / name
    missing = [str(root / file) for file in files if not (root / file).is_file()]
    if missing:
        raise FileNotFoundError(f"Third-party source is missing: {', '.join(missing)}")
    return root


class VideoModelAdapter(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        input_channels: int = 1,
        output_channels: int = 1,
        spatial_multiple: int = 1,
        minimum_size: int = 1,
        required_input_size: int = 1,
    ):
        super().__init__()
        self.model = model
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.spatial_multiple = spatial_multiple
        self.minimum_size = minimum_size
        self.required_input_size = required_input_size

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 5 or sequence.size(1) != 5:
            raise ValueError(f"Expected [N,T,C,H,W] input, got shape {tuple(sequence.shape)}")
        if sequence.size(2) == 1 and self.input_channels == 3:
            sequence = sequence.repeat(1, 1, 3, 1, 1)
        height, width = sequence.shape[-2:]
        if min(height, width) < self.required_input_size:
            raise ValueError(
                f"Input height and width must both be at least {self.required_input_size}, "
                f"got {height}x{width}"
            )
        padded_height = max(
            self.minimum_size,
            ((height + self.spatial_multiple - 1) // self.spatial_multiple) * self.spatial_multiple,
        )
        padded_width = max(
            self.minimum_size,
            ((width + self.spatial_multiple - 1) // self.spatial_multiple) * self.spatial_multiple,
        )
        if padded_height != height or padded_width != width:
            batch, frames, channels, _, _ = sequence.shape
            sequence = torch.nn.functional.pad(
                sequence.reshape(batch * frames, channels, height, width),
                (0, padded_width - width, 0, padded_height - height),
                mode="replicate",
            ).reshape(batch, frames, channels, padded_height, padded_width)
        output = self.model(sequence)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim == 5:
            output = output[:, output.size(1) // 2]
        if output.size(1) == 3 and self.output_channels == 1:
            output = output.mean(dim=1, keepdim=True)
        if output.ndim != 4 or output.size(1) != self.output_channels:
            raise ValueError(
                f"Expected [N,{self.output_channels},H,W] output, got shape {tuple(output.shape)}"
            )
        if output.shape[-2:] != (padded_height, padded_width):
            raise ValueError(
                f"Model output size mismatch: output={tuple(output.shape[-2:])}, input={(height, width)}"
            )
        return output[..., :height, :width]


def build_bpcnet() -> nn.Module:
    root = _require_repo("bpcnet", "unet.py", "models/FCSTN.py")
    module = upstream.source(root / "unet.py", {"models.FCSTN": upstream.source(root / "models/FCSTN.py")})
    return module.UNet(in_channels=1, n_classes=1, padding=True)


def build_wbtsn_stage1() -> nn.Module:
    module = upstream.wbtsn()
    return module.UNetWavelet(n_classes=1, padding=True, batch_norm=True, wf=6)


def build_wbtsn_stage2(config: dict | None = None):
    module = upstream.wbtsn_stage2()
    config = config or {}
    return (
        module.CorrectionNet(
            in_channels=2,
            base_ch=int(config.get("generator_base_channels", 48)),
            num_rb=int(config.get("generator_residual_blocks", 2)),
        ),
        module.PatchDiscriminatorSN(1),
    )


def build_edvr(
    frame_count: int,
    num_features: int,
    extract_blocks: int,
    reconstruct_blocks: int,
    deformable_groups: int,
) -> nn.Module:
    EDVR = upstream.edvr_class()
    model = EDVR(
        num_in_ch=1,
        num_out_ch=1,
        num_feat=num_features,
        num_frame=frame_count,
        deformable_groups=deformable_groups,
        num_extract_block=extract_blocks,
        num_reconstruct_block=reconstruct_blocks,
        hr_in=True,
        with_predeblur=True,
        with_tsa=True,
    )
    adapt_edvr_grayscale(model, num_features)
    return VideoModelAdapter(model, spatial_multiple=16, minimum_size=64)


def adapt_edvr_grayscale(model: nn.Module, num_features: int) -> nn.Module:
    if not getattr(model, "with_predeblur", False) or not getattr(model, "hr_in", False):
        raise ValueError("Same-resolution EDVR infrared adaptation requires hr_in and predeblur")
    if not hasattr(model, "predeblur") or not hasattr(model.predeblur, "conv_first"):
        raise ValueError("EDVR predeblur.conv_first is required for grayscale input adaptation")
    model.predeblur.conv_first = nn.Conv2d(1, num_features, 3, 1, 1)
    model.conv_last = nn.Conv2d(64, 1, 3, 1, 1)
    return model


def build_basicvsrpp(
    frame_count: int, num_features: int, num_blocks: int, spynet=None, backend="torchvision"
) -> nn.Module:
    if frame_count != 5:
        raise ValueError(f"BasicVSR++ experiment requires five input frames, got {frame_count}")
    BasicVSRPlusPlus = upstream.basicvsr_class(backend)
    from .spynet import official_state, verify_loaded

    state = official_state(spynet) if spynet else None
    model = BasicVSRPlusPlus(
        mid_channels=num_features,
        num_blocks=num_blocks,
        is_low_res_input=False,
        spynet_pretrained=spynet or None,
        cpu_cache_length=frame_count + 1,
    )
    if state is not None:
        model.spynet_audit = verify_loaded(model.spynet, state)
        print("SPyNet", model.spynet_audit, flush=True)
    else:
        model.spynet_audit = {"initialization": "random"}
    return VideoModelAdapter(
        model,
        input_channels=3,
        output_channels=1,
        spatial_multiple=4,
        required_input_size=256,
    )


def build_model(name: str, config: dict, frame_count: int) -> nn.Module:
    if name == "bpcnet":
        return build_bpcnet()
    if name == "wbtsn":
        return build_wbtsn_stage1()
    if name == "edvr":
        return build_edvr(
            frame_count,
            int(config["num_features"]),
            int(config["num_extract_blocks"]),
            int(config["num_reconstruct_blocks"]),
            int(config["deformable_groups"]),
        )
    if name == "basicvsrpp":
        return build_basicvsrpp(
            frame_count,
            int(config["num_features"]),
            int(config["num_blocks"]),
            config.get("spynet_pretrained"),
            config.get("dcn_backend", "torchvision"),
        )
    raise ValueError(f"Unsupported baseline model: {name}")


def image_output(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output
