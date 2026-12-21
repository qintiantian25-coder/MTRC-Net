from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from .settings import WORKSPACE_ROOT


THIRD_PARTY = WORKSPACE_ROOT / "third_party"


def _require_repo(name: str, *files: str) -> Path:
    root = THIRD_PARTY / name
    missing = [str(root / file) for file in files if not (root / file).is_file()]
    if missing:
        raise FileNotFoundError(f"Third-party source is missing: {', '.join(missing)}")
    return root


def _load_module(name: str, file_path: Path):
    sys.path.insert(0, str(file_path.parent))
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module {name!r} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
        if sequence.ndim != 5:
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
        if output.size(-2) < height or output.size(-1) < width:
            raise ValueError(
                f"Model output is smaller than input: output={tuple(output.shape[-2:])}, "
                f"input={(height, width)}"
            )
        return output[..., :height, :width]


def build_bpcnet() -> nn.Module:
    root = _require_repo("bpcnet", "unet.py", "models/FCSTN.py")
    sys.path.insert(0, str(root))
    module = _load_module("ipt_bpcnet_unet", root / "unet.py")
    return module.UNet(in_channels=1, n_classes=1, padding=True)


def build_wbtsn_stage1() -> nn.Module:
    root = _require_repo("wbtsn", "model.py")
    module = _load_module("ipt_wbtsn_model", root / "model.py")
    return module.UNetWavelet(n_classes=1, padding=True, batch_norm=True, wf=6)


def build_wbtsn_stage2(config: dict | None = None):
    root = _require_repo("wbtsn", "model.py", "train_stage2.py")
    sys.path.insert(0, str(root))
    module = _load_module("ipt_wbtsn_stage2", root / "train_stage2.py")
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
    root = _require_repo("basicsr", "basicsr/archs/edvr_arch.py")
    sys.path.insert(0, str(root))
    from basicsr.archs.edvr_arch import EDVR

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


def build_basicvsrpp(frame_count: int, num_features: int, num_blocks: int) -> nn.Module:
    if frame_count != 5:
        raise ValueError(f"BasicVSR++ experiment requires five input frames, got {frame_count}")
    root = _require_repo("basicvsrpp", "mmedit/models/backbones/sr_backbones/basicvsr_pp.py")
    sys.path.insert(0, str(root))
    try:
        from mmedit.models.backbones.sr_backbones.basicvsr_pp import BasicVSRPlusPlus
    except ImportError as exc:
        raise RuntimeError(
            "BasicVSR++ requires its pinned MMEditing dependencies, including a compatible MMCV build"
        ) from exc

    model = BasicVSRPlusPlus(
        mid_channels=num_features,
        num_blocks=num_blocks,
        is_low_res_input=False,
        spynet_pretrained=None,
        cpu_cache_length=frame_count + 1,
    )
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
        return build_basicvsrpp(frame_count, int(config["num_features"]), int(config["num_blocks"]))
    raise ValueError(f"Unsupported baseline model: {name}")


def image_output(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output
