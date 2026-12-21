"""Load pinned network files with private import bindings (no global aliases)."""

import builtins
import logging
from types import ModuleType, SimpleNamespace

from .settings import WORKSPACE_ROOT

ROOT = WORKSPACE_ROOT / "third_party"


def source(path, bindings=None):
    """Only the upstream module sees its original absolute or relative imports."""

    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        key = "." * level + name
        if bindings and key in bindings:
            return bindings[key]
        return builtins.__import__(name, globals, locals, fromlist, level)

    module = ModuleType("_ipt_" + path.stem)
    module.__file__ = str(path)
    module.__builtins__ = dict(vars(builtins), __import__=local_import)
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    return module


def wbtsn():
    return source(ROOT / "wbtsn/model.py")


def wbtsn_stage2():
    root = ROOT / "wbtsn"
    return source(
        root / "train_stage2.py",
        {
            "model": wbtsn(),
            "config_stage2": source(root / "config_stage2.py"),
            "datasets_stage2": source(root / "datasets_stage2.py"),
        },
    )


def edvr_class():
    root = ROOT / "basicsr/basicsr"
    registry = source(root / "utils/registry.py")
    utils = SimpleNamespace(get_root_logger=logging.getLogger)
    dcn = source(root / "ops/dcn/deform_conv.py")
    arch = source(root / "archs/arch_util.py", {"basicsr.ops.dcn": dcn, "basicsr.utils": utils})
    return source(root / "archs/edvr_arch.py", {"basicsr.utils.registry": registry, ".arch_util": arch}).EDVR


def torchvision_dcn():
    """Translate MMCV's modulated DCNv2 signature to torchvision's masked DCN."""
    from torch import nn
    from torchvision.ops import DeformConv2d, deform_conv2d

    class ModulatedDeformConv2d(DeformConv2d):
        def __init__(self, *args, deform_groups=1, **kwargs):
            super().__init__(*args, **kwargs)
            self.deform_groups = deform_groups
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def modulated(x, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups):
        if x.size(1) != groups * weight.size(1) or mask.size(1) != deform_groups * weight.size(
            2
        ) * weight.size(3):
            raise ValueError("DCNv2 group mismatch")
        return deform_conv2d(x, offset, weight, bias, stride, padding, dilation, mask)

    return SimpleNamespace(ModulatedDeformConv2d=ModulatedDeformConv2d, modulated_deform_conv2d=modulated)


def basicvsr_class(backend):
    import mmcv
    from mmcv.utils import Registry, digit_version

    if not digit_version("1.3.13") <= digit_version(mmcv.__version__) <= digit_version("1.6"):
        raise RuntimeError(f"Pinned MMEditing incompatible with mmcv {mmcv.__version__}")
    if backend == "torchvision":
        ops = torchvision_dcn()
    elif backend == "mmcv":
        from mmcv import ops
    else:
        raise ValueError(f"Unknown DCN backend: {backend}")
    root = ROOT / "basicvsrpp/mmedit/models"
    utils = source(root / "common/sr_backbone_utils.py")
    up = source(root / "common/upsample.py", {".sr_backbone_utils": utils})
    utils.PixelShufflePack = up.PixelShufflePack
    utils.flow_warp = source(root / "common/flow_warp.py").flow_warp
    bindings = {
        "mmedit.models.common": utils,
        "mmcv.ops": ops,
        "mmedit.utils": SimpleNamespace(get_root_logger=logging.getLogger),
        "mmedit.models.registry": SimpleNamespace(BACKBONES=Registry("ipt_backbones")),
    }
    sr = root / "backbones/sr_backbones"
    bindings["mmedit.models.backbones.sr_backbones.basicvsr_net"] = source(sr / "basicvsr_net.py", bindings)
    return source(sr / "basicvsr_pp.py", bindings).BasicVSRPlusPlus
