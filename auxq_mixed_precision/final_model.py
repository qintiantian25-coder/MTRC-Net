"""Self-contained loader, verification and identity helpers for the final Block AUX-Q E10 model.

This module contains the final-model loading and identity logic extracted from the
sealed training/evaluation utilities.  It does not change model weights, model
computation, or the ``C1_FP16_TRUNK`` inference policy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from models.mtrc_net import build_mtrc_net

FULL = "exp07_trcm_full"
STAGE3_SHA256 = "1aa7bae23c7577ee7699dad84f4b7b1f7b1054145b317781fdf7354fff870b28"
BASE = "geometry_only"
AUX_MODES = ("aux_q",)

# Final Block AUX-Q E10 identities and parameter budgets.
BLOCK_FROZEN_SHA256 = "17d062d2327ad65b9967d1587fbab7a387276a9c5d0d48f9dbd3284244e3f977"
BLOCK_RES_SHA256 = "d2cd64845f24687196cefed7debd5db7510123aeb388e88d5dd133c492f19dd8"
BLOCK_BUFFERS_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HEAD_PARAMS = 35905
AUX_PROJ_PARAMS = 10368
TOTAL_PARAMS = 9958678
TRAINABLE_PARAMS = 3546187


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def buffers_sha(model) -> str:
    digest = hashlib.sha256()
    for name, buffer in model.named_buffers():
        digest.update(name.encode())
        digest.update(buffer.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def res_hash(model) -> str:
    digest = hashlib.sha256()
    keys = {"feature_extractor", "SRB_blocks", "res_conv1", "res_conv2", "upsample"}
    seen = set()
    for name, param in model.restoration_network.named_parameters():
        group = name.split(".")[0]
        if group in keys:
            seen.add(group)
            digest.update(name.encode())
            digest.update(param.detach().cpu().numpy().tobytes())
    if not (keys - {"upsample"}) <= seen:
        raise ValueError(f"Incomplete Spatial Res: {seen}")
    return digest.hexdigest()


def identity(model) -> dict:
    digests = {True: hashlib.sha256(), False: hashlib.sha256()}
    for name, param in model.named_parameters():
        digest = digests[param.requires_grad]
        digest.update(name.encode())
        digest.update(param.detach().cpu().numpy().tobytes())
    return dict(
        frozen_sha256=digests[False].hexdigest(),
        trainable_sha256=digests[True].hexdigest(),
        res_sha256=res_hash(model),
        buffers_sha256=buffers_sha(model),
    )


def verify_model(model, config, variant: str = "full") -> None:
    """Verify the exact final Block AUX-Q training/inference protocol."""
    if variant != "full" or getattr(config, "matched_control", ""):
        raise RuntimeError(f"Unsupported variant for the final AUX-Q release: {variant!r}")
    if (
        getattr(config, "ipt_experiment_id", "") != FULL
        or (config.seed, config.s2_blockv1_central_size, config.val_period) != (1234, 128, 5)
        or not config.use_amp
        or config.amp_dtype != "bf16"
        or config.grad_clip_norm != 0.5
        or config.lr != 5e-5
        or (
            config.trcm_sampling_mode,
            config.trcm_explicit_differences,
            getattr(config, "reconstruction_mode", "residual"),
            getattr(config, "trcm_zero_motion_flow", False),
        )
        != ("dense", True, "residual", False)
    ):
        raise RuntimeError("Invalid final AUX-Q configuration")
    trcm = model.restoration_network.trcm_module
    rn = model.restoration_network
    if (
        type(model).__name__ != "MTRCNet"
        or config.ablation_mode != "full"
        or (
            trcm.sampling_mode,
            trcm.explicit_differences,
            getattr(trcm, "reconstruction_mode", "residual"),
            getattr(rn, "trcm_zero_motion_flow", False),
        )
        != ("dense", True, "residual", False)
        or (trcm.num_seq, trcm.ks, trcm.head.net[0].in_channels) != (5, 3, 72)
        or getattr(trcm.head, "reconstruction_mode", "residual") != "residual"
        or model.mtrc_fusion_mode != "paper_fill"
        or config.s2_trc_loss_mode != "paper_l1"
        or config.s2_trc_lambda0 != 0.2
        or config.s2_trc_loss_weight != 1
        or config.s2_trc_region_mode != "blind"
        or config.test_checkpoint_strategy != "blockv1_trc"
    ):
        raise RuntimeError("Stage-3 protocol mismatch for final AUX-Q")
    require(
        model.restoration_network.candidate_reliability == "aux_q"
        and config.detect_mode == "detect"
        and model.mtrc_detect_threshold == 0.5,
        "Wrong AUX-Q mode or fusion threshold",
    )


def load_final_checkpoint(cfg_path, weights_path, expected_sha256: str, mode: str = "aux_q"):
    """Build and load the final Block AUX-Q checkpoint with strict identity checks."""
    require(mode == "aux_q", "Only the final aux_q reliability mode is supported")
    require(sha256(weights_path) == expected_sha256, f"Changed weights {weights_path}")
    cfg, model = build_mtrc_net(str(cfg_path), verbose=False)
    verify_model(model, cfg, "full")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if expected_sha256 == STAGE3_SHA256:
        require((state.get("epoch"), state.get("global_step")) == (9, 2640), "Wrong recipe_E10")
    else:
        require(
            state.get("candidate_reliability", BASE) == mode and state.get("variant") == "full",
            "Wrong checkpoint",
        )
    allow_missing_aux = expected_sha256 == STAGE3_SHA256 and mode in AUX_MODES
    for key, part in (("D", model.degradation_learning_network), ("R", model.restoration_network)):
        source = state[f"model_{key}_state_dict"]
        for old in ("FRMA_blocks", "FMAR_blocks"):
            source = {
                key_name.replace(old, "MMAR_blocks", 1) if key_name.startswith(old) else key_name: value
                for key_name, value in source.items()
            }
        if allow_missing_aux and key == "R":
            result = part.load_state_dict(source, strict=False)
            require(
                set(result.missing_keys) == {"trc_head.aux_proj.weight"} and not result.unexpected_keys,
                f"Unexpected H0 partial load keys: missing={result.missing_keys}, unexpected={result.unexpected_keys}",
            )
        else:
            part.load_state_dict(source, strict=True)
        for key_name, value in part.state_dict().items():
            if key_name in source:
                require(
                    value.dtype == source[key_name].dtype
                    and torch.equal(value, source[key_name])
                    and torch.isfinite(value).all(),
                    f"Bad tensor {key_name}",
                )
            else:
                require(
                    key == "R"
                    and key_name == "trc_head.aux_proj.weight"
                    and torch.count_nonzero(value) == 0,
                    f"Unexpected missing source tensor {key_name}",
                )
    require(
        model.restoration_network.trc_head.aux_proj is not None
        and model.restoration_network.trc_head.aux_proj.bias is None
        and model.restoration_network.trc_head.aux_in_ch == 36,
        "Bad AUX head",
    )
    return cfg, model.eval()
