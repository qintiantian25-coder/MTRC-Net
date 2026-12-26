"""Opt-in Exp15 candidate weights. No trainable modules or GT inputs."""

import torch

from .stage3_trcm import unfold_taps

NEIGHBORS = (0, 1, 3, 4)


@torch.no_grad()
def frame_probability(rn, frame):
    """Use precisely the single-frame part of stage2_spatial.forward."""
    initial = feat = rn.feature_extractor(frame)
    fw = None
    for block in rn.SRB_blocks:
        feat, fw = block(feat, fw, initial)
    return rn.detect_net(rn.relu(rn.blind_res_conv1(fw)), frame[:, :, 0])


@torch.no_grad()
def neighbor_probabilities(rn, x):
    for module in (rn.feature_extractor, rn.SRB_blocks, rn.blind_res_conv1, rn.detect_net):
        module.eval()
        if any(p.requires_grad for p in module.parameters()):
            raise RuntimeError("Exp15 requires the frozen spatial branch and IBPD")
    if x.shape[1:3] != (1, 5):
        raise ValueError("Expected five grayscale frames")
    # Empty centre slot is discarded by the same index_select as for C and V.
    source = x.new_zeros(x.shape)
    for t in NEIGHBORS:
        source[:, :, t] = frame_probability(rn, x[:, :, t : t + 1])
    return source


@torch.no_grad()
def weights(warp, source, fx, geometry, indices, tap_sampler=None):
    # Keep the flow dtype, autocast context and backwarp grid of the image path.
    # Interpolating the complement too preserves exactly saturated all-blind
    # windows even if the four floating-point interpolation weights sum to < 1.
    bad, good = warp.flow_only(torch.cat((source, 1 - source), dim=1), fx.detach()).chunk(2, dim=1)
    aligned = torch.where((good == 0) & (bad > 1 - 1e-6), 1.0, bad.clamp(0, 1))
    sampler = unfold_taps if tap_sampler is None else tap_sampler
    p = sampler(aligned, 3).index_select(-1, indices)[:, 0].permute(0, 3, 1, 2)
    return p, (geometry * (1 - p)).detach()


def native_trcm_state(fresh):
    """Reserve a matched seed draw from a newly built model before H0 loading."""
    return {n: p.detach().cpu().clone() for n, p in fresh.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore_native_trcm(model, initial):
    """Future paired control only. Neither official CLI path invokes this."""
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != initial.keys() or any(
        p.shape != initial[n].shape or p.dtype != initial[n].dtype for n, p in trainable.items()
    ):
        raise ValueError("Native TRCM parameter mismatch")
    for n, p in trainable.items():
        p.copy_(initial[n])
