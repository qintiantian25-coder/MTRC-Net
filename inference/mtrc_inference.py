"""Official optional inference modes for MTRC-Net.

Modes
-----
* ``original_fp32`` : unchanged original ``MTRCNet.forward`` + paper_fill output.
* ``fast_fp32``     : EXP-06B B1 fast path (same FP32 math, skips unused paths).
* ``fast_mixed``    : EXP-06C frozen C3 selective FP16 path (keep_res_fp32=True,
  keep_iman_fp32=False; TF32 off at caller).

The original forward is untouched and remains the default in the existing
inference scripts.  This module is self-contained: it has no dependency on
external repositories and resolves every project module from this repository.
"""
import contextlib
import hashlib
import os
import sys

import torch
from einops import rearrange

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.stage3_trcm import unfold_taps
from models.model import backwarp_valid_mask

EXPECTED_STAGE3_SHA = 'cddb34ebb4eb0788f18f015538fc7e5db2669b10e78ab8347be3fb3ac891b522'
MODES = ('original_fp32', 'fast_fp32', 'fast_mixed')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_from_root(path):
    if not path:
        return path
    if os.path.isabs(path):
        return path
    cand = os.path.join(ROOT, path)
    return cand if os.path.exists(cand) else os.path.abspath(path)


def load_formal_model(config_path=None, checkpoint_path=None,
                      expect_sha=EXPECTED_STAGE3_SHA, device='cuda'):
    """Build and load the formal stage3 MTRC-Net with the standard recipe."""
    from common.determinism import SEED_DEFAULT, set_global_determinism
    from models.mtrc_net import build_from_cfg_blockv1
    from training.train_blockv1 import Trainer_BlockV1

    cfg_path = os.path.abspath(config_path or os.path.join(ROOT, 'stage3.cfg'))
    ckpt_path = os.path.abspath(checkpoint_path or
                                os.path.join(ROOT, 'results', 'stage3_model.pt'))
    if expect_sha:
        got = sha256_file(ckpt_path)
        if got != expect_sha:
            raise RuntimeError(f'checkpoint SHA mismatch: expected {expect_sha}, got {got}')
    set_global_determinism(SEED_DEFAULT)
    config, model = build_from_cfg_blockv1(cfg_path, verbose=False)
    for attr in ('stage1_pretrained_checkpoint', 'stage1_pretrained_dir',
                 'resume_from'):
        val = getattr(config, attr, '')
        if val:
            setattr(config, attr, _resolve_from_root(val))
    model = model.to(device)
    tr = Trainer_BlockV1(config=config, model=model)
    tr.load_best_stage1_model()
    tr.load_checkpoint(config.resume_from, mode='finetune')
    tr.load_checkpoint(ckpt_path, mode='finetune')
    if getattr(model, 'mtrc_fusion_mode', None) not in (
            'paper', 'paper_fill', 'paper_block'):
        raise RuntimeError('not a paper fusion mode')
    model.eval()
    return config, model


def _no_amp():
    return torch.autocast('cuda', enabled=False)


def fast_forward(model, x, fuse=True):
    """EXP-06B B1 fast path (verbatim math; original forward untouched)."""
    mode = getattr(model, 'mtrc_fusion_mode', 'paper_fill')
    if mode not in ('paper', 'paper_fill', 'paper_block'):
        raise RuntimeError(f'fast_forward only supports paper fusion modes, got {mode!r}')
    iman = model.degradation_learning_network
    rn = model.restoration_network
    trcm = rn.fdf_trc
    B, C, T, H, W = x.shape
    if T != trcm.num_seq:
        raise ValueError(f'expected T={trcm.num_seq}, got {T}')
    center = x[:, :, T // 2:T // 2 + 1, :, :]
    center_frame = x[:, :, T // 2, :, :]

    F = iman.feature_extractor(x)
    F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
    Fw = None
    f = None
    for blk in iman.MMAR_blocks:
        F, Fw, f = blk(F, Fw, f, F0_c)
    Fw = rearrange(Fw, 'b (c t) h w -> b c t h w', t=T, c=iman.dim // T)
    KD = iman.d_conv(Fw)

    F_c = rn.feature_extractor(center)
    F0_c_res = F_c
    Fw_res = None
    for blk in rn.SRB_blocks:
        F_c, Fw_res = blk(F_c, Fw_res, F0_c_res)
    res_feat = rn.relu(rn.res_conv1(Fw_res))
    res = rn.res_conv2(rn.upsample(res_feat))
    rn._res_baseline = res

    F_g = rn.mgdf_feature_extractor(torch.cat([x, F], dim=1))
    F0_c_g = F_g[:, :, T // 2:T // 2 + 1, :, :]
    Fw_g = None
    f_g = rn.mgdf_f_conv1(f)
    KD_g = rn.mgdf_d_conv(KD)
    for blk in rn.mgdf_MMAR_blocks:
        F_g, Fw_g, f_g = blk(F_g, Fw_g, f_g, F0_c_g, KD_g)

    f_X_initial = rn.f_conv2(f_g)
    _, warped_X_pre = rn.bwarp(x, f_X_initial)
    feat_to_cat = torch.cat(
        [f_g, warped_X_pre, center.repeat([1, 1, T, 1, 1])], dim=1)
    f_X_final = rn.f_conv3(feat_to_cat)
    _, warped_X = rn.bwarp(x, f_X_final)

    fx = trcm._fx
    if fx is None:
        raise RuntimeError('f_conv3 hook did not set TRCM._fx')
    delta = torch.exp(fx[:, 3:4])
    warped_corr = warped_X * delta
    v45 = unfold_taps(warped_corr, trcm.ks)
    idx = trcm._nei_t.to(v45.device)
    v36 = rearrange(v45.index_select(-1, idx), 'b c h w n -> b (c n) h w')
    uv = fx[:, :2]
    inb = backwarp_valid_mask(
        rearrange(uv, 'b c t h w -> (b t) c h w'))
    inb = rearrange(inb, '(b t) c h w -> b c t h w', t=T)
    g45 = unfold_taps(inb, trcm.ks)
    vgeo = rearrange(g45.index_select(-1, idx),
                     'b c h w n -> b (c n) h w').detach()

    d = (v36 - res) * vgeo
    x_trc = torch.cat([d, vgeo], dim=1)
    delta_t = trcm.head(x_trc)
    trcm._trc_delta = delta_t
    trcm._trc_candidate = res + delta_t
    trcm.last = {'fx': fx, 'delta_scale': delta, 'warped_corr': warped_corr}

    blind_feat = rn.relu(rn.blind_res_conv1(Fw_res))
    blind_detect = rn.detect_net(blind_feat.detach(), center_frame.detach())

    y_res = res.clamp(0.0, 1.0)
    model._bv1_cache = dict(blind_detect=blind_detect, res=res,
                            delta_T=delta_t, delta_T_res=res)
    out = dict(Y_Res=y_res, delta_T=delta_t, blind_detect=blind_detect,
               res=res, lr_warp=warped_X, flow=f_X_final,
               blind_feat=blind_feat)
    if not fuse:
        return out
    b_pred = (blind_detect >= model.mtrc_detect_threshold).float()
    if mode == 'paper_fill':
        m_b = model._fill_only_mask(b_pred)
    elif mode == 'paper_block':
        _, m_b = model._blind_region_gates_impl(
            fill=True, threshold=model.mtrc_detect_threshold)
    else:
        m_b = b_pred
    y_final = (y_res + m_b * delta_t).clamp(0.0, 1.0)
    out.update(Y_final=y_final, B_pred=b_pred, M_b=m_b)
    return out


def fast_forward_c3(model, x, fuse=True, keep_res_fp32=True,
                    keep_iman_fp32=False):
    """EXP-06C frozen selective FP16 path (caller supplies FP16 autocast)."""
    mode = getattr(model, 'mtrc_fusion_mode', 'paper_fill')
    if mode not in ('paper', 'paper_fill', 'paper_block'):
        raise RuntimeError(mode)
    iman = model.degradation_learning_network
    rn = model.restoration_network
    trcm = rn.fdf_trc
    B, C, T, H, W = x.shape
    center = x[:, :, T // 2:T // 2 + 1, :, :]
    center_frame = x[:, :, T // 2, :, :]

    if keep_iman_fp32:
        with _no_amp():
            F = iman.feature_extractor(x)
            F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
            Fw = None; f = None
            for blk in iman.MMAR_blocks:
                F, Fw, f = blk(F, Fw, f, F0_c)
            Fw = rearrange(Fw, 'b (c t) h w -> b c t h w', t=T,
                           c=iman.dim // T)
            KD = iman.d_conv(Fw)
    else:
        F = iman.feature_extractor(x)
        F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
        Fw = None; f = None
        for blk in iman.MMAR_blocks:
            F, Fw, f = blk(F, Fw, f, F0_c)
        Fw = rearrange(Fw, 'b (c t) h w -> b c t h w', t=T,
                       c=iman.dim // T)
        KD = iman.d_conv(Fw)

    if keep_res_fp32:
        with _no_amp():
            F_c = rn.feature_extractor(center)
            F0_c_res = F_c
            Fw_res = None
            for blk in rn.SRB_blocks:
                F_c, Fw_res = blk(F_c, Fw_res, F0_c_res)
            res_feat = rn.relu(rn.res_conv1(Fw_res))
            res = rn.res_conv2(rn.upsample(res_feat))
    else:
        F_c = rn.feature_extractor(center)
        F0_c_res = F_c
        Fw_res = None
        for blk in rn.SRB_blocks:
            F_c, Fw_res = blk(F_c, Fw_res, F0_c_res)
        res_feat = rn.relu(rn.res_conv1(Fw_res))
        res = rn.res_conv2(rn.upsample(res_feat))
    rn._res_baseline = res

    F_in = F.float() if not keep_iman_fp32 else F
    F_g = rn.mgdf_feature_extractor(torch.cat([x, F_in], dim=1))
    F0_c_g = F_g[:, :, T // 2:T // 2 + 1, :, :]
    Fw_g = None
    f_g = rn.mgdf_f_conv1(f.float() if not keep_iman_fp32 else f)
    KD_g = rn.mgdf_d_conv(KD.float() if not keep_iman_fp32 else KD)
    for blk in rn.mgdf_MMAR_blocks:
        F_g, Fw_g, f_g = blk(F_g, Fw_g, f_g, F0_c_g, KD_g)

    with _no_amp():
        f_g32 = f_g.float()
        f_X_initial = rn.f_conv2(f_g32)
        _, warped_X_pre = rn.bwarp(x, f_X_initial)
        feat_to_cat = torch.cat(
            [f_g32, warped_X_pre, center.repeat([1, 1, T, 1, 1])], dim=1)
        f_X_final = rn.f_conv3(feat_to_cat)
        _, warped_X = rn.bwarp(x, f_X_final)

        fx = trcm._fx
        if fx is None:
            raise RuntimeError('f_conv3 hook did not set TRCM._fx')
        delta = torch.exp(fx[:, 3:4])
        warped_corr = warped_X * delta
        v45 = unfold_taps(warped_corr, trcm.ks)
        idx = trcm._nei_t.to(v45.device)
        v36 = rearrange(v45.index_select(-1, idx),
                        'b c h w n -> b (c n) h w')
        uv = fx[:, :2]
        inb = backwarp_valid_mask(
            rearrange(uv, 'b c t h w -> (b t) c h w'))
        inb = rearrange(inb, '(b t) c h w -> b c t h w', t=T)
        g45 = unfold_taps(inb, trcm.ks)
        vgeo = rearrange(g45.index_select(-1, idx),
                         'b c h w n -> b (c n) h w').detach()
        res32 = res.float()
        d = (v36 - res32) * vgeo
        x_trc = torch.cat([d, vgeo], dim=1)
        delta_t = trcm.head(x_trc)
    trcm._trc_delta = delta_t
    trcm._trc_candidate = res32 + delta_t
    trcm.last = {'fx': fx, 'delta_scale': delta, 'warped_corr': warped_corr}

    with _no_amp():
        blind_feat = rn.relu(rn.blind_res_conv1(Fw_res.float()))
        blind_detect = rn.detect_net(blind_feat.detach(),
                                     center_frame.detach().float())
    y_res = res32.clamp(0.0, 1.0)
    model._bv1_cache = dict(blind_detect=blind_detect, res=res32,
                            delta_T=delta_t, delta_T_res=res32)
    out = dict(Y_Res=y_res, delta_T=delta_t, blind_detect=blind_detect,
               res=res32, lr_warp=warped_X, flow=f_X_final,
               blind_feat=blind_feat)
    if not fuse:
        return out
    with _no_amp():
        b_pred = (blind_detect >= model.mtrc_detect_threshold).float()
        if mode == 'paper_fill':
            m_b = model._fill_only_mask(b_pred)
        elif mode == 'paper_block':
            _, m_b = model._blind_region_gates_impl(
                fill=True, threshold=model.mtrc_detect_threshold)
        else:
            m_b = b_pred
        y_final = (y_res + m_b * delta_t).clamp(0.0, 1.0)
    out.update(Y_final=y_final, B_pred=b_pred, M_b=m_b)
    return out


def get_configured_precision_mode(config_path, section='inference',
                                   default='original_fp32'):
    """Read and validate ``precision_mode`` from a project cfg file."""
    import configparser
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(config_path, encoding='utf-8')
    mode = default
    if cp.has_section(section) and cp.has_option(section, 'precision_mode'):
        mode = cp.get(section, 'precision_mode').strip().lower()
    if mode not in MODES:
        raise ValueError(
            f'unknown precision_mode {mode!r} in [{section}] of {config_path}; '
            f'expected one of {MODES}')
    return mode


def resolve_precision_mode(mode, model=None, device=None):
    """Resolve runtime compatibility; return (effective_mode, reason_or_None).

    The optimized paths require a paper-fusion MTRCNet and CUDA.  On CPU or
    unsupported models/environments the caller is told explicitly and the mode
    falls back to original_fp32 instead of silently changing behaviour.
    """
    if mode not in MODES:
        raise ValueError(f'unknown inference mode {mode!r}; expected {MODES}')
    if mode == 'original_fp32':
        return mode, None
    if model is not None:
        fusion = getattr(model, 'mtrc_fusion_mode', None)
        if fusion not in ('paper', 'paper_fill', 'paper_block'):
            return 'original_fp32', (
                f'precision_mode={mode} requires a paper-fusion MTRCNet '
                f'(got mtrc_fusion_mode={fusion!r}); falling back to original_fp32')
        rn = getattr(model, 'restoration_network', None)
        if rn is None or not hasattr(rn, 'fdf_trc'):
            return 'original_fp32', (
                f'precision_mode={mode} requires MTRCNet TRCM modules; '
                'falling back to original_fp32')
        if (rn.fdf_trc.sampling_mode != 'dense' or not rn.fdf_trc.explicit_differences):
            return 'original_fp32', 'TRCM ablations require original_fp32'
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = None
    if device is not None:
        dt = torch.device(device).type
        if dt != 'cuda':
            return 'original_fp32', (
                f'precision_mode={mode} requires CUDA (device={dt}); '
                'falling back to original_fp32')
    if not torch.cuda.is_available():
        return 'original_fp32', (
            f'precision_mode={mode} requires CUDA '
            '(torch.cuda.is_available()=False); falling back to original_fp32')
    return mode, None


@contextlib.contextmanager
def _exp06_c3_precision_context():
    """Match the verified EXP-06C TF32/cuDNN/determinism settings temporarily."""
    prev = dict(
        cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
        matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        precision=torch.get_float32_matmul_precision(),
        benchmark=bool(torch.backends.cudnn.benchmark),
        deterministic=bool(torch.backends.cudnn.deterministic),
        det_alg=bool(torch.are_deterministic_algorithms_enabled()),
        det_warn=(bool(torch.is_deterministic_algorithms_warn_only_enabled())
                  if hasattr(torch, 'is_deterministic_algorithms_warn_only_enabled')
                  else False),
    )
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch, 'is_deterministic_algorithms_warn_only_enabled'):
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = prev['cudnn_tf32']
        torch.backends.cuda.matmul.allow_tf32 = prev['matmul_tf32']
        torch.set_float32_matmul_precision(prev['precision'])
        torch.backends.cudnn.benchmark = prev['benchmark']
        torch.backends.cudnn.deterministic = prev['deterministic']
        if hasattr(torch, 'is_deterministic_algorithms_warn_only_enabled'):
            torch.use_deterministic_algorithms(prev['det_alg'],
                                               warn_only=prev['det_warn'])
        else:
            torch.use_deterministic_algorithms(prev['det_alg'])


def infer_window(model, x, mode='original_fp32', cfg=None):
    """Run one 5-frame window ``x`` [B,1,5,H,W] in the selected mode.

    Returns a dict with at least Y_final and blind_detect; paper-fusion outputs
    also include Y_Res, delta_T, B_pred, M_b when available.  ``original_fp32``
    keeps the legacy ``MTRCNet.forward`` semantics: in paper fusion modes
    ``result['output']`` and ``Y_final`` are the same tensor.  GT is never used.
    """
    if mode not in MODES:
        raise ValueError(f'unknown inference mode {mode!r}; expected {MODES}')
    device = x.device if torch.is_tensor(x) else None
    effective_mode, reason = resolve_precision_mode(mode, model=model,
                                                     device=device)
    if reason:
        print(f'[mtrc_inference] warning: {reason}', file=sys.stderr)
    if effective_mode == 'original_fp32':
        detect_mode = (getattr(cfg, 'detect_mode', 'detect')
                       if cfg is not None else 'detect')
        device_type = x.device.type if torch.is_tensor(x) else 'cpu'
        with torch.inference_mode():
            with torch.amp.autocast(device_type=device_type, enabled=False):
                rd = model(x, detect_mode=detect_mode)
                o = (model.mtrc_outputs()
                     if hasattr(model, 'mtrc_outputs') else None)
            cache = getattr(model, '_bv1_cache', {}) or {}
        if isinstance(rd, dict):
            y_final = rd.get('Y_final', rd.get('output'))
            blind_detect = rd.get('blind_detect')
        else:
            y_final = rd
            blind_detect = None
        out = dict(Y_final=y_final, blind_detect=blind_detect)
        if o is not None:
            for k in ('Y_Res', 'delta_T', 'B_pred', 'M_b'):
                if k in o:
                    out[k] = o[k]
        if out.get('blind_detect') is None and cache:
            out['blind_detect'] = cache.get('blind_detect')
        if 'res' in cache:
            out['res'] = cache['res']
        return out
    if effective_mode == 'fast_fp32':
        with torch.inference_mode():
            return fast_forward(model, x, fuse=True)
    with torch.inference_mode():
        with _exp06_c3_precision_context():
            with torch.autocast('cuda', dtype=torch.float16):
                return fast_forward_c3(model, x, fuse=True,
                                       keep_res_fp32=True,
                                       keep_iman_fp32=False)
