import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from models.model import backwarp_valid_mask                            # noqa: F401
from models.stage2_base import read_semantic_section           # noqa: F401
from models.stage3_base import (                        # noqa: E402,F401
    CH_DELTA, CH_LQ, V2_OUT_CH, BRNet_SemanticStage2_Spatial_MGDFv2,
    MGAFNet_SemanticStage2_Spatial_MGDFv2,
)


TRCM_TRAINABLE_TOP = ('mgdf_feature_extractor', 'mgdf_MMAR_blocks', 'mgdf_f_conv1',
                      'mgdf_d_conv', 'f_conv2', 'f_conv3', 'trc_head')
TRCM_EXCLUDED = ('r_conv',)


TRC_TRAINABLE_TOP = TRCM_TRAINABLE_TOP
TRC_EXCLUDED = TRCM_EXCLUDED


def freeze_non_trcm(model):


    tr, fr = [], 0
    for n, p in model.named_parameters():
        parts = n.split('.')
        top2 = parts[1] if len(parts) > 1 else ''
        if top2 in TRCM_TRAINABLE_TOP:
            p.requires_grad_(True)
            tr.append(n)
        else:
            p.requires_grad_(False)
            fr += 1
    return tr, fr


freeze_non_trc = freeze_non_trcm


# ============================================================================


# ============================================================================
def unfold_taps(v, ks):


    b, c, t, h, w = v.shape
    num_pad = ks // 2
    x = rearrange(v, 'b c t h w -> (b t) c h w')
    x = F.pad(x, (num_pad, num_pad, num_pad, num_pad), mode='replicate')
    x = F.unfold(x, [ks, ks], padding=0)
    return rearrange(x, '(b t) (c k1 k2) (h w) -> b c h w (t k1 k2)',
                     b=b, t=t, c=c, k1=ks, k2=ks, h=h, w=w)


def point_sample_taps(v, ks):
    """Keep only each frame's (0, 0) tap in the original flattened slot layout."""
    if ks < 1 or ks % 2 == 0:
        raise ValueError(f'ks must be a positive odd integer, got {ks}')
    b, c, t, h, w = v.shape
    center_slot = (ks * ks) // 2
    center = rearrange(v, 'b c t h w -> b c h w t')
    slots = [center if index == center_slot else torch.zeros_like(center)
             for index in range(ks * ks)]
    return rearrange(torch.stack(slots, dim=-1), 'b c h w t k -> b c h w (t k)')


def compose_trcm_features(neighbors, residual, geometry, explicit_differences=True):
    features = neighbors - residual if explicit_differences else neighbors
    return torch.cat([features * geometry, geometry], dim=1)


def neighbor_slots(T, ks):

    kk = ks * ks
    c0 = (T // 2) * kk
    return [i for i in range(T * kk) if not (c0 <= i < c0 + kk)], c0, c0 + kk


# ============================================================================

# ============================================================================
class TRCMResidualHead(nn.Module):


    def __init__(self, in_ch, bias=True, aux_in_ch=0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=bias), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1, bias=bias), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1, bias=bias),
        )

        nn.init.zeros_(self.net[-1].weight)
        if self.net[-1].bias is not None:
            nn.init.zeros_(self.net[-1].bias)
        self.aux_in_ch = int(aux_in_ch)
        self.aux_proj = None
        if self.aux_in_ch > 0:
            # Zero-initialized auxiliary projection, no bias.  Preserve the
            # original construction RNG sequence for every architecture.
            rng_state = torch.get_rng_state()
            try:
                self.aux_proj = nn.Conv2d(self.aux_in_ch, 32, 3, padding=1, bias=False)
                nn.init.zeros_(self.aux_proj.weight)
            finally:
                torch.set_rng_state(rng_state)

    def forward(self, x, aux=None):
        if self.aux_proj is None:
            return torch.tanh(self.net(x))
        if aux is None:
            raise ValueError('Auxiliary head requires aux input')
        if aux.shape != (x.shape[0], self.aux_in_ch, x.shape[-2], x.shape[-1]):
            raise ValueError(f'Bad aux shape {tuple(aux.shape)} for x {tuple(x.shape)}')
        h = self.net[0](x) + self.aux_proj(aux)
        h = self.net[1](h)
        h = self.net[2](h)
        h = self.net[3](h)
        h = self.net[4](h)
        return torch.tanh(h)


TrcHead = TRCMResidualHead


# ============================================================================

# ============================================================================
class TRCM(nn.Module):


    def __init__(self, inner, owner, head, num_seq, ks,
                 sampling_mode='dense', explicit_differences=True):
        super().__init__()
        self.inner = inner


        object.__setattr__(self, 'owner', owner)
        object.__setattr__(self, 'head', head)
        self.num_seq = int(num_seq)
        self.ks = int(ks)
        self.sampling_mode = str(sampling_mode)
        self.explicit_differences = bool(explicit_differences)
        if self.sampling_mode not in ('dense', 'point_sampling'):
            raise ValueError(f'Unsupported TRCM sampling mode: {self.sampling_mode!r}')
        self._fx = None
        self.last = {}
        self.nei, self.c0, self.c1 = neighbor_slots(self.num_seq, self.ks)
        self._nei_t = torch.tensor(self.nei, dtype=torch.long)

    def set_fx(self, fx):
        self._fx = fx

    def forward(self, warped_X, KR):
        fx = self._fx
        if fx is None:
            raise RuntimeError('TRCM 未拿到 f_X_final —— f_conv3 的 hook 失效')
        T = self.num_seq
        c_base = torch.sigmoid(fx[:, 2:3])
        delta = torch.exp(fx[:, CH_DELTA:CH_DELTA + 1])

        warped_corr = warped_X * delta
        x_raw = warped_X / c_base.clamp_min(1e-6)
        log_q = -F.softplus(fx[:, CH_LQ:CH_LQ + 1])
        self.last = {'x_raw': x_raw, 's_final': c_base * delta, 'delta_scale': delta,
                     'log_q': log_q, 'c_base': c_base, 'fx': fx,
                     'warped_corr': warped_corr}


        tap_sampler = point_sample_taps if self.sampling_mode == 'point_sampling' else unfold_taps
        v45 = tap_sampler(warped_corr, self.ks)                       # [b,1,H,W,45]
        idx = self._nei_t.to(v45.device)
        v36 = rearrange(v45.index_select(-1, idx), 'b c h w n -> b (c n) h w')   # [b,36,H,W]


        bw = self.owner.bwarp
        uv = fx[:, :2]
        inb = backwarp_valid_mask(rearrange(uv, 'b c t h w -> (b t) c h w'))
        inb = rearrange(inb, '(b t) c h w -> b c t h w', t=T)         # [b,1,T,H,W]
        g45 = tap_sampler(inb, self.ks)
        vgeo = rearrange(g45.index_select(-1, idx), 'b c h w n -> b (c n) h w').detach()

        # ── ③ temporal discrepancy ────────────────────────────────────────────────
        res = self.owner._res_baseline
        if res is None:
            raise RuntimeError('TRCM 未拿到 Y_Res 基线 —— res_conv2 的 hook 失效')
        rel_mode = getattr(self.owner, 'candidate_reliability', 'geometry_only')
        aux_input = None
        if rel_mode == 'predicted_soft':
            from .candidate_reliability import weights
            source = self.owner._neighbor_probs
            self.owner._neighbor_probs = None
            p, reliability = weights(bw, source, fx, vgeo, idx)
            if getattr(self, 'capture_reliability', False):
                self.last['reliability'] = (source, p, vgeo, reliability)
            vgeo = reliability
        elif rel_mode in ('aux_q', 'aux_v', 'f_decoupled'):
            from .candidate_reliability import weights
            source = self.owner._neighbor_probs
            self.owner._neighbor_probs = None
            p, reliability = weights(bw, source, fx, vgeo, idx)
            if getattr(self, 'capture_reliability', False):
                self.last['reliability'] = (source, p, vgeo, reliability)
            if rel_mode == 'aux_q':
                aux_input = (vgeo * p).detach()                   # Q = V * P_pred
                self.last['aux_input'] = aux_input
            elif rel_mode == 'aux_v':
                aux_input = vgeo.detach()                          # repeated geometry V
                self.last['aux_input'] = aux_input
            # f_decoupled uses reliability in the second 36 channels below
        if rel_mode == 'f_decoupled':
            feat = (v36 - res) if self.explicit_differences else v36
            x_trc = torch.cat([feat * vgeo, reliability], dim=1)  # [D_geo, V*(1-P)]
        else:
            x_trc = compose_trcm_features(v36, res, vgeo, self.explicit_differences)

        if aux_input is not None:
            dT = self.head(x_trc, aux=aux_input)
        else:
            dT = self.head(x_trc)                                      # [b,1,H,W]，tanh
        self.owner._trc_delta = dT
        self.owner._trc_candidate = res + dT

        return self.owner._trc_candidate


FdfTrcWrapper = TRCM


class TRCMRestorationNet(BRNet_SemanticStage2_Spatial_MGDFv2):


    def __init__(self, config):
        super().__init__(config)
        T, ks = config.num_seq, config.us_kernel_size
        n_nei = len(neighbor_slots(T, ks)[0])

        self.candidate_reliability = getattr(config, 'candidate_reliability', 'geometry_only')
        aux_in_ch = 36 if self.candidate_reliability in ('aux_q', 'aux_v') else 0
        self.trc_head = TRCMResidualHead(2 * n_nei, bias=config.bias, aux_in_ch=aux_in_ch)

        self._res_baseline = None
        self._trc_delta = None
        self._trc_candidate = None
        self._res_hook = self.res_conv2.register_forward_hook(self._on_res)

        self._fx_hook_trc = self.f_conv3.register_forward_hook(
            lambda m, i, o: self.fdf_trc.set_fx(o))

        self.fdf_trc = TRCM(
            self.fdf_v2.inner,
            self,
            self.trc_head,
            T,
            ks,
            sampling_mode=getattr(config, 'trcm_sampling_mode', 'dense'),
            explicit_differences=getattr(config, 'trcm_explicit_differences', True),
        )
        self.fdf = self.fdf_trc
        if self.candidate_reliability in (
                'predicted_soft', 'aux_q', 'aux_v', 'f_decoupled') and (
                T != 5 or ks != 3 or self.fdf.sampling_mode != 'dense'
                or not self.fdf.explicit_differences or self.bwarp.scale != 1):
            raise ValueError('Reliability modes require the full dense TRCM')
        self.trcm_enabled = True
        self.mgtrc = True


    @property
    def trcm_head(self):

        return self.trc_head

    @property
    def trcm_module(self):

        return self.fdf_trc

    @property
    def trcm_delta(self):

        return self._trc_delta

    @property
    def trcm_candidate(self):

        return self._trc_candidate

    def _on_res(self, mod, inp, out):
        self._res_baseline = out

    def forward(self, x, F, f, KD, blind_mask=None, detect_mode='detect_gate'):
        if self.candidate_reliability in (
                'predicted_soft', 'aux_q', 'aux_v', 'f_decoupled'):
            from .candidate_reliability import neighbor_probabilities
            self._neighbor_probs = neighbor_probabilities(self, x)
        out = super().forward(x, F, f, KD, blind_mask=blind_mask, detect_mode=detect_mode)
        (output, warped_X, anchor, blind_res, blind_gate, final_blind_mask,
         base_output, blind_detect, res, fdf_output, base_fill) = out


        y_trc = res + final_blind_mask * self._trc_delta
        return (y_trc, warped_X, anchor, blind_res, blind_gate, final_blind_mask,
                fdf_output + res, blind_detect, res, fdf_output, base_fill)


class MTRCNetCore(MGAFNet_SemanticStage2_Spatial_MGDFv2):


    def __init__(self, config):
        super().__init__(config)
        self.restoration_network = TRCMRestorationNet(config)

    def mgdf_scale_calib_quantities(self):


        q = self.restoration_network.fdf_trc.last
        if not q:
            return None
        return {k: q[k] for k in ('x_raw', 's_final', 'delta_scale', 'log_q', 'c_base', 'fx')}

    def trcm_residuals(self):


        rn = self.restoration_network
        if rn._trc_delta is None or rn._res_baseline is None:
            return None
        return rn._trc_delta, rn._res_baseline


    trc_residuals = trcm_residuals


# ============================================================================

# ============================================================================
def build_trcm_init_ckpt(v2_ckpt, config, device='cpu'):


    ck = torch.load(v2_ckpt, map_location='cpu', weights_only=False)
    aux_in_ch = 36 if getattr(config, 'candidate_reliability', 'geometry_only') in ('aux_q', 'aux_v') else 0
    head_sd = {f'trc_head.{k}': v.detach().cpu().clone()
               for k, v in TRCMResidualHead(2 * (config.num_seq - 1) * config.us_kernel_size ** 2,
                                            bias=config.bias, aux_in_ch=aux_in_ch).state_dict().items()}
    sd = dict(ck['model_R_state_dict'])
    dup = set(sd) & set(head_sd)
    assert not dup, f'trc_head 的 key 与既有 key 撞名：{sorted(dup)[:5]}'
    sd.update(head_sd)
    out = dict(ck)
    out['model_R_state_dict'] = sd
    out['mgtrc_from'] = {'v2_ckpt': str(v2_ckpt), 'added': sorted(head_sd)}
    return out


def build_mtrc_core(cfg_path, verbose=True):
    from common.config import Config

    config = Config(cfg_path)
    sem = read_semantic_section(cfg_path)
    for k, v in sem.items():
        if k != 'save_dir':
            setattr(config, k, v)
    if sem.get('save_dir'):
        config.save_dir = sem['save_dir']
    if int(config.stage) != 2:
        raise RuntimeError(f'{cfg_path}: MTRC-Net/TRCM 要求 stage == 2，当前 {config.stage}')

    model = MTRCNetCore(config)
    if verbose:
        rn = model.restoration_network
        n_head = sum(p.numel() for p in rn.trcm_head.parameters())
        n_mg = sum(p.numel() for n, p in rn.named_parameters()
                   if n.split('.')[0] in TRCM_TRAINABLE_TOP)
        print(f'[*] 构造 MTRCNetCore（IMAN + Res + TRCM + IBPD；'
              f'Y_TRC = Y_Res + B·Δ_T；V_infer = V_geo 纯几何）')
        print(f'    TRCM head 参数量 = {n_head:,}  |  可训练顶层组 = {TRCM_TRAINABLE_TOP}')
        print(f'    可训练参数合计 = {n_mg:,}（含 TRCM head）  排除组 = {TRCM_EXCLUDED}')
    return config, model


# ============================================================================

# ============================================================================
MGAFNet_SemanticStage2_Spatial_MGTRC = MTRCNetCore
BRNet_SemanticStage2_Spatial_MGTRC = TRCMRestorationNet
build_from_cfg_mgtrc = build_mtrc_core
build_trc_init_ckpt = build_trcm_init_ckpt
