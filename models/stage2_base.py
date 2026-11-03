import configparser
import sys

import torch
import torch.nn as nn
from einops import rearrange

sys.path.insert(0, '/root/Qtt/FGAF-Net')

from models.model import (                                    # noqa: E402
    IMAN, BRNet, DynamicDownsampling, DynamicFiltering, ImageBWarp, MGAFNet,
    MMAR, MultiAttention, RRDB,
)


class _ZeroOutConv2d(nn.Module):

    def __init__(self, out_channels):
        super().__init__()
        self.out_channels = int(out_channels)

    def forward(self, x):
        return torch.zeros(x.shape[0], self.out_channels, x.shape[-2], x.shape[-1],
                           device=x.device, dtype=x.dtype)


SEMANTIC_KEYS = (
    's2_fdf_center_free',
    's2_blindres_off',
    's2_res_self_loss_weight',
    's2_res_self_blind_balance',
    's2_mgdf_blind_loss_weight',

    's2_scale_calib_loss_weight',
    's2_scale_calib_pool',
    's2_scale_calib_vmin',

    's2_trc_loss_weight',


    's2_trc_blind_weight',
    's2_trc_nonblind_weight',


    's2_blockv1_loss_mode',
    's2_blockv1_gate_area',
    's2_blockv1_gate_depth',
    's2_blockv1_detect_threshold',
    's2_blockv1_loss_beta',
    's2_blockv1_central_size',

    # Paper fusion (Eq. 4): M_b = 1[IBPD >= tau_B];
    # Y_final = clip(Y_Res + M_b * Delta_T, 0, 1); no amplitude gate.
    's2_mtrc_fusion_mode',
    's2_mtrc_detect_threshold',
    # Paper TRCM loss (Eq. 19): L1 on Omega_T + lambda0 * L1 on Omega_bar_T.
    's2_trc_loss_mode',
    's2_trc_lambda0',
    's2_trc_region_mode',

    #   results/blockv1_alignment_diagnosis/LOSS_SHAPE_ANALYSIS.csv）。

    'save_dir',
)

_DEFAULTS = {
    's2_blockv1_loss_mode': 'smoothl1',
    's2_blockv1_gate_area': '21',
    's2_blockv1_gate_depth': '2',
    's2_blockv1_detect_threshold': '0.5',

    's2_blockv1_loss_beta': '0.00392156862745098',

    's2_blockv1_central_size': '0',


    's2_mtrc_fusion_mode': 'paper',
    's2_mtrc_detect_threshold': '0.5',
    's2_trc_loss_mode': 'legacy',
    's2_trc_lambda0': '0.2',
    's2_trc_region_mode': 'blind',
    's2_fdf_center_free': 'False',
    's2_blindres_off': 'False',
    's2_res_self_loss_weight': '1.0',
    's2_res_self_blind_balance': '0.5',

    's2_mgdf_blind_loss_weight': '0.0',

    's2_scale_calib_loss_weight': '0.0',
    's2_scale_calib_pool': '9',
    's2_scale_calib_vmin': '0.999',

    's2_trc_loss_weight': '0.0',
    's2_trc_blind_weight': '5.0',
    's2_trc_nonblind_weight': '1.0',
}


class DynamicFiltering_Semantic(DynamicFiltering):


    def __init__(self, kernel_size, scale, num_seq=5, center_free=False):
        super().__init__(kernel_size, scale)
        self.num_seq = int(num_seq)
        self.center_free = bool(center_free)

    def center_slice(self):

        kk = self.kernel_size * self.kernel_size
        c0 = (self.num_seq // 2) * kk
        return c0, c0 + kk

    def kernel_normalize(self, kernel):
        if not self.center_free:
            return super().kernel_normalize(kernel)
        c0, c1 = self.center_slice()
        keep = torch.ones_like(kernel)
        keep[..., c0:c1] = 0.0
        n = keep.sum(-1, keepdim=True)
        z = kernel * keep
        mean_n = z.sum(-1, keepdim=True) / n
        return (kernel - mean_n + keep / n) * keep


class BRNet_SemanticStage2(BRNet):


    def __init__(self, config):
        super().__init__(config)


        self.fdf = DynamicFiltering_Semantic(
            config.us_kernel_size, config.scale,
            num_seq=config.num_seq,
            center_free=bool(getattr(config, 's2_fdf_center_free', False)),
        )


        self.blindres_off = bool(getattr(config, 's2_blindres_off', False))
        if self.blindres_off:
            self.blind_res_conv2 = _ZeroOutConv2d(config.in_channels)
            self.blind_res_scale_param.requires_grad_(False)
            self.has_blind_res_branch = False


        #     ∇_{θ_Res} L_Res ≠ 0    ∇_{θ_MGDF} L_MGDF ≠ 0


        #    LayerNorm_type / ffn_expansion_factor / bias / is_DA=True /

        _dim = config.dim
        _num_seq = config.num_seq
        _num_flow = config.num_flow
        _num_MMAR = config.num_MMAR
        _bias = config.bias

        self.mgdf_feature_extractor = nn.Sequential(
            nn.Conv3d(config.in_channels + _dim, _dim, kernel_size=[1, 3, 3], padding=[0, 1, 1], stride=1, bias=_bias),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            RRDB(dim=_dim, num_RDB=config.num_RDB, growth_rate=config.growth_rate,
                 num_dense_layer=config.num_dense_layer, bias=_bias),
        )
        self.mgdf_MMAR_blocks = nn.ModuleList([
            MMAR(_dim, _num_seq, config.growth_rate, config.num_dense_layer, _num_flow,
                 config.num_transformer_block, config.num_heads, config.LayerNorm_type,
                 config.ffn_expansion_factor, _bias,
                 is_DA=True, is_first_Fw=True if i == 0 else False,
                 attn_class=MultiAttention) for i in range(_num_MMAR)
        ])
        self.mgdf_f_conv1 = nn.Sequential(
            nn.Conv3d(3 * _num_flow, 3 * _num_flow, kernel_size=[1, 3, 3], padding=[0, 1, 1], stride=1, bias=_bias),
            nn.LeakyReLU(0.2, True),
            nn.Conv3d(3 * _num_flow, 3 * _num_flow, kernel_size=[1, 3, 3], padding=[0, 1, 1], stride=1, bias=_bias),
        )
        self.mgdf_d_conv = nn.Sequential(
            nn.Conv3d(config.ds_kernel_size * config.ds_kernel_size, _dim, kernel_size=3, padding=1, stride=1, bias=_bias),
            nn.LeakyReLU(0.2, True),
            nn.Conv3d(_dim, _dim, kernel_size=3, padding=1, stride=1, bias=_bias),
        )


        self.private_mgdf = True

    def forward(self, x, F, f, KD, blind_mask=None, detect_mode='detect_gate'):


        B, C, T, H, W = x.shape


        F_iman, f_iman, KD_iman = F, f, KD


        F = self.feature_extractor(torch.cat([x, F_iman], dim=1))
        F0_c = F[:, :, T // 2:T // 2 + 1, :, :]
        Fw = None
        f = self.f_conv1(f_iman)
        KD = self.d_conv(KD_iman)

        for blk in self.MMAR_blocks:
            F, Fw, f = blk(F, Fw, f, F0_c, KD)


        res_feat = self.relu(self.res_conv1(Fw))
        res = self.res_conv2(self.upsample(res_feat))


        F_g = self.mgdf_feature_extractor(torch.cat([x, F_iman], dim=1))
        F0_c_g = F_g[:, :, T // 2:T // 2 + 1, :, :]
        Fw_g = None
        f_g = self.mgdf_f_conv1(f_iman)
        KD_g = self.mgdf_d_conv(KD_iman)

        for blk in self.mgdf_MMAR_blocks:
            F_g, Fw_g, f_g = blk(F_g, Fw_g, f_g, F0_c_g, KD_g)


        KR = rearrange(Fw_g, 'b (c t) h w -> b c t h w', t=T)
        KR = self.r_conv(KR)
        f_X_initial = self.f_conv2(f_g)
        _, warped_X_pre = self.bwarp(x, f_X_initial)
        feat_to_cat = torch.cat([f_g, warped_X_pre, x[:, :, T // 2:T // 2 + 1, :, :].repeat([1, 1, T, 1, 1])], dim=1)
        f_X_final = self.f_conv3(feat_to_cat)
        _, warped_X = self.bwarp(x, f_X_final)
        fdf_output = self.fdf(warped_X, KR)


        blind_feat = self.relu(self.blind_res_conv1(Fw))
        raw_blind_res = self.blind_res_conv2(blind_feat)
        blind_gate = self.blind_gate_act(self.blind_gate_conv(blind_feat))

        center_frame = x[:, :, x.shape[2] // 2, :, :]
        blind_detect = self.detect_net(blind_feat.detach(), center_frame.detach())

        base_alpha = torch.sigmoid(self.base_alpha_param).to(Fw.device)
        base_beta = torch.sigmoid(self.base_beta_param).to(Fw.device)
        blind_res_scale = torch.nn.functional.softplus(self.blind_res_scale_param).to(Fw.device)

        blind_res = raw_blind_res * blind_res_scale

        if blind_mask is None:
            if detect_mode == 'threshold':
                center_lr = x[:, :, T // 2, :, :]
                blind_mask = (center_lr <= self.blind_infer_threshold).float()
            else:
                blind_mask = blind_detect
        elif blind_mask.dim() == 5:
            blind_mask = blind_mask[:, :, 0, :, :]

        if blind_mask.shape[-2:] != fdf_output.shape[-2:]:
            blind_mask = torch.nn.functional.interpolate(blind_mask, size=fdf_output.shape[-2:], mode='nearest')

        final_blind_mask = blind_mask * blind_gate

        blind_area_fill = (base_alpha * fdf_output) + (base_beta * res) + blind_res
        output = (1.0 - final_blind_mask) * res + final_blind_mask * blind_area_fill

        base_output = fdf_output + res
        base_fill = (base_alpha * fdf_output) + (base_beta * res)
        anchor = self.a_conv(F)
        return output, warped_X, anchor, blind_res, blind_gate, final_blind_mask, base_output, blind_detect, res, fdf_output, base_fill


class MGAFNet_SemanticStage2(MGAFNet):


    def __init__(self, config):

        super(MGAFNet, self).__init__()
        self.stage = config.stage
        self.stage1_recon_detach_fy = bool(getattr(config, 'stage1_recon_detach_fy', False))
        self.stage1_recon_fixed_confidence = bool(getattr(config, 'stage1_recon_fixed_confidence', False))
        self.stage1_deg_offset_enabled = (bool(getattr(config, 'stage1_deg_offset_enabled', False))
                                          and int(config.stage) == 1)
        self.stage1_deg_offset_scale = float(getattr(config, 'stage1_deg_offset_scale', 1.0))
        self.degradation_learning_network = IMAN(config)
        self.bwarp = ImageBWarp(config.scale, config.num_seq)
        self.ddf = DynamicDownsampling(config.ds_kernel_size, config.scale)
        if self.stage == 2:

            self.restoration_network = BRNet_SemanticStage2(config)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def read_semantic_section(cfg_path):

    p = configparser.ConfigParser()
    p.read(cfg_path)
    out = {}
    for k in SEMANTIC_KEYS:
        if k in out:
            continue
        fallback = _DEFAULTS.get(k, None)
        if 'semantic_stage2' in p and k in p['semantic_stage2']:
            out[k] = p['semantic_stage2'][k]
        elif fallback is not None:
            out[k] = fallback
    for k in ('s2_res_self_loss_weight', 's2_res_self_blind_balance',
              's2_mgdf_blind_loss_weight',

              's2_scale_calib_loss_weight', 's2_scale_calib_vmin',

              's2_trc_loss_weight', 's2_trc_blind_weight', 's2_trc_nonblind_weight'):
        if k in out:
            out[k] = float(out[k])
    for k in ('s2_scale_calib_pool',):
        if k in out:
            out[k] = int(float(out[k]))
    for k in ('s2_blockv1_loss_beta',):
        if k in out:
            out[k] = float(out[k])
    for k in ('s2_mtrc_detect_threshold', 's2_trc_lambda0'):
        if k in out:
            out[k] = float(out[k])
    for k in ('s2_blockv1_central_size',):
        if k in out:
            out[k] = int(float(out[k]))
    for k in ('s2_fdf_center_free', 's2_blindres_off'):
        if k in out:
            out[k] = str(out[k]).strip().lower() in ('1', 'true', 'yes', 'on')
    return out


def build_from_cfg(cfg_path, verbose=True):

    from common.config import Config

    config = Config(cfg_path)
    sem = read_semantic_section(cfg_path)
    for k, v in sem.items():
        if k != 'save_dir':
            setattr(config, k, v)
    if sem.get('save_dir'):
        config.save_dir = sem['save_dir']
    if int(config.stage) != 2:
        raise RuntimeError(f'{cfg_path}: semantic Stage-2 要求 stage == 2，当前 {config.stage}')
    model = MGAFNet_SemanticStage2(config)
    if verbose:
        print(f'[*] 构造 MGAFNet_SemanticStage2：'
              f'center_free={sem.get("s2_fdf_center_free")}  '
              f'blindres_off={sem.get("s2_blindres_off")}  '
              f'res_self_w={sem.get("s2_res_self_loss_weight")}  '
              f'res_self_bal={sem.get("s2_res_self_blind_balance")}  '
              f'mgdf_blind_w={sem.get("s2_mgdf_blind_loss_weight")}')
    return config, model
