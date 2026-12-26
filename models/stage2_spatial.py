import torch
import torch.nn as nn
from einops import rearrange

from models.model import AttentionBlock, MultiAttention, RDB          # noqa: F401
from models.stage2_base import (                            # noqa: F401
    BRNet_SemanticStage2, MGAFNet_SemanticStage2, read_semantic_section,
)


class ResRefinementBlock(nn.Module):


    def __init__(self, dim, growth_rate, num_dense_layer, num_multi_attn, num_heads,
                 LayerNorm_type, ffn_expansion_factor, bias, is_first_Fw=False):
        super().__init__()

        self.rdb = RDB(dim, growth_rate, num_dense_layer, bias)

        self.rdb_cond = RDB(dim, growth_rate, num_dense_layer, bias)

        self.conv_cond = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.conv_Fw = nn.Conv2d(dim if is_first_Fw else dim * 2, dim,
                                 kernel_size=1, bias=bias)

        self.ctx = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, stride=1, bias=bias),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, stride=1, bias=bias),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, stride=1, bias=bias),
        )

        self.multi_attn_block = nn.ModuleList([
            AttentionBlock(dim, num_heads, LayerNorm_type, ffn_expansion_factor, bias,
                           is_DA=True, attn_class=MultiAttention)
            for _ in range(num_multi_attn)
        ])

    def forward(self, F, Fw, F0_c):

        F = self.rdb(F)                                     # [B, dim, 1, H, W]
        ctx = self.ctx(F[:, :, 0])                          # [B, dim, H, W]
        cond = self.conv_cond(self.rdb_cond(F)[:, :, 0])    # [B, dim, H, W]
        inp = ctx if Fw is None else torch.cat([Fw, ctx], dim=1)
        Fw = self.conv_Fw(inp)                              # [B, dim, H, W]
        for blk in self.multi_attn_block:

            Fw = blk(Fw, F0_c.squeeze(dim=2), cond)
        return F, Fw


SpatialRefinementBlock = ResRefinementBlock


class BRNet_SemanticStage2_Spatial(BRNet_SemanticStage2):


    def __init__(self, config):
        super().__init__(config)

        _dim = config.dim
        _bias = config.bias


        self.feature_extractor[0] = nn.Conv3d(
            config.in_channels, _dim, kernel_size=[1, 3, 3], padding=[0, 1, 1],
            stride=1, bias=_bias)


        del self.f_conv1
        del self.d_conv
        del self.MMAR_blocks


        self.SRB_blocks = nn.ModuleList([
            ResRefinementBlock(
                _dim, config.growth_rate, config.num_dense_layer,
                config.num_transformer_block, config.num_heads,
                config.LayerNorm_type, config.ffn_expansion_factor, _bias,
                is_first_Fw=(i == 0))
            for i in range(config.num_MMAR)
        ])
        self.res_spatial_only = True

    @property
    def res_blocks(self):

        return self.SRB_blocks

    def _prepare_fx(self, fx):
        """Hook point for opt-in final-flow interventions; default identity."""
        return fx

    # ------------------------------------------------------------------ forward
    def forward(self, x, F, f, KD, blind_mask=None, detect_mode='detect_gate'):


        B, C, T, H, W = x.shape


        F_iman, f_iman, KD_iman = F, f, KD


        x_c = x[:, :, T // 2:T // 2 + 1, :, :]
        F_c = self.feature_extractor(x_c)              # [B, dim, 1, H, W]
        F0_c = F_c
        Fw = None
        for blk in self.SRB_blocks:
            F_c, Fw = blk(F_c, Fw, F0_c)


        res_feat = self.relu(self.res_conv1(Fw))
        res = self.res_conv2(self.upsample(res_feat))


        with torch.no_grad():
            F_all = self.feature_extractor(x)          # [B, dim, T, H, W]
        anchor = self.a_conv(F_all)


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
        f_X_final = self._prepare_fx(f_X_final)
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
        return output, warped_X, anchor, blind_res, blind_gate, final_blind_mask, base_output, blind_detect, res, fdf_output, base_fill


class MGAFNet_SemanticStage2_Spatial(MGAFNet_SemanticStage2):


    def __init__(self, config):
        super().__init__(config)
        self.restoration_network = BRNet_SemanticStage2_Spatial(config)


def build_from_cfg_spatial(cfg_path, verbose=True):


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

    model = MGAFNet_SemanticStage2_Spatial(config)
    if verbose:
        rnet = model.restoration_network
        n_res = sum(p.numel() for n, p in rnet.named_parameters()
                    if n.split('.')[0] not in (
                        'mgdf_feature_extractor', 'mgdf_MMAR_blocks', 'mgdf_f_conv1',
                        'mgdf_d_conv', 'r_conv', 'f_conv2', 'f_conv3',
                        'blind_res_conv1', 'blind_res_conv2', 'blind_gate_conv',
                        'base_alpha_param', 'base_beta_param', 'blind_res_scale_param',
                        'detect_net'))
        n_mgdf = sum(p.numel() for n, p in rnet.named_parameters()
                     if n.split('.')[0] in ('mgdf_feature_extractor', 'mgdf_MMAR_blocks',
                                            'mgdf_f_conv1', 'mgdf_d_conv',
                                            'r_conv', 'f_conv2', 'f_conv3'))
        print(f'[*] 构造 MGAFNet_SemanticStage2_Spatial（Res 纯空间 S1）')
        print(f'    center_free={sem.get("s2_fdf_center_free")}  '
              f'blindres_off={sem.get("s2_blindres_off")}  '
              f'res_self_w={sem.get("s2_res_self_loss_weight")}  '
              f'mgdf_blind_w={sem.get("s2_mgdf_blind_loss_weight")}')
        print(f'    θ_Res = {n_res:,}   θ_MGDF = {n_mgdf:,}')
        print(f'    Res 侧已移除: f_conv1 / d_conv / MMAR_blocks(含 bwarp, conv_f)')
    return config, model
