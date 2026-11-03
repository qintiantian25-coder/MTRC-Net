import torch
import torch.nn as nn
import torch.nn.functional as F

from models.stage2_base import MGAFNet_SemanticStage2, read_semantic_section  # noqa: F401
from models.stage2_spatial import (                        # noqa: F401
    BRNet_SemanticStage2_Spatial, MGAFNet_SemanticStage2_Spatial,
)


SEMANTIC_MGDF_TOP = ('mgdf_feature_extractor', 'mgdf_MMAR_blocks', 'mgdf_f_conv1',
                     'mgdf_d_conv', 'r_conv', 'f_conv2', 'f_conv3')

V2_OUT_CH = 5              # (u, v, c_base, Δs, l_q)
CH_DELTA, CH_LQ = 3, 4


def freeze_non_mgdf(model):


    tr, fr = [], 0
    for n, p in model.named_parameters():
        top = n.split('.')[0]


        parts = n.split('.')
        top2 = parts[1] if len(parts) > 1 else ''
        if top2 in SEMANTIC_MGDF_TOP:
            p.requires_grad_(True)
            tr.append(n)
        else:
            p.requires_grad_(False)
            fr += 1
    return tr, fr


# ============================================================================

# ============================================================================
class FdfV2Wrapper(nn.Module):


    def __init__(self, inner, num_seq, center_idx):
        super().__init__()
        self.inner = inner
        self.num_seq = int(num_seq)
        self.center_idx = int(center_idx)
        self._fx = None
        self.last = {}


        self.use_q = True

    def set_fx(self, fx):
        self._fx = fx

    def forward(self, warped_X, KR):
        fx = self._fx
        if fx is None:
            raise RuntimeError('FdfV2Wrapper 未拿到 f_X_final —— f_conv3 的 hook 失效')
        c_base = torch.sigmoid(fx[:, 2:3])
        delta = torch.exp(fx[:, CH_DELTA:CH_DELTA + 1])
        log_q = -F.softplus(fx[:, CH_LQ:CH_LQ + 1])


        warped_corr = warped_X * delta


        x_raw = warped_X / c_base.clamp_min(1e-6)
        self.last = {'x_raw': x_raw, 's_final': c_base * delta, 'delta_scale': delta,
                     'log_q': log_q, 'c_base': c_base, 'fx': fx,


                     'warped_corr': warped_corr}

        return self.inner(warped_corr, KR + log_q if self.use_q else KR)


class BRNet_SemanticStage2_Spatial_MGDFv2(BRNet_SemanticStage2_Spatial):


    def __init__(self, config):
        super().__init__(config)
        old = self.f_conv3[-1]
        assert isinstance(old, nn.Conv3d) and old.out_channels == 3, \
            f'f_conv3 末层预期 3 通道，实际 {getattr(old, "out_channels", None)}'
        new = nn.Conv3d(old.in_channels, V2_OUT_CH, kernel_size=old.kernel_size,
                        padding=old.padding, stride=old.stride, bias=(old.bias is not None))


        nn.init.zeros_(new.weight)
        if new.bias is not None:
            nn.init.zeros_(new.bias)
        self.f_conv3[-1] = new

        self.fdf_v2 = FdfV2Wrapper(self.fdf, config.num_seq, config.num_seq // 2)
        self.fdf = self.fdf_v2
        self._fx_hook = self.f_conv3.register_forward_hook(self._on_fconv3)
        self.mgdf_v2 = True

    def _on_fconv3(self, mod, inp, out):
        self.fdf_v2.set_fx(out)


class MGAFNet_SemanticStage2_Spatial_MGDFv2(MGAFNet_SemanticStage2_Spatial):


    def __init__(self, config):
        super().__init__(config)
        self.restoration_network = BRNet_SemanticStage2_Spatial_MGDFv2(config)

    def mgdf_scale_calib_quantities(self):

        q = self.restoration_network.fdf_v2.last
        if not q:
            return None
        return {k: q[k] for k in ('x_raw', 's_final', 'delta_scale', 'log_q', 'c_base', 'fx')}


# ============================================================================

# ============================================================================
def upgrade_v1_ckpt_to_v2(ck):


    sd = dict(ck['model_R_state_dict'])
    for key in list(sd.keys()):
        if key.startswith('f_conv3.2.'):
            w = sd[key]
            if key.endswith('.weight'):
                assert w.shape[0] == 3, f'{key} 预期 3 个输出通道，实际 {w.shape}'
                nw = torch.zeros((V2_OUT_CH,) + tuple(w.shape[1:]), dtype=w.dtype)
                nw[:3] = w
                sd[key] = nw
            elif key.endswith('.bias'):
                assert w.shape[0] == 3, f'{key} 预期 3，实际 {w.shape}'
                nb = torch.zeros((V2_OUT_CH,), dtype=w.dtype)
                nb[:3] = w
                sd[key] = nb
    out = dict(ck)
    out['model_R_state_dict'] = sd
    out['mgdfv2_upgraded_from'] = {'f_conv3_out_ch': 3, 'to': V2_OUT_CH}
    return out


def build_from_cfg_mgdfv2(cfg_path, verbose=True):

    from common.config import Config

    config = Config(cfg_path)
    sem = read_semantic_section(cfg_path)
    for k, v in sem.items():
        if k != 'save_dir':
            setattr(config, k, v)
    if sem.get('save_dir'):
        config.save_dir = sem['save_dir']
    if int(config.stage) != 2:
        raise RuntimeError(f'{cfg_path}: MGDF-v2 要求 stage == 2，当前 {config.stage}')

    model = MGAFNet_SemanticStage2_Spatial_MGDFv2(config)
    if verbose:
        rnet = model.restoration_network
        n_mg = sum(p.numel() for n, p in rnet.named_parameters()
                   if n.split('.')[0] in SEMANTIC_MGDF_TOP)
        n_all = sum(p.numel() for p in rnet.parameters())
        print(f'[*] 构造 MGAFNet_SemanticStage2_Spatial_MGDFv2（5 通道 f_conv3）')
        print(f'    center_free={sem.get("s2_fdf_center_free")}  '
              f'blindres_off={sem.get("s2_blindres_off")}  '
              f'scale_calib_w={sem.get("s2_scale_calib_loss_weight")}  '
              f'pool={sem.get("s2_scale_calib_pool")}  vmin={sem.get("s2_scale_calib_vmin")}')
        print(f'    θ_MGDF = {n_mg:,} / restoration 总参数 {n_all:,}')
    return config, model
