"""MTRC-Net deployment model.

Paper Eq. (4): Y_final = clip(Y_Res + M_b * Delta_T, 0, 1).  Three paper-grade
mask definitions are supported, all without an amplitude gate (G_T):
  * `paper`       : M_b = 1[IBPD >= tau_B] (raw threshold);
  * `paper_fill`  : M_b = Fill(1[IBPD >= tau_B]) (enclosed-hole filling only,
                    no area/depth component filtering);
  * `paper_block` : M_b = Fill(Gate(1[IBPD >= tau_B])), where Gate keeps
                    connected components with area >= 21 and depth >= 2 and
                    Fill closes enclosed holes.
`legacy` keeps the historical Block-v1 output path only for reproducing the
2026-10-08 results.
"""
import cv2
import numpy as np
import torch

from models.stage3_trcm import (
    MTRCNetCore, TRCM_TRAINABLE_TOP, TRCM_EXCLUDED, freeze_non_trcm,
)
from models.stage3_trcm import TRCMRestorationNet
from models.stage3_trcm import build_mtrc_core               # noqa: F401


BLOCK_GATE_MIN_AREA = 21
BLOCK_GATE_MIN_DEPTH = 2
BLOCK_GATE_CONNECTIVITY = 8
BLOCK_GATE_DIST_MASK_SIZE = 5
DETECT_THRESHOLD = 0.5


MTRC_FUSION_MODES = ('paper', 'paper_fill', 'paper_block', 'legacy')


def blind_region_gate_np(binary_mask, min_area=BLOCK_GATE_MIN_AREA,
                         min_depth=BLOCK_GATE_MIN_DEPTH):


    m = (binary_mask > 0.5).astype(np.uint8)
    if m.sum() == 0:
        z = np.zeros_like(m, dtype=bool)
        return z, np.zeros(m.shape, np.float32), np.zeros(m.shape, np.int32)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(
        m, connectivity=BLOCK_GATE_CONNECTIVITY)
    keep = np.zeros(n_lab, dtype=bool)
    for cid in range(1, n_lab):
        keep[cid] = int(stats[cid, cv2.CC_STAT_AREA]) >= int(min_area)
    area_ok = keep[labels]
    depth = cv2.distanceTransform(m, cv2.DIST_L2, BLOCK_GATE_DIST_MASK_SIZE)
    return (m > 0) & area_ok & (depth >= float(min_depth)), depth, labels


block_gate_np = blind_region_gate_np


def fill_enclosed_holes(gate_bool):


    g = np.asarray(gate_bool).astype(bool)
    if g.size == 0:
        return g, np.zeros_like(g), dict(n_holes=0, n_added=0)
    inv = (~g).astype(np.uint8)
    if inv.sum() == 0:
        return g, np.zeros_like(g), dict(n_holes=0, n_added=0)
    n_lab, lab = cv2.connectedComponents(inv, connectivity=BLOCK_GATE_CONNECTIVITY)
    border = set(lab[0, :].tolist()) | set(lab[-1, :].tolist()) \
        | set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    border.discard(0)
    is_hole_lab = np.ones(n_lab, bool)
    is_hole_lab[0] = False
    for b in border:
        is_hole_lab[b] = False
    holes = (~g) & is_hole_lab[lab]
    filled = g | holes
    return filled, holes, dict(n_holes=int(is_hole_lab.sum()), n_added=int(holes.sum()))


class MTRCNet(MTRCNetCore):
    """MTRC-Net with IMAN/Res/IBPD frozen and only TRCM trainable."""

    def __init__(self, config):
        super().__init__(config)
        tr, fr = freeze_non_trcm(self)
        self._blockv1_trainable = tr
        self._blockv1_frozen_count = fr
        self._mtrc_trainable = tr
        self._mtrc_frozen_count = fr
        self._bv1_cache = {}
        self.blockv1_gate_area = int(getattr(config, 's2_blockv1_gate_area', BLOCK_GATE_MIN_AREA))
        self.blockv1_gate_depth = float(getattr(config, 's2_blockv1_gate_depth',
                                                BLOCK_GATE_MIN_DEPTH))
        self.blockv1_detect_threshold = float(getattr(config, 's2_blockv1_detect_threshold',
                                                      DETECT_THRESHOLD))

        self.mtrc_fusion_mode = str(
            getattr(config, 's2_mtrc_fusion_mode', 'paper')).strip().lower()
        if self.mtrc_fusion_mode not in MTRC_FUSION_MODES:
            raise ValueError(f's2_mtrc_fusion_mode 必须是 {MTRC_FUSION_MODES}，'
                             f'当前 {self.mtrc_fusion_mode!r}')
        self.mtrc_detect_threshold = float(
            getattr(config, 's2_mtrc_detect_threshold', DETECT_THRESHOLD))
        n_head = sum(p.numel() for p in self.restoration_network.trcm_head.parameters())
        print(f'[*] MTRC-Net freeze: 可训练顶层组 = {TRCM_TRAINABLE_TOP}')
        print(f'    TRCM head 参数量 = {n_head:,}  |  可训练张量 {len(tr)} 个 / '
              f'{sum(p.numel() for p in self.parameters() if p.requires_grad):,} 参数'
              f'；冻结张量 {fr} 个（显式排除 {TRCM_EXCLUDED}）')
        if self.mtrc_fusion_mode == 'paper':
            print(f'    fusion = paper (Eq. 4): '
                  f'M_b = 1[IBPD >= {self.mtrc_detect_threshold:g}]; '
                  f'Y_final = clip(Y_Res + M_b*Delta_T, 0, 1); no amplitude gate')
        elif self.mtrc_fusion_mode == 'paper_fill':
            print(f'    fusion = paper_fill (Eq. 4): '
                  f'M_b = Fill(1[IBPD >= {self.mtrc_detect_threshold:g}]) '
                  f'(enclosed holes only; no area/depth gate); '
                  f'Y_final = clip(Y_Res + M_b*Delta_T, 0, 1); no amplitude gate')
        elif self.mtrc_fusion_mode == 'paper_block':
            print(f'    fusion = paper_block (Eq. 4): '
                  f'M_b = Fill(Gate(1[IBPD >= {self.mtrc_detect_threshold:g}])), '
                  f'area>={self.blockv1_gate_area}, depth>={self.blockv1_gate_depth:g}; '
                  f'Y_final = clip(Y_Res + M_b*Delta_T, 0, 1); no amplitude gate')
        else:
            print(f'    fusion = legacy（历史 Block-v1）：'
                  f'blind-region gate = 1[area>={self.blockv1_gate_area}]·'
                  f'1[depth>={self.blockv1_gate_depth:g}] + enclosed holes；'
                  f'Y_Block = clamp(R_raw + M_block_pred·Δ_T, 0, 1)')


    def forward(self, x, y=None, blind_mask=None, detect_mode='detect_gate'):
        out = super().forward(x, y, blind_mask=blind_mask, detect_mode=detect_mode)
        if isinstance(out, dict) and 'blind_detect' in out:
            rn = self.restoration_network
            self._bv1_cache = dict(blind_detect=out['blind_detect'], res=out['res'],
                                   delta_T=rn._trc_delta, delta_T_res=rn._res_baseline,
                                   direct=rn._trc_direct)
            if self.mtrc_fusion_mode in ('paper', 'paper_fill', 'paper_block'):
                fused = self._paper_fusion()
                if fused is not None:


                    out = dict(out)
                    out['output'] = fused['Y_final']
                    out['Y_final'] = fused['Y_final']
                    out['M_b'] = fused['M_b']
        return out

    def _paper_fusion(self):
        # Eq. (4): Y_final = clip(Y_Res + M_b * Delta_T, 0, 1).
        c = self._bv1_cache
        if not c or c.get('blind_detect') is None or c.get('delta_T') is None:
            return None
        if self.mtrc_fusion_mode == 'paper_block':
            b_pred, m_b = self._blind_region_gates_impl(
                fill=True, threshold=self.mtrc_detect_threshold)
            if m_b is None:
                return None
        elif self.mtrc_fusion_mode == 'paper_fill':
            b_pred = (c['blind_detect'] >= self.mtrc_detect_threshold).float()
            m_b = self._fill_only_mask(b_pred)
        else:
            b_pred = (c['blind_detect'] >= self.mtrc_detect_threshold).float()
            m_b = b_pred
        y_res = c['res'].clamp(0.0, 1.0)
        y_direct = c.get('direct')
        if y_direct is not None:
            # Learned Direct Reconstruction: predict absolute intensity inside
            # M_b; outside M_b the output is strictly Y_Res.
            d_t = y_direct - y_res
            y_final = (y_res + m_b * d_t).clamp(0.0, 1.0)
            return dict(R_raw=c['res'], Y_Res=y_res, delta_T=d_t,
                        Y_direct=y_direct,
                        B_pred=b_pred, M_b=m_b, Y_final=y_final)
        d_t = c['delta_T']
        y_final = (y_res + m_b * d_t).clamp(0.0, 1.0)
        return dict(R_raw=c['res'], Y_Res=y_res, delta_T=d_t,
                    B_pred=b_pred, M_b=m_b, Y_final=y_final)


    def blind_region_gates(self):


        return self._blind_region_gates_impl(fill=True)

    def blind_region_gates_raw(self):

        return self._blind_region_gates_impl(fill=False)

    def _blind_region_gates_impl(self, fill, threshold=None):
        c = self._bv1_cache
        if not c or c.get('blind_detect') is None:
            return None, None
        d = c['blind_detect']
        thr = self.blockv1_detect_threshold if threshold is None else float(threshold)
        b_pred = (d >= thr).float()
        b_np = b_pred.detach().float().to('cpu').numpy()[:, 0]            # [B,H,W]
        raw = np.zeros_like(b_np)
        fl = np.zeros_like(b_np)
        self._bv1_fill_stats = []
        for i in range(b_np.shape[0]):
            g, _, _ = blind_region_gate_np(b_np[i], self.blockv1_gate_area,
                                           self.blockv1_gate_depth)
            raw[i] = g.astype(np.float32)
            f, holes, st = fill_enclosed_holes(g)
            fl[i] = f.astype(np.float32)
            self._bv1_fill_stats.append(st)
        src = fl if fill else raw
        self._bv1_cache['M_block_raw_np'] = raw
        self._bv1_cache['M_block_filled_np'] = fl
        m_block = torch.from_numpy(src).unsqueeze(1).to(b_pred.device, dtype=b_pred.dtype)
        return b_pred, m_block

    def _fill_only_mask(self, b_pred):
        b_np = b_pred.detach().float().to('cpu').numpy()[:, 0]            # [B,H,W]
        out = np.zeros_like(b_np)
        self._bv1_fill_stats = []
        for i in range(b_np.shape[0]):
            filled, holes, st = fill_enclosed_holes(b_np[i] > 0.5)
            out[i] = filled.astype(np.float32)
            self._bv1_fill_stats.append(st)
        return torch.from_numpy(out).unsqueeze(1).to(
            b_pred.device, dtype=b_pred.dtype)

    def mtrc_outputs(self):
        """Return paper-fusion outputs: M_b, Delta_T, Y_final, and Y_Res."""
        c = self._bv1_cache
        if not c or c.get('res') is None or c.get('delta_T') is None:
            return None

        if self.mtrc_fusion_mode in ('paper', 'paper_fill', 'paper_block'):
            f = self._paper_fusion()
            if f is None:
                return None
            return dict(R_raw=f['R_raw'], Y_Res=f['Y_Res'], delta_T=f['delta_T'],
                        Y_direct=f.get('Y_direct'),
                        B_pred=f['B_pred'], M_b=f['M_b'], M_blind=f['M_b'],
                        M_block_pred=f['M_b'],
                        Y_final=f['Y_final'], Y_Block=f['Y_final'])


        b_pred, m_block = self.blockv1_gates()
        r_raw = c['res']
        d_t = c['delta_T']
        y_final = ((r_raw + m_block * d_t).clamp(0.0, 1.0)
                   if m_block is not None else r_raw.clamp(0.0, 1.0))
        return dict(R_raw=r_raw, Y_Res=r_raw.clamp(0.0, 1.0), delta_T=d_t,
                    B_pred=b_pred, M_b=m_block, M_blind=m_block, M_block_pred=m_block,
                    Y_final=y_final, Y_Block=y_final)


    blockv1_gates = blind_region_gates
    blockv1_gates_raw = blind_region_gates_raw
    _bv1_gates_impl = _blind_region_gates_impl
    blockv1_outputs = mtrc_outputs


def build_mtrc_net(cfg_path, verbose=True):


    from common.config import Config
    from models.stage3_trcm import read_semantic_section

    config = Config(cfg_path)
    sem = read_semantic_section(cfg_path)
    for k, v in sem.items():
        if k != 'save_dir':
            setattr(config, k, v)
    if sem.get('save_dir'):
        config.save_dir = sem['save_dir']
    if int(config.stage) != 2:
        raise RuntimeError(f'{cfg_path}: MTRC-Net 要求 stage == 2，当前 {config.stage}')

    model = MTRCNet(config)
    if verbose:
        rn = model.restoration_network
        n_mg = sum(p.numel() for n, p in rn.named_parameters()
                   if n.split('.')[0] in TRCM_TRAINABLE_TOP)
        if model.mtrc_fusion_mode == 'paper':
            print('[*] Build MTRCNet (IMAN + Res + TRCM + IBPD; paper fusion: '
                  'M_b = 1[IBPD >= tau_B]; Y_final = clip(Y_Res + M_b*Delta_T, 0, 1))')
        elif model.mtrc_fusion_mode == 'paper_fill':
            print('[*] Build MTRCNet (IMAN + Res + TRCM + IBPD; paper_fill fusion: '
                  'M_b = Fill(1[IBPD >= tau_B]) (enclosed holes only); '
                  'Y_final = clip(Y_Res + M_b*Delta_T, 0, 1))')
        elif model.mtrc_fusion_mode == 'paper_block':
            print('[*] Build MTRCNet (IMAN + Res + TRCM + IBPD; paper_block fusion: '
                  'M_b = Fill(Gate(1[IBPD >= tau_B])); '
                  'Y_final = clip(Y_Res + M_b*Delta_T, 0, 1))')
        else:
            print('[*] 构造 MTRCNet（IMAN + Res + TRCM + IBPD；legacy fusion：'
                  'Y_Block = clamp(R_raw + M_block_pred·Δ_T, 0, 1)）')
        print(f'    可训练参数合计 = {n_mg:,}（含 TRCM head）  排除组 = {TRCM_EXCLUDED}')
    return config, model


MGAFNet_BlockV1 = MTRCNet
build_from_cfg_blockv1 = build_mtrc_net
