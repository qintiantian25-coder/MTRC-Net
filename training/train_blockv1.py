import hashlib
import json
import os
import time

import numpy as np
import torch

from models.mtrc_net import (blind_region_gate_np)
from models.stage3_trcm import TRCM_TRAINABLE_TOP
from training.train_semantic_stage2 import Trainer_SemanticStage2

REGIONS = ('all_blind', 'block_interior', 'depth_2_4', 'depth_4_6', 'depth_ge6',
           'block_boundary', 'nonblind', 'full')
DEPTH_STRATA = (('depth_2_4', 2, 4), ('depth_4_6', 4, 6), ('depth_ge6', 6, float('inf')))
BACKBONE_GROUPS = tuple(g for g in TRCM_TRAINABLE_TOP if g != 'trc_head')
HEAD_GROUP = 'trc_head'


def _np_blind_region_gate(mask_np, eps=0.5):

    B = mask_np.shape[0]
    gate = np.zeros(mask_np.shape, bool)
    depth = np.zeros(mask_np.shape, np.float32)
    for i in range(B):
        g, d, _ = blind_region_gate_np(mask_np[i] > eps)
        gate[i] = g
        depth[i] = d
    return gate, depth


_np_block_gate = _np_blind_region_gate


def _pearson(a, b):
    if a.size < 2:
        return 0.0
    a = a - a.mean(); b = b - b.mean()
    d = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def _spearman(a, b):
    if a.size < 2:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return _pearson(ra, rb)


class Trainer_BlockV1(Trainer_SemanticStage2):


    ISOLATED_WEIGHT_KEYS = (
        'restoration_loss_weight', 'blind_restore_loss_weight', 'blind_res_loss_weight',
        'blind_boundary_loss_weight', 'blind_gate_tv_weight', 'blind_gate_sparsity_weight',
        'detect_loss_weight', 'stage1_recon_loss_weight', 'stage2_recon_loss_weight',
        'hr_warping_loss_weight', 'lr_warping_loss_weight', 'R_TA_loss_weight',
        'D_TA_loss_weight', 'BDNet_weight',
        's2_res_self_loss_weight', 's2_mgdf_blind_loss_weight', 's2_scale_calib_loss_weight',
    )

    def __init__(self, config, model):
        super().__init__(config=config, model=model)
        self._isolate_objective()
        self._bv1_val = None

    def save_best_model_tagged(self, epoch, tag):
        if tag == 'blockv1_trc' and hasattr(self, 'ipt_losses'):
            from pathlib import Path
            from ipt_experiments.stage3 import checkpoint_meta
            from ipt_experiments.training import _save_checkpoint
            state = self._build_checkpoint_dict(epoch)
            state.update(checkpoint_meta(self))
            return _save_checkpoint(Path(self.checkpoint_path) / 'model_best_blockv1_trc.pt', state)
        return super().save_best_model_tagged(epoch, tag)

    def _isolate_objective(self):
        rows = []
        for k in self.ISOLATED_WEIGHT_KEYS:
            old = getattr(self.config, k, None)
            if old is None:
                continue
            setattr(self.config, k, 0.0)
            rows.append((k, old))
        trc_w = float(getattr(self.config, 's2_trc_loss_weight', 1.0))
        mode = str(getattr(self.config, 's2_trc_loss_mode', 'legacy'))
        print(f'[*] MTRC-Net objective isolation: L_TRC/TRCM (loss_mode = {mode})')
        print('    ' + '  '.join(f'{k}:{float(o):g}->0' for k, o in rows if float(o) != 0))
        print(f'    s2_trc_loss_weight = {trc_w:g}（保留） ⇒ total_loss ≡ {trc_w:g} × L_TRC')

    # ══════════════════════════ Loss ══════════════════════════
    def _trc_residual_loss(self, delta_T, res, gt_center_2d, blind_mask_2d,
                           blind_pixels, non_blind_pixels):
        mode = str(getattr(self.config, 's2_trc_loss_mode', 'legacy')).lower()
        if mode in ('paper', 'paper_l1', 'l1'):
            if str(getattr(self.config, 'reconstruction_mode', 'residual')).lower() == 'direct':
                rn = self.model.restoration_network
                y_direct = getattr(rn, '_trc_direct', None)
                if y_direct is None:
                    raise RuntimeError('Direct reconstruction loss requires a direct head forward')
                return self._paper_direct_loss(y_direct, res, gt_center_2d, blind_mask_2d)
            return self._paper_trc_loss(delta_T, res, gt_center_2d, blind_mask_2d)

        dev, dt = delta_T.device, delta_T.dtype
        b_np = blind_mask_2d.detach().to('cpu').numpy()[:, 0]
        gate_np, _ = _np_block_gate(b_np)
        M = torch.from_numpy(gate_np.astype(np.float32)).unsqueeze(1).to(dev, dtype=dt)
        B = blind_mask_2d
        Q = B * (1.0 - M)
        N = 1.0 - B


        _cs = int(getattr(self.config, 's2_blockv1_central_size', 0) or 0)
        if _cs > 0 and _cs < M.shape[-1]:
            H, W = M.shape[-2], M.shape[-1]
            y0, x0 = (H - _cs) // 2, (W - _cs) // 2
            win = torch.zeros_like(M)
            win[..., y0:y0 + _cs, x0:x0 + _cs] = 1.0
            M = M * win
            Q = Q * win
            N = N * win


        tgt = ((gt_center_2d - res).detach()) * M

        zero = torch.zeros((), device=dev, dtype=dt)
        sM, sQ, sN = float(M.sum()), float(Q.sum()), float(N.sum())
        mode = str(getattr(self.config, 's2_blockv1_loss_mode', 'smoothl1'))

        if mode == 'mse':
            def _mse(pm, tm, n):
                return ((pm - tm) ** 2).sum() / max(n, 1.0)
            L_block = _mse(delta_T * M, tgt, sM) if sM > 0 else zero
            L_bnd = _mse(delta_T * Q, torch.zeros_like(delta_T), sQ) if sQ > 0 else zero
            L_nb = _mse(delta_T * N, torch.zeros_like(delta_T), sN) if sN > 0 else zero
        else:


            _beta = float(getattr(self.config, 's2_blockv1_loss_beta', 1.0 / 255.0))
            sl = lambda a, b: torch.nn.functional.smooth_l1_loss(          # noqa: E731
                a, b, reduction='sum', beta=_beta)
            L_block = sl(delta_T * M, tgt) / max(sM, 1.0) if sM > 0 else zero
            L_bnd = sl(delta_T * Q, torch.zeros_like(delta_T)) / max(sQ, 1.0) if sQ > 0 else zero
            L_nb = sl(delta_T * N, torch.zeros_like(delta_T)) / max(sN, 1.0) if sN > 0 else zero

        act = [v for v, s in ((L_bnd, sQ), (L_nb, sN)) if s > 0]
        L_off = (sum(act) / len(act)) if act else zero
        self._bv1_last_L_TRC = (5.0 * L_block + L_off) / 6.0
        with torch.no_grad():
            self._bv1_last_parts = dict(L_block=float(L_block.detach()),
                                        L_boundary=float(L_bnd.detach()),
                                        L_nonblind=float(L_nb.detach()),
                                        L_off=float(L_off.detach()),
                                        n_M=int(sM), n_Q=int(sQ), n_N=int(sN), mode=mode)
        return self._bv1_last_L_TRC

    def _paper_trc_loss(self, delta_T, res, gt_center_2d, blind_mask_2d):
        """Paper Eq. (19): L1 on Omega_T + lambda0 * L1 on Omega_bar_T.

        Omega_T = GT blind pixels (default) or block-interior pixels
        (`s2_trc_region_mode=block_interior`).  Omega_bar_T is its complement.
        Both regions are restricted to the same central supervision window used
        by the legacy trainer.  Delta_T* = GT - clamp(Y_Res, 0, 1), detached.
        """
        dev, dt = delta_T.device, delta_T.dtype
        base = (blind_mask_2d > 0.5).to(dtype=dt)
        region_mode = str(getattr(self.config, 's2_trc_region_mode', 'blind')).lower()
        if region_mode == 'block_interior':
            b_np = blind_mask_2d.detach().to('cpu').numpy()[:, 0]
            gate_np, _ = _np_blind_region_gate(b_np)
            base = torch.from_numpy(gate_np.astype(np.float32)).unsqueeze(1).to(
                device=dev, dtype=dt)
        elif region_mode != 'blind':
            raise ValueError(f'unknown s2_trc_region_mode: {region_mode!r}')

        _cs = int(getattr(self.config, 's2_blockv1_central_size', 0) or 0)
        if _cs > 0 and _cs < base.shape[-1]:
            H, W = base.shape[-2], base.shape[-1]
            y0, x0 = (H - _cs) // 2, (W - _cs) // 2
            win = torch.zeros_like(base)
            win[..., y0:y0 + _cs, x0:x0 + _cs] = 1.0
        else:
            win = torch.ones_like(base)

        omega = base * win
        omega_bar = (1.0 - base) * win
        target = ((gt_center_2d - res.clamp(0.0, 1.0)).detach()) * omega
        lam0 = float(getattr(self.config, 's2_trc_lambda0', 0.2))
        zero = torch.zeros((), device=dev, dtype=dt)
        n_pos = float(omega.sum())
        n_zero = float(omega_bar.sum())
        l_pos = ((delta_T - target).abs() * omega).sum() / max(n_pos, 1.0) \
            if n_pos > 0 else zero
        l_zero = (delta_T.abs() * omega_bar).sum() / max(n_zero, 1.0) \
            if n_zero > 0 else zero
        total = l_pos + lam0 * l_zero
        self._bv1_last_L_TRC = total
        with torch.no_grad():
            self._bv1_last_parts = dict(
                L_target=float(l_pos.detach()),
                L_zero=float(l_zero.detach()),
                lambda0=lam0,
                n_OmegaT=int(n_pos),
                n_Omega_bar_T=int(n_zero),
                mode='paper_l1',
                region_mode=region_mode,
            )
        return total

    def _paper_direct_loss(self, y_direct, res, gt_center_2d, blind_mask_2d):
        """Learned Direct Reconstruction loss (same regions/weights as paper_l1).

        L_direct = mean_{Omega_T}|Y_direct - GT|
                 + lambda0 * mean_{Omega_bar_T}|Y_direct - clamp(Y_Res,0,1)|.
        It is algebraically equivalent to paper_l1 with
        delta_T = Y_direct - clamp(Y_Res,0,1), but is evaluated directly on the
        absolute sigmoid output to keep the direct parameterization explicit.
        """
        dev, dt = y_direct.device, y_direct.dtype
        base = (blind_mask_2d > 0.5).to(dtype=dt)
        region_mode = str(getattr(self.config, 's2_trc_region_mode', 'blind')).lower()
        if region_mode == 'block_interior':
            b_np = blind_mask_2d.detach().to('cpu').numpy()[:, 0]
            gate_np, _ = _np_blind_region_gate(b_np)
            base = torch.from_numpy(gate_np.astype(np.float32)).unsqueeze(1).to(
                device=dev, dtype=dt)
        elif region_mode != 'blind':
            raise ValueError(f'unknown s2_trc_region_mode: {region_mode!r}')

        _cs = int(getattr(self.config, 's2_blockv1_central_size', 0) or 0)
        if _cs > 0 and _cs < base.shape[-1]:
            H, W = base.shape[-2], base.shape[-1]
            y0, x0 = (H - _cs) // 2, (W - _cs) // 2
            win = torch.zeros_like(base)
            win[..., y0:y0 + _cs, x0:x0 + _cs] = 1.0
        else:
            win = torch.ones_like(base)

        omega = base * win
        omega_bar = (1.0 - base) * win
        y_res = res.clamp(0.0, 1.0)
        lam0 = float(getattr(self.config, 's2_trc_lambda0', 0.2))
        zero = torch.zeros((), device=dev, dtype=dt)
        n_pos = float(omega.sum())
        n_zero = float(omega_bar.sum())
        l_pos = (((y_direct - gt_center_2d).abs() * omega).sum() / max(n_pos, 1.0)
                 if n_pos > 0 else zero)
        l_zero = (((y_direct - y_res).abs() * omega_bar).sum() / max(n_zero, 1.0)
                  if n_zero > 0 else zero)
        total = l_pos + lam0 * l_zero
        self._bv1_last_L_TRC = total
        self._bv1_last_L_direct = total
        with torch.no_grad():
            self._bv1_last_parts = dict(
                L_target=float(l_pos.detach()),
                L_zero=float(l_zero.detach()),
                lambda0=lam0,
                n_OmegaT=int(n_pos),
                n_Omega_bar_T=int(n_zero),
                mode='direct_l1',
                region_mode=region_mode,
            )
        return total


    def temporal_backbone_sha256(self):

        rn = self.model.restoration_network
        pre = tuple(f'{g}.' for g in BACKBONE_GROUPS)
        h = hashlib.sha256()
        for n, p in sorted(rn.named_parameters()):
            if n.startswith(pre):
                h.update(n.encode()); h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def freeze_temporal_backbone(self):

        rn = self.model.restoration_network
        pre = tuple(f'{g}.' for g in BACKBONE_GROUPS)
        n_fr = n_keep = 0
        for n, p in rn.named_parameters():
            if n.startswith(pre):
                p.requires_grad_(False); n_fr += 1
            elif n.startswith(f'{HEAD_GROUP}.'):
                p.requires_grad_(True); n_keep += 1
        chk = self.temporal_backbone_sha256()
        print(f'[*] 永久冻结 temporal backbone：{n_fr} 张量 → requires_grad=False；'
              f'trc_head {n_keep} 张量保持可训练')
        print(f'    backbone SHA256 = {chk}')
        return dict(frozen_tensors=n_fr, head_tensors=n_keep, backbone_sha256=chk)

    def rebuild_optimizer_head_only(self, lr):

        rn = self.model.restoration_network
        params = [p for n, p in rn.named_parameters()
                  if n.startswith(f'{HEAD_GROUP}.') and p.requires_grad]
        old_lr = [g['lr'] for g in self.optimizer_R.param_groups]
        self.optimizer_R = torch.optim.Adam(params, lr=lr)
        self.scheduler_R = torch.optim.lr_scheduler.LambdaLR(self.optimizer_R,
                                                             lr_lambda=lambda e: 1.0)
        print(f'[*] 重建 optimizer_R（head-only）：{len(params)} 个张量，'
              f'LR {old_lr[0]:.2e} -> {lr:.2e}（scheduler 恒定 1.0）')
        return len(params)

    def head_grad_report(self):

        rn = self.model.restoration_network
        rep = {}
        for g in TRCM_TRAINABLE_TOP:
            gs = [p.grad for n, p in rn.named_parameters() if n.startswith(f'{g}.')]
            none = sum(1 for x in gs if x is None)
            with_g = [x for x in gs if x is not None]
            rep[g] = dict(n_tensors=len(gs), grad_none=none,
                          grad_abs_mean=float(np.mean([float(x.abs().mean()) for x in with_g]))
                          if with_g else 0.0,
                          grad_norm=float(np.sqrt(sum(float((x ** 2).sum()) for x in with_g)))
                          if with_g else 0.0)
        return rep

    # ══════════════════════════ Validate ══════════════════════════
    def validate(self, dataloader, val_log, epoch):
        self.model.eval()
        acc = {r: dict(se_res=0.0, se_blk=0.0, ae_res=0.0, ae_blk=0.0, n=0, gpos=0)
               for r in REGIONS}
        tail = {r: dict(e_blk=[], g=[]) for r in ('block_interior', 'depth_ge6')}
        dt_acc = {n: [] for n, _, _ in DEPTH_STRATA}
        pair_dt, pair_tg = [], []
        gate = dict(n_pred=0, n_gt=0, tp=0, fp=0, fn=0)
        fpv = dict(n=0, d2=0.0, ae_res=0.0, ae_blk=0.0, se_res=0.0, se_blk=0.0, e_blk=[])
        trc_sum, trc_cnt = 0.0, 0
        start = time.time()

        with torch.no_grad():
            for batch in dataloader:
                lr_blur_seq, hr_sharp_seq = batch[0], batch[1]
                train_mask = batch[3] if len(batch) > 3 else None
                mask_available = batch[4] if len(batch) > 4 else None
                lr_blur_seq = lr_blur_seq.cuda(non_blocking=True)
                hr_sharp_seq = hr_sharp_seq.cuda(non_blocking=True)
                if train_mask is not None:
                    train_mask = train_mask.cuda(non_blocking=True)
                if mask_available is not None:
                    mask_available = mask_available.cuda(non_blocking=True)
                t = hr_sharp_seq.shape[2]
                val_mask_2d = train_mask.float() if train_mask is not None else None
                _, M_tr = self._resolve_gt_blind_mask(val_mask_2d, mask_available,
                                                      lr_blur_seq, hr_sharp_seq, t)

                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=False):
                    self.model(lr_blur_seq, hr_sharp_seq, detect_mode=self.config.detect_mode)
                    o = self.model.blockv1_outputs()

                gt = hr_sharp_seq[:, :, t // 2, :, :].float()
                d_t = o['delta_T']

                gtn = gt[0, 0].detach().cpu().numpy()
                resn = o['R_raw'][0, 0].detach().cpu().numpy()
                resen = o['Y_Res'][0, 0].detach().cpu().numpy()
                blkn = o['Y_Block'][0, 0].detach().cpu().numpy()
                dtn = d_t[0, 0].detach().cpu().numpy()
                mtrn = (M_tr[0, 0] > 0.5).detach().cpu().numpy()
                mpredn = o['M_block_pred'][0, 0].detach().cpu().numpy() > 0.5
                gate_gt, depth = _np_block_gate(mtrn[None].astype(np.float32))
                gate_gt = gate_gt[0]; depth = depth[0]

                reg = dict(all_blind=mtrn, block_interior=gate_gt,
                           block_boundary=mtrn & (~gate_gt), nonblind=~mtrn)
                for nm, lo_, hi_ in DEPTH_STRATA:
                    reg[nm] = mtrn & (depth >= lo_) & (depth < hi_)
                reg['full'] = np.ones_like(mtrn, bool)

                e_res = np.abs(resen - gtn) * 255.0
                e_blk = np.abs(blkn - gtn) * 255.0
                for r, m in reg.items():
                    n = int(m.sum())
                    if n == 0:
                        continue
                    a = acc[r]
                    a['se_res'] += float((e_res[m] ** 2).sum())
                    a['se_blk'] += float((e_blk[m] ** 2).sum())
                    a['ae_res'] += float(e_res[m].sum()); a['ae_blk'] += float(e_blk[m].sum())
                    a['n'] += n
                    a['gpos'] += int((e_res[m] - e_blk[m] > 0).sum())
                for r in tail:
                    if reg[r].sum() > 0:
                        tail[r]['e_blk'].append(e_blk[reg[r]])
                        tail[r]['g'].append(e_res[reg[r]] - e_blk[reg[r]])
                for nm, _, _ in DEPTH_STRATA:
                    if reg[nm].sum() > 0:
                        dt_acc[nm].append(dtn[reg[nm]].astype(np.float32))

                mi = reg['block_interior']
                if mi.sum() > 0:
                    pair_dt.append(dtn[mi].astype(np.float32))
                    pair_tg.append((gtn - resn)[mi].astype(np.float32))

                gate['n_pred'] += int(mpredn.sum()); gate['n_gt'] += int(gate_gt.sum())
                gate['tp'] += int((mpredn & gate_gt).sum())
                gate['fp'] += int((mpredn & (~gate_gt)).sum())
                gate['fn'] += int(((~mpredn) & gate_gt).sum())

                mfp = mpredn & (~gate_gt)
                if mfp.sum() > 0:
                    fpv['n'] += int(mfp.sum())
                    fpv['d2'] += float((dtn[mfp] ** 2).sum())
                    fpv['ae_res'] += float(e_res[mfp].sum())
                    fpv['ae_blk'] += float(e_blk[mfp].sum())
                    fpv['se_res'] += float((e_res[mfp] ** 2).sum())
                    fpv['se_blk'] += float((e_blk[mfp] ** 2).sum())
                    fpv['e_blk'].append(e_blk[mfp])

                parts = self._trc_residual_loss(o['delta_T'], o['R_raw'], gt, M_tr,
                                                M_tr.sum().clamp_min(1.0),
                                                (1.0 - M_tr).sum().clamp_min(1.0))
                trc_sum += float(parts); trc_cnt += 1

        def _psnr(se, n):
            return 10.0 * np.log10(255.0 ** 2 / max(se / max(n, 1), 1e-12))

        rows, out = [], {}
        for r in REGIONS:
            a = acc[r]
            if a['n'] == 0:
                continue
            p_res, p_blk = _psnr(a['se_res'], a['n']), _psnr(a['se_blk'], a['n'])
            out[r] = dict(n=a['n'], psnr_res=p_res, psnr_blk=p_blk, d_psnr=p_blk - p_res,
                          mae_res=a['ae_res'] / a['n'], mae_blk=a['ae_blk'] / a['n'],
                          p_g_pos=a['gpos'] / a['n'])
            rows.append((r, a['n'], p_res, p_blk, p_blk - p_res,
                         a['ae_res'] / a['n'], a['ae_blk'] / a['n'], a['gpos'] / a['n']))
        for r in tail:
            if tail[r]['e_blk']:
                eb = np.concatenate(tail[r]['e_blk']); gg = np.concatenate(tail[r]['g'])
                k = max(1, int(round(len(eb) * 0.01)))
                out[r].update(worst1pct_abs_e=float(np.sort(eb)[-k:].mean()),
                              worst1pct_G=float(np.sort(gg)[:k].mean()),
                              max_abs_e=float(eb.max()), n_px=int(eb.size))

        dts = {}
        for nm, _, _ in DEPTH_STRATA:
            v = np.concatenate(dt_acc[nm]) if dt_acc[nm] else np.array([], np.float32)
            dts[nm] = dict(n=int(v.size), mean=float(v.mean()) if v.size else 0.0,
                           std=float(v.std()) if v.size else 0.0,
                           rms=float(np.sqrt((v ** 2).mean())) if v.size else 0.0,
                           abs_mean=float(np.abs(v).mean()) if v.size else 0.0)
        _all = [a for nm, _, _ in DEPTH_STRATA for a in dt_acc[nm]]
        va = np.concatenate(_all) if _all else np.array([], np.float32)
        dts['block_interior_all'] = dict(
            n=int(va.size), mean=float(va.mean()) if va.size else 0.0,
            std=float(va.std()) if va.size else 0.0,
            rms=float(np.sqrt((va ** 2).mean())) if va.size else 0.0,
            abs_mean=float(np.abs(va).mean()) if va.size else 0.0)

        dtv = np.concatenate(pair_dt) if pair_dt else np.array([], np.float32)
        tgv = np.concatenate(pair_tg) if pair_tg else np.array([], np.float32)
        struct = dict(n=int(dtv.size),
                      dT_std=float(dtv.std()) if dtv.size else 0.0,
                      dT_rms=float(np.sqrt((dtv ** 2).mean())) if dtv.size else 0.0,
                      target_mean=float(tgv.mean()) if tgv.size else 0.0,
                      target_std=float(tgv.std()) if tgv.size else 0.0,
                      std_ratio=(float(dtv.std() / tgv.std())
                                 if dtv.size and tgv.std() > 0 else 0.0),
                      pearson=_pearson(dtv.astype(np.float64), tgv.astype(np.float64)),
                      spearman=_spearman(dtv, tgv),
                      residual_mse=float(((dtv - tgv) ** 2).mean()) if dtv.size else 0.0)


        d2s = {}
        for nm, _, _ in DEPTH_STRATA:
            if dt_acc[nm]:
                v = np.concatenate(dt_acc[nm])
                d2s[nm] = dict(n=int(v.size), mean=float(v.mean()), std=float(v.std()),
                               rms=float(np.sqrt((v ** 2).mean())),
                               abs_mean=float(np.abs(v).mean()))
            else:
                d2s[nm] = dict(n=0, mean=0.0, std=0.0, rms=0.0, abs_mean=0.0)

        fs = None
        if fpv['n'] > 0:
            eb = np.concatenate(fpv['e_blk'])
            k = max(1, int(round(eb.size * 0.01)))
            fs = dict(n_FP=fpv['n'], dT_rms=float(np.sqrt(fpv['d2'] / max(fpv['n'], 1))),
                      res_mae=fpv['ae_res'] / fpv['n'], blk_mae=fpv['ae_blk'] / fpv['n'],
                      res_rmse=float(np.sqrt(fpv['se_res'] / max(fpv['n'], 1))),
                      blk_rmse=float(np.sqrt(fpv['se_blk'] / max(fpv['n'], 1))),
                      med_abs_e=float(np.median(eb)), p90=float(np.percentile(eb, 90)),
                      p99=float(np.percentile(eb, 99)),
                      worst1pct=float(np.sort(eb)[-k:].mean()),
                      d_psnr=_psnr(fpv['se_blk'], fpv['n']) - _psnr(fpv['se_res'], fpv['n']))

        gc = dict(n_pred=gate['n_pred'], n_gt=gate['n_gt'], TP=gate['tp'],
                  FP=gate['fp'], FN=gate['fn'],
                  precision=gate['tp'] / max(gate['tp'] + gate['fp'], 1),
                  recall=gate['tp'] / max(gate['tp'] + gate['fn'], 1),
                  IoU=gate['tp'] / max(gate['tp'] + gate['fp'] + gate['fn'], 1),
                  FP_ratio_pred=gate['fp'] / max(gate['n_pred'], 1))
        val_trc = trc_sum / max(trc_cnt, 1)

        L = [f'\n[Block-v1] Epoch {epoch + 1}  val_L_TRC = {val_trc:.6f}  ({time.time()-start:.1f}s)',
             '  region                     n        PSNR_Res   PSNR_Blk     dPSNR'
             '     MAE_Res    MAE_Blk   P(G>0)']
        for (r, n, pr, pb, d, mr, mb, gp) in rows:
            L.append(f'  {r:<22}{n:>9}   {pr:>9.3f}  {pb:>9.3f}  {d:>+9.4f}'
                     f'  {mr:>9.3f}  {mb:>9.3f}   {gp:.4f}')
        for r in tail:
            if r in out and 'worst1pct_abs_e' in out[r]:
                L.append(f'  [tail] {r}: worst-1%|e|={out[r]["worst1pct_abs_e"]:.3f} '
                         f'worst-1%G={out[r]["worst1pct_G"]:.3f} max|e|={out[r]["max_abs_e"]:.3f}')
        L.append('  Δ_T (block interior):')
        for k in ('block_interior_all', 'depth_2_4', 'depth_4_6', 'depth_ge6'):
            d = dts[k]
            L.append(f'      {k:<20} n={d["n"]:>7} mean={d["mean"]:+.5f} std={d["std"]:.5f} '
                     f'RMS={d["rms"]:.5f} |Δ_T|={d["abs_mean"]:.5f}')
        L.append(f'  [struct] Δ* mean={struct["target_mean"]:+.5f} std={struct["target_std"]:.5f}'
                 f' | Δ_T std={struct["dT_std"]:.5f} | std_ratio={struct["std_ratio"]:.4f}'
                 f' | Pearson={struct["pearson"]:+.4f} Spearman={struct["spearman"]:+.4f}'
                 f' | resMSE={struct["residual_mse"]:.6f}')
        L.append(f'  [gate] |M_pred|={gc["n_pred"]} |M_GT|={gc["n_gt"]} TP={gc["TP"]} '
                 f'FP={gc["FP"]} FN={gc["FN"]} | P={gc["precision"]:.4f} R={gc["recall"]:.4f} '
                 f'IoU={gc["IoU"]:.4f} FP_ratio_pred={gc["FP_ratio_pred"]:.4f}')
        if fs:
            L.append(f'  [deploy-safety/FP] n={fs["n_FP"]} Δ_T_rms={fs["dT_rms"]:.5f} '
                     f'Res MAE/RMSE={fs["res_mae"]:.3f}/{fs["res_rmse"]:.3f} '
                     f'Blk MAE/RMSE={fs["blk_mae"]:.3f}/{fs["blk_rmse"]:.3f} '
                     f'med|e|={fs["med_abs_e"]:.3f} p90={fs["p90"]:.3f} p99={fs["p99"]:.3f} '
                     f'worst1%={fs["worst1pct"]:.3f} ΔPSNR={fs["d_psnr"]:+.4f}')
        val_log.write('\n'.join(L) + '\n')
        _fl = getattr(val_log, 'flush', None)
        if callable(_fl):
            _fl()

        prev = getattr(self, 'best_blockv1_trc', float('inf'))
        tolerance = 0.0 if getattr(self.config, 'ipt_experiment_id', '') == 'exp07_trcm_full' else 1e-9
        if val_trc < prev - tolerance:
            self.best_blockv1_trc = val_trc
            self.best_blockv1_trc_epoch = epoch
            try:
                self.save_best_model_tagged(epoch, 'blockv1_trc')
                print(f'[*] New Best val L_TRC saved at Epoch {epoch + 1} | L_TRC = {val_trc:.6f}')
            except Exception as e:                                       # pragma: no cover
                if hasattr(self, 'ipt_losses'):
                    raise
                print(f'[!] model_best_blockv1_trc.pt 保存失败（忽略）: {e}')

        self._bv1_val = dict(val_trc=val_trc, regions=out, dT=dts, dT_strata=d2s,
                             struct=struct, deploy=fs, gate=gc,
                             loss_name=('val_L_direct'
                                        if getattr(self.config, 'reconstruction_mode', 'residual') == 'direct'
                                        else 'val_L_TRC'),
                             backbone_sha256=self.temporal_backbone_sha256())
        try:
            with open(os.path.join(self.config.save_dir, f'bv1_val_e{epoch + 1:04d}.json'),
                      'w', encoding='utf-8') as f:
                json.dump(self._bv1_val, f, ensure_ascii=False, indent=2)
        except Exception as e:                                           # pragma: no cover
            print(f'[!] val json 落盘失败（忽略）: {e}')

        return {
            'val_psnr': out.get('full', {}).get('psnr_blk', 0.0),
            'blind_l1': out.get('all_blind', {}).get('mae_blk'),
            'blind_psnr': out.get('all_blind', {}).get('psnr_blk'),
            'res_psnr': out.get('full', {}).get('psnr_res'),
            'res_blind_psnr': out.get('all_blind', {}).get('psnr_res'),
            'mgdf_blind_psnr': None,
            'blockv1_val_trc': val_trc,
            'blockv1_val_loss_name': self._bv1_val['loss_name'],
            'blockv1_regions': out,
        }
