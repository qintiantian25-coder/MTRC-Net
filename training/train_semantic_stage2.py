import os
import time
import csv
from contextlib import nullcontext
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import re
from common.utils import Train_Report, TestReport, SaveManager
from models.model import load_state_compat
from training.train import Trainer


def _cand_psnr(a, b, m=None):
    d = (a - b) ** 2
    if m is None:
        mse = float(d.mean())
    else:
        mse = float((d * m).sum() / m.sum().clamp_min(1.0))
    return float('inf') if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


class Trainer_SemanticStage2(Trainer):


    #


    #


    #

    #   Res-owned   : feature_extractor / MMAR_blocks / f_conv1 / d_conv /
    #                 res_conv1 / res_conv2 / upsample / a_conv
    #   MGDF-owned  : mgdf_feature_extractor / mgdf_MMAR_blocks / mgdf_f_conv1 /
    #                 mgdf_d_conv / r_conv / f_conv2 / f_conv3
    #   blind+fusion: blind_res_conv1 / blind_res_conv2 / blind_gate_conv /
    #                 base_alpha_param / base_beta_param / blind_res_scale_param

    SEMANTIC_MGDF_TOP = ('mgdf_feature_extractor', 'mgdf_MMAR_blocks', 'mgdf_f_conv1',
                         'mgdf_d_conv', 'r_conv', 'f_conv2', 'f_conv3')
    SEMANTIC_BLIND_FUSION_TOP = ('blind_res_conv1', 'blind_res_conv2', 'blind_gate_conv',
                                 'base_alpha_param', 'base_beta_param',
                                 'blind_res_scale_param')

    def _semantic_r_param_groups(self):


        rnet = self.model.restoration_network
        b = {'res': [], 'mgdf': [], 'blind': [], 'detect': []}
        for name, p in rnet.named_parameters():
            if not p.requires_grad:
                continue
            top = name.split('.')[0]
            if top == 'detect_net':
                b['detect'].append(p)
            elif top in self.SEMANTIC_MGDF_TOP:
                b['mgdf'].append(p)
            elif top in self.SEMANTIC_BLIND_FUSION_TOP:
                b['blind'].append(p)
            else:
                b['res'].append(p)
        return b

    def _clip_gradients(self):


        if self.grad_clip_norm <= 0:
            return
        nn.utils.clip_grad_norm_(self.model.degradation_learning_network.parameters(),
                                 self.grad_clip_norm)
        if self.config.stage == 2:
            b = self._semantic_r_param_groups()

            nn.utils.clip_grad_norm_(b['mgdf'], self.grad_clip_norm)
            nn.utils.clip_grad_norm_(b['blind'], self.grad_clip_norm)
            nn.utils.clip_grad_norm_(b['res'], self.grad_clip_norm)
            nn.utils.clip_grad_norm_(b['detect'], self.grad_clip_norm)


    CAND_BEST_TAGS = ('res_psnr', 'res_blindpsnr', 'mgdf_blindpsnr')

    def __init__(self, config, model):
        super().__init__(config, model)


        self.best_res_psnr = float('-inf')
        self.best_res_blind_psnr = float('-inf')
        self.best_mgdf_blind_psnr = float('-inf')

    def _build_checkpoint_dict(self, epoch):

        d = super()._build_checkpoint_dict(epoch)
        d['best_res_psnr'] = float(self.best_res_psnr)
        d['best_res_blind_psnr'] = float(self.best_res_blind_psnr)
        d['best_mgdf_blind_psnr'] = float(self.best_mgdf_blind_psnr)
        return d

    def load_checkpoint(self, path=None, mode='resume'):


        last_epoch = super().load_checkpoint(path, mode=mode)
        if mode != 'finetune' and last_epoch >= 0 and path and os.path.exists(path):
            try:
                ck = torch.load(path, map_location='cpu', weights_only=False)
                for attr in ('best_res_psnr', 'best_res_blind_psnr', 'best_mgdf_blind_psnr'):
                    if attr in ck:
                        setattr(self, attr, float(ck[attr]))
                print(f'[*] raw Candidate best 已继承: '
                      f'res_psnr={self.best_res_psnr:.4f} '
                      f'res_blindpsnr={self.best_res_blind_psnr:.4f} '
                      f'mgdf_blindpsnr={self.best_mgdf_blind_psnr:.4f}')
            except Exception as e:                                      # noqa: BLE001

                print(f'[!] raw Candidate best 补读失败（保持初值，继续）: '
                      f'{type(e).__name__}: {e}')
        return last_epoch

    # ------------------------------------------------------------------ MGDF-v2
    def _mgdf_scale_calib_loss(self, quant, nb_mask, hr_sharp_seq, blind_mask_2d,
                               return_domain=False):


        from einops import rearrange

        from models.model import backwarp, backwarp_valid_mask

        eps = 1.0 / 255.0
        K = int(getattr(self.config, 's2_scale_calib_pool', 9))
        K = K if K % 2 == 1 else K + 1
        vmin = float(getattr(self.config, 's2_scale_calib_vmin', 0.999))
        s_lo, s_hi = 0.05, 20.0

        rnet = self.model.restoration_network
        bw = rnet.bwarp
        fx = quant['fx'].float()                           # [B,5,T,H,W]
        x_raw = quant['x_raw'].float()
        s_final = quant['s_final'].float()                 # [B,1,T,H,W]
        T = fx.shape[2]
        center = T // 2

        flow = fx[:, :2]                                   # [B,2,T,H,W]
        nb = nb_mask.cuda(non_blocking=True).float()       # [B,T,H,W]
        nb_inv = (1.0 - nb).unsqueeze(1)


        val = backwarp(rearrange(nb_inv, 'b c t h w -> (b t) c h w'),
                       rearrange(flow, 'b c t h w -> (b t) c h w'),
                       bw.objBackwarpcache)
        val = rearrange(val, '(b t) c h w -> b c t h w', t=T)
        inb = backwarp_valid_mask(rearrange(flow, 'b c t h w -> (b t) c h w'))
        inb = rearrange(inb, '(b t) c h w -> b c t h w', t=T)
        V = (val * inb).clamp(0.0, 1.0)                    # [B,1,T,H,W]

        gt_c = hr_sharp_seq[:, :, center:center + 1, :, :]         # [B,1,1,H,W]
        gt_e = gt_c.expand(-1, -1, T, -1, -1)                      # [B,1,T,H,W]
        pad = K // 2


        def _pool(v):
            return rearrange(F.avg_pool2d(rearrange(v, 'b c t h w -> (b t) c h w'),
                                          K, 1, pad),
                             '(b t) c h w -> b c t h w', t=T) * float(K * K)

        def _masked_sum(v):
            return _pool(v * V)

        Vsum = _pool(V)
        A_t = _masked_sum(x_raw) / (Vsum + eps)
        G_t = _masked_sum(gt_e) / (Vsum + eps)
        s_star = torch.clamp(G_t / (A_t + eps), s_lo, s_hi).detach()

        dom = (blind_mask_2d.unsqueeze(2) > 0.5) & (V >= vmin)
        dom[:, :, center] = False
        domf = dom.float()
        diff = (s_final - s_star).abs() * domf

        loss = diff.sum() / domf.sum().clamp_min(1.0)
        if return_domain:


            return loss, int(domf.sum().item()), int((blind_mask_2d > 0.5).sum().item())
        return loss

    def _trc_residual_loss(self, delta_T, res, gt_center_2d, blind_mask_2d,
                           blind_pixels, non_blind_pixels):


        tgt = ((gt_center_2d - res).detach()) * blind_mask_2d
        nb = 1.0 - blind_mask_2d


        sl = lambda a, b: torch.nn.functional.smooth_l1_loss(a, b, reduction='sum', beta=1.0 / 255.0)
        l_blind = (sl(delta_T * blind_mask_2d, tgt) / blind_pixels
                   if float(blind_mask_2d.sum()) > 0 else torch.zeros((), device=delta_T.device))
        l_non = (sl(delta_T * nb, torch.zeros_like(delta_T)) / non_blind_pixels
                 if float(nb.sum()) > 0 else torch.zeros((), device=delta_T.device))


        w_b = float(getattr(self.config, 's2_trc_blind_weight', 5.0))
        w_n = float(getattr(self.config, 's2_trc_nonblind_weight', 1.0))
        return (w_b * l_blind + w_n * l_non) / max(w_b + w_n, 1e-12)

    def train(self, dataloader, train_log, global_step):
        self.model.train()


        if getattr(self, 'freeze_iman', False):
            self.model.degradation_learning_network.eval()
        if getattr(self, 'freeze_detector', False):
            self.model.restoration_network.detect_net.eval()
        if self.deg_offset_freeze_base:


            self.model.degradation_learning_network.eval()
            self.model.degradation_learning_network.deg_offset_head.train()
        report = Train_Report()
        start = time.time()
        s2_detect_sum = 0.0
        s2_blindl1_sum = 0.0
        s2_blindres_sum = 0.0
        s2_boundary_sum = 0.0
        s2_loss_cnt = 0

        s2_res_self_sum = 0.0
        s2_mgdf_blind_sum = 0.0
        s2_mgdf_blind_w_sum = 0.0      # weighted（× s2_mgdf_blind_loss_weight）
        s2_scale_calib_sum = 0.0


        s2_trc_sum = 0.0
        s2_scale_calib_w_sum = 0.0     # MGDF-v2 L_scale（× s2_scale_calib_loss_weight）
        s2_lr_warp_sum = 0.0
        s2_R_TA_sum = 0.0


        s2_blindl1_res_sum = 0.0
        s2_boundary_res_sum = 0.0

        for idx, batch in enumerate(dataloader):
            lr_blur_seq, hr_sharp_seq, lr_sharp_seq = batch[0], batch[1], batch[2]
            train_mask = batch[3] if len(batch) > 3 else None
            mask_available = batch[4] if len(batch) > 4 else None
            lr_blur_seq = lr_blur_seq.cuda(non_blocking=True)
            hr_sharp_seq = hr_sharp_seq.cuda(non_blocking=True)
            lr_sharp_seq = lr_sharp_seq.cuda(non_blocking=True)
            train_mask_2d = None
            if train_mask is not None:
                train_mask = train_mask.cuda(non_blocking=True)
                train_mask_2d = train_mask.float()
            if mask_available is not None:
                mask_available = mask_available.cuda(non_blocking=True)
            batch_size, _, t, _, _ = lr_blur_seq.shape


            blind_mask = None
            if self.config.stage == 2:
                blind_mask, _ = self._resolve_gt_blind_mask(train_mask_2d, mask_available, lr_blur_seq,
                                                            hr_sharp_seq, t)

            amp_enabled = self.use_amp and self.force_fp32_steps <= 0
            amp_ctx = torch.amp.autocast('cuda', dtype=self.amp_dtype) if amp_enabled else nullcontext()

            with amp_ctx:
                result_dict = self.model(lr_blur_seq, hr_sharp_seq, blind_mask=blind_mask)

                if not self._is_finite_result(result_dict):
                    if amp_enabled:
                        self.force_fp32_steps = max(self.force_fp32_steps, self.amp_recovery_steps)
                    self.optimizer_D.zero_grad(set_to_none=True)
                    if self.config.stage == 2:
                        self.optimizer_R.zero_grad(set_to_none=True)
                        self.optimizer_detect.zero_grad(set_to_none=True)
                    self._handle_overflow(train_log, global_step, 'non_finite_model_output')
                    global_step += 1
                    continue

                if self.force_fp32_steps > 0:
                    self.force_fp32_steps -= 1

                if self.config.stage == 1:
                    recon_loss = self.smart_recon_loss(result_dict['recon'], lr_blur_seq[:, :, t // 2, :, :])
                    center_hr = hr_sharp_seq[:, :, t // 2:t // 2 + 1, :, :]
                    hr_target = center_hr.expand(-1, -1, t, -1, -1)


                    hr_warping_loss = self.config.hr_warping_loss_weight * self._hr_warping_split_loss(
                        result_dict['hr_warp_motion'], hr_target, train_mask_2d, mask_available,
                        lr_blur_seq, hr_sharp_seq, t, result_dict['hr_warp_valid'])

                    D_TA_loss = self.config.D_TA_loss_weight * self.criterion(result_dict['F_sharp_D'].float(),
                                                                              lr_sharp_seq.float())


                    offset_nonblind_loss = torch.tensor(0.0, device=lr_blur_seq.device)
                    if (self.config.stage == 1
                            and self.stage1_deg_offset_enabled
                            and float(getattr(self.config, 'stage1_deg_offset_nonblind_weight', 0.0)) > 0):

                        _, offset_blind_mask = self._resolve_gt_blind_mask(
                            train_mask_2d, mask_available, lr_blur_seq, hr_sharp_seq, t)
                        nonblind = 1.0 - offset_blind_mask.float()
                        delta = result_dict['deg_offset'].float()
                        offset_nonblind_raw = (delta.abs() * nonblind).sum() / nonblind.sum().clamp_min(1.0)
                        offset_nonblind_loss = (
                            float(getattr(self.config, 'stage1_deg_offset_nonblind_weight', 0.0))
                            * offset_nonblind_raw)


                    total_loss = (float(getattr(self.config, 'stage1_recon_loss_weight', 1.0)) * recon_loss
                                  + hr_warping_loss + D_TA_loss + offset_nonblind_loss)
                    self.optimizer_D.zero_grad(set_to_none=True)

                elif self.config.stage == 2:
                    center_hr_2d = hr_sharp_seq[:, :, t // 2, :, :]
                    center_out = result_dict['output']


                    blind_mask_2d = blind_mask[:, :, 0, :, :].float()
                    blind_pixels = blind_mask_2d.sum().clamp_min(1.0)
                    non_blind_mask_2d = 1.0 - blind_mask_2d
                    non_blind_pixels = non_blind_mask_2d.sum().clamp_min(1.0)


                    restoration_loss = (torch.abs(center_out - center_hr_2d) * non_blind_mask_2d).sum() / non_blind_pixels

                    restoration_weight = float(getattr(self.config, 'restoration_loss_weight', 1.0))


                    rest_net = self.model.restoration_network
                    has_blind_res_branch = bool(getattr(rest_net, 'has_blind_res_branch', True))
                    has_detect_branch = bool(getattr(rest_net, 'has_detect_branch', True))

                    has_fdf_branch = bool(getattr(rest_net, 'has_fdf_branch', True))


                    blind_res_loss = torch.tensor(0.0, device=center_out.device)
                    if has_blind_res_branch:
                        with torch.no_grad():
                            target_res = center_hr_2d - result_dict['base_fill']
                        masked_res_abs = torch.abs(result_dict['blind_res'] - target_res) * blind_mask_2d
                        blind_res_loss = masked_res_abs.sum() / blind_pixels


                    recon_loss = torch.zeros((), device=center_out.device)
                    if not self.freeze_iman:


                        recon_loss = (self.config.BDNet_weight
                                      * float(getattr(self.config, 'stage2_recon_loss_weight', 1.0))
                                      * self.smart_recon_loss(
                                          result_dict['recon'], lr_blur_seq[:, :, t // 2, :, :]
                                      ))


                    blind_l1 = (torch.abs(center_out - center_hr_2d) * blind_mask_2d).sum() / blind_pixels
                    blind_restore_weight = float(self.config.blind_restore_loss_weight)
                    blind_restore_loss = blind_restore_weight * blind_l1


                    lr_warping_loss = torch.tensor(0.0, device=center_out.device)
                    if has_fdf_branch:
                        center_lr = lr_blur_seq[:, :, t // 2:t // 2 + 1, :, :]
                        non_blind_mask = 1.0 - blind_mask
                        target_lr = center_lr.expand(-1, -1, t, -1, -1)
                        non_blind_mask_t = non_blind_mask.expand(-1, -1, t, -1, -1)
                        valid_non_blind = non_blind_mask_t.sum().clamp_min(1.0)
                        masked_l1 = (torch.abs(result_dict['lr_warp'].float() - target_lr.float()) * non_blind_mask_t.float()).sum() / valid_non_blind
                        lr_warping_loss = self.config.lr_warping_loss_weight * masked_l1

                    hr_target = hr_sharp_seq[:, :, t // 2:t // 2 + 1, :, :].expand(-1, -1, t, -1, -1)
                    hr_warping_loss = torch.zeros((), device=center_out.device)
                    if not self.freeze_iman:
                        hr_warping_loss = self.config.BDNet_weight * self.config.hr_warping_loss_weight * self.criterion(
                            result_dict['hr_warp'].float(), hr_target.float()
                        )


                    R_TA_loss = self.config.R_TA_loss_weight * self.criterion(result_dict['F_sharp_R'].float(), lr_sharp_seq.float())
                    D_TA_loss = torch.zeros((), device=center_out.device)
                    if not self.freeze_iman:
                        D_TA_loss = self.config.BDNet_weight * self.config.D_TA_loss_weight * self.criterion(
                            result_dict['F_sharp_D'].float(), lr_sharp_seq.float()
                        )

                    blind_res_loss_weight = float(self.config.blind_res_loss_weight)


                    # boundary_mask = dilated − eroded（erosion = 1 − max_pool2d(1 − mask)），

                    bd_kernel = int(getattr(self.config, 'boundary_dilate', 3))
                    if bd_kernel % 2 == 0:
                        bd_kernel = bd_kernel + 1
                    pad = bd_kernel // 2
                    with torch.no_grad():
                        m = blind_mask_2d.float()
                        dilated = F.max_pool2d(m, kernel_size=bd_kernel, stride=1, padding=pad)
                        eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=bd_kernel, stride=1, padding=pad)
                        boundary_mask = (dilated - eroded).clamp(0.0, 1.0)
                    boundary_pixels = boundary_mask.sum().clamp_min(1.0)


                    boundary_loss_weight = float(getattr(self.config, 'blind_boundary_loss_weight', 1.0))
                    boundary_loss = (torch.abs(center_out - center_hr_2d) * boundary_mask).sum() / boundary_pixels


                    blind_gate = result_dict.get('blind_gate', None)
                    gate_tv_loss = torch.tensor(0.0, device=center_out.device)
                    gate_sparsity_loss = torch.tensor(0.0, device=center_out.device)
                    if blind_gate is not None:
                        # blind_gate shape: [B, 1, H, W]
                        g = blind_gate
                        # Total variation (TV) loss on gate
                        tv_x = torch.abs(g[:, :, :, :-1] - g[:, :, :, 1:]).mean() if g.shape[-1] > 1 else torch.tensor(0.0, device=g.device)
                        tv_y = torch.abs(g[:, :, :-1, :] - g[:, :, 1:, :]).mean() if g.shape[-2] > 1 else torch.tensor(0.0, device=g.device)
                        gate_tv_loss = (tv_x + tv_y)
                        # sparsity: average gate magnitude inside blind mask (encourage not always 1)
                        gate_sparsity_weight_cfg = float(getattr(self.config, 'blind_gate_sparsity_weight', 0.0))
                        if gate_sparsity_weight_cfg > 0:
                            gate_masked = (g * blind_mask_2d).sum() / blind_pixels
                            gate_sparsity_loss = gate_masked

                    gate_tv_weight = float(getattr(self.config, 'blind_gate_tv_weight', 0.01))


                    blind_detect_val = result_dict.get('blind_detect', None)
                    detect_loss = torch.tensor(0.0, device=center_out.device)
                    detect_loss_weight = float(getattr(self.config, 'detect_loss_weight', 0.5))

                    det_mask = blind_mask_2d


                    if has_detect_branch and not self.freeze_detector \
                            and blind_detect_val is not None and det_mask is not None:
                        tm = det_mask.reshape_as(blind_detect_val)
                        det_blind_pix = tm.sum().clamp_min(1.0)
                        det_nonbl = 1.0 - tm
                        det_nonbl_pix = det_nonbl.sum().clamp_min(1.0)
                        with torch.amp.autocast('cuda', enabled=False):
                            det_pred = blind_detect_val.float().clamp(1e-6, 1 - 1e-6)
                            bce = F.binary_cross_entropy(det_pred, tm.float(), reduction='none')
                        detect_loss = 0.5 * (bce * tm).sum() / det_blind_pix + \
                                      0.5 * (bce * det_nonbl).sum() / det_nonbl_pix


                    _sem_legacy_blind_l1 = blind_l1
                    _sem_legacy_boundary_loss = boundary_loss
                    _center_res = result_dict['res']
                    restoration_loss = (
                        torch.abs(_center_res - center_hr_2d) * non_blind_mask_2d
                    ).sum() / non_blind_pixels
                    _blind_l1_res = (
                        torch.abs(_center_res - center_hr_2d) * blind_mask_2d
                    ).sum() / blind_pixels
                    blind_restore_loss = blind_restore_weight * _blind_l1_res
                    boundary_loss = (
                        torch.abs(_center_res - center_hr_2d) * boundary_mask
                    ).sum() / boundary_pixels
                    _sem_boundary_res = boundary_loss

                    total_loss = (
                        restoration_weight * restoration_loss
                        + blind_restore_loss
                        + (blind_res_loss * blind_res_loss_weight)
                        + recon_loss + hr_warping_loss + lr_warping_loss
                        + R_TA_loss + D_TA_loss
                        + boundary_loss_weight * boundary_loss
                        + gate_tv_weight * gate_tv_loss
                        + float(getattr(self.config, 'blind_gate_sparsity_weight', 0.0)) * gate_sparsity_loss
                        + detect_loss_weight * detect_loss
                    )


                    blind_l1 = _sem_legacy_blind_l1
                    boundary_loss = _sem_legacy_boundary_loss
                    s2_blindl1_res_sum += _blind_l1_res.item()
                    s2_boundary_res_sum += _sem_boundary_res.item()

                    # === SEMANTIC-STAGE2 ADDITION 2：L1 res-self（region-balanced）===


                    _res_self_w = float(getattr(self.config, 's2_res_self_loss_weight', 0.0))
                    _res_self_bal = float(getattr(self.config, 's2_res_self_blind_balance', 0.5))
                    _res_pred = result_dict['res']
                    _res_abs = torch.abs(_res_pred - center_hr_2d)
                    res_self_loss = (
                        _res_self_bal * (_res_abs * blind_mask_2d).sum() / blind_pixels
                        + (1.0 - _res_self_bal) * (_res_abs * non_blind_mask_2d).sum() / non_blind_pixels
                    )

                    total_loss = total_loss + _res_self_w * res_self_loss


                    #   L = mean_{GT blind} | fdf_output − GT_center |


                    _mgdf_blind_w = float(getattr(self.config, 's2_mgdf_blind_loss_weight', 0.0))
                    _mgdf_raw = result_dict['fdf_output']
                    mgdf_blind_loss = (
                        (torch.abs(_mgdf_raw - center_hr_2d) * blind_mask_2d).sum() / blind_pixels
                    )
                    total_loss = total_loss + _mgdf_blind_w * mgdf_blind_loss


                    _scale_w = float(getattr(self.config, 's2_scale_calib_loss_weight', 0.0))
                    scale_calib_loss = None
                    _get_quant = getattr(self.model, 'mgdf_scale_calib_quantities', None)
                    if _scale_w > 0.0 and _get_quant is not None and len(batch) > 5:
                        _q = _get_quant()
                        if _q is not None:
                            scale_calib_loss = self._mgdf_scale_calib_loss(
                                _q, batch[5], hr_sharp_seq, blind_mask_2d)
                            total_loss = total_loss + _scale_w * scale_calib_loss


                    #

                    #     Δ_T*(p) = GT(p) − Y_Res(p) ,  p ∈ GT blind mask


                    _trc_w = float(getattr(self.config, 's2_trc_loss_weight', 0.0))
                    trc_loss = None
                    _get_trc = (getattr(self.model, 'trcm_residuals', None)
                                or getattr(self.model, 'trc_residuals', None))
                    if _trc_w > 0.0 and _get_trc is not None:
                        _trc = _get_trc()
                        if _trc is not None:
                            trc_loss = self._trc_residual_loss(
                                _trc[0], _trc[1], center_hr_2d, blind_mask_2d,
                                blind_pixels, non_blind_pixels)
                            total_loss = total_loss + _trc_w * trc_loss

                    self.optimizer_D.zero_grad(set_to_none=True)
                    self.optimizer_R.zero_grad(set_to_none=True)
                    self.optimizer_detect.zero_grad(set_to_none=True)


                if not torch.isfinite(total_loss):
                    self.optimizer_D.zero_grad(set_to_none=True)
                    if self.config.stage == 2:
                        self.optimizer_R.zero_grad(set_to_none=True)
                        self.optimizer_detect.zero_grad(set_to_none=True)
                    if amp_enabled:
                        self.force_fp32_steps = max(self.force_fp32_steps, self.amp_recovery_steps)
                    self._handle_overflow(train_log, global_step, f'non_finite_loss_stage{self.config.stage}')
                    global_step += 1
                    continue

                if amp_enabled:
                    prev_scale = self.scaler.get_scale()
                    self.scaler.scale(total_loss).backward()


                    if not self.freeze_iman:
                        self.scaler.unscale_(self.optimizer_D)
                    if self.config.stage == 2:
                        self.scaler.unscale_(self.optimizer_R)
                        if not self.freeze_detector:
                            self.scaler.unscale_(self.optimizer_detect)

                    self._maybe_print_align_grad_diag()
                    self._clip_gradients()
                    if not self._all_grads_finite():
                        self.optimizer_D.zero_grad(set_to_none=True)
                        if self.config.stage == 2:
                            self.optimizer_R.zero_grad(set_to_none=True)
                            self.optimizer_detect.zero_grad(set_to_none=True)
                        self.scaler.update()
                        self._handle_overflow(train_log, global_step, f'non_finite_grad_stage{self.config.stage}')
                        global_step += 1
                        continue
                    if not self.freeze_iman:
                        self.scaler.step(self.optimizer_D)
                    if self.config.stage == 2:
                        self.scaler.step(self.optimizer_R)
                        if not self.freeze_detector:
                            self.scaler.step(self.optimizer_detect)
                    self.scaler.update()
                    if self.scaler.get_scale() < prev_scale:
                        self._handle_overflow(train_log, global_step, f'amp_overflow_stage{self.config.stage}')
                    else:
                        self.overflow_streak = 0
                else:
                    total_loss.backward()

                    self._maybe_print_align_grad_diag()
                    self._clip_gradients()
                    if not self._all_grads_finite():
                        self.optimizer_D.zero_grad(set_to_none=True)
                        if self.config.stage == 2:
                            self.optimizer_R.zero_grad(set_to_none=True)
                            self.optimizer_detect.zero_grad(set_to_none=True)
                        self._handle_overflow(train_log, global_step, f'non_finite_grad_stage{self.config.stage}')
                        global_step += 1
                        continue
                    if not self.freeze_iman:
                        self.optimizer_D.step()
                    if self.config.stage == 2:
                        self.optimizer_R.step()
                        if not self.freeze_detector:
                            self.optimizer_detect.step()
                    self.overflow_streak = 0

                if hasattr(self, 'ipt_losses'):
                    self.ipt_losses.append(float(total_loss.detach()))
                elif self.config.stage == 2 and hasattr(self.model, 'restoration_network'):
                    with torch.no_grad():


                        self.model.restoration_network.blind_res_scale_param.data.clamp_(min=0.5)

                if self.config.stage == 1:
                    report.update(batch_size, 0, recon_loss.item(), hr_warping_loss.item(), 0,
                                  D_TA_loss.item(), 0, total_loss.item())
                else:
                    report.update(batch_size, restoration_loss.item(), recon_loss.item(), hr_warping_loss.item(),
                                  lr_warping_loss.item(), D_TA_loss.item(), R_TA_loss.item(),
                                  total_loss.item())
                    s2_detect_sum += detect_loss.item()
                    s2_blindl1_sum += blind_l1.item()
                    s2_blindres_sum += blind_res_loss.item()
                    s2_boundary_sum += boundary_loss.item()

                    s2_res_self_sum += res_self_loss.item()
                    s2_mgdf_blind_sum += mgdf_blind_loss.item()
                    s2_mgdf_blind_w_sum += (_mgdf_blind_w * mgdf_blind_loss).item()


                    if scale_calib_loss is not None:
                        s2_scale_calib_sum += scale_calib_loss.item()
                        s2_scale_calib_w_sum += (_scale_w * scale_calib_loss).item()
                    if trc_loss is not None:
                        s2_trc_sum += trc_loss.item()
                    s2_lr_warp_sum += lr_warping_loss.item()
                    s2_R_TA_sum += R_TA_loss.item()
                    s2_loss_cnt += 1


            global_step += 1
            if global_step % 100 == 0 or idx == len(dataloader) - 1:
                lr_D = self.optimizer_D.param_groups[0]['lr']
                lr_R = self.optimizer_R.param_groups[0]['lr'] if self.config.stage == 2 else 0.0
                train_log.write(f"[{global_step}]\t" + report.result_str(lr_D, lr_R, time.time() - start))
                if self.skipped_non_finite > 0:
                    train_log.write(f"[Stability] skipped_non_finite_steps={self.skipped_non_finite}")
                if self.force_fp32_steps > 0:
                    train_log.write(f"[Stability] temporary_fp32_steps_left={self.force_fp32_steps}")
                if self.config.stage == 2 and s2_loss_cnt > 0:
                    n = s2_loss_cnt
                    train_log.write(f"  [S2] detect: {s2_detect_sum/n:.4f} | blind_l1: {s2_blindl1_sum/n:.4f} | blind_res: {s2_blindres_sum/n:.4f} | boundary: {s2_boundary_sum/n:.4f}")


                    train_log.write(
                        f"  [S2-SEM] res_self: {s2_res_self_sum/n:.4f}"
                        f" (w={getattr(self.config, 's2_res_self_loss_weight', 0.0):g}"
                        f" bal={getattr(self.config, 's2_res_self_blind_balance', 0.5):g})"
                        f" | mgdf_blind: {s2_mgdf_blind_sum/n:.4f}"
                        f" (w={getattr(self.config, 's2_mgdf_blind_loss_weight', 0.0):g}"
                        f" → {s2_mgdf_blind_w_sum/n:.4f})"

                        + (f" | scale_calib: {s2_scale_calib_sum/n:.4f}"
                           f" (w={float(getattr(self.config, 's2_scale_calib_loss_weight', 0.0)):g}"
                           f" → {s2_scale_calib_w_sum/n:.4f})"
                           if float(getattr(self.config, 's2_scale_calib_loss_weight', 0.0)) > 0
                           else "")

                        + (f" | trc: {s2_trc_sum/n:.6f}"
                           f" (w={float(getattr(self.config, 's2_trc_loss_weight', 0.0)):g}"
                           f" → {float(getattr(self.config, 's2_trc_loss_weight', 0.0)) * s2_trc_sum/n:.6f})"
                           if float(getattr(self.config, 's2_trc_loss_weight', 0.0)) > 0
                           else "")
                        + f" | lr_warp: {s2_lr_warp_sum/n:.4f}"
                        f" | R_TA: {s2_R_TA_sum/n:.4f}"


                        f" | recovery@res: blind_l1={s2_blindl1_res_sum/n:.4f}"
                        f" boundary={s2_boundary_res_sum/n:.4f}"
                        f" (restoration/boundary/blind_restore 全部改监督 res)"
                        f" | recon/hr_warp/D_TA = frozen(dead, no trainable-param grad)"
                    )
                    s2_detect_sum = s2_blindl1_sum = s2_blindres_sum = s2_boundary_sum = 0.0

                    s2_res_self_sum = s2_lr_warp_sum = s2_R_TA_sum = 0.0
                    s2_mgdf_blind_sum = s2_mgdf_blind_w_sum = 0.0
                    s2_blindl1_res_sum = s2_boundary_res_sum = 0.0


                    s2_scale_calib_sum = s2_scale_calib_w_sum = 0.0
                    s2_trc_sum = 0.0
                    s2_loss_cnt = 0
                start = time.time()
                if self.config.save_train_img:
                    src = [lr_blur_seq[:, :, t // 2, :, :], result_dict['recon']]
                    if self.config.stage == 2: src.extend([result_dict['output'], hr_sharp_seq[:, :, t // 2, :, :]])
                    self.save_manager.save_batch_images(src, batch_size, global_step)
                report = Train_Report()


        if not self.freeze_iman:
            self.scheduler_D.step()
        if self.config.stage == 2: self.scheduler_R.step()
        return global_step

    def validate(self, dataloader, val_log, epoch):
        self.model.eval()
        report = Train_Report()
        start = time.time()


        align_period = max(1, int(getattr(self.config, 'align_metrics_period', 1)))
        compute_align_metrics = bool(getattr(self.config, 'enable_align_metrics', False)) and (
            (epoch + 1) % align_period == 0)

        align_before_sum = 0.0
        align_after_sum = 0.0
        align_gain_sum = 0.0
        align_count = 0
        blind_before_sum = 0.0
        blind_after_sum = 0.0
        blind_gain_sum = 0.0
        blind_ratio_sum = 0.0
        blind_count = 0
        blind_abs_sum = 0.0
        blind_sq_sum = 0.0
        blind_pix_sum = 0.0
        detect_mean_val = 0.0
        nonbl_mean_val = 0.0
        detect_blind_sum = 0.0
        detect_nonbl_sum = 0.0
        detect_blind_pix_total = 0.0
        detect_nonbl_pix_total = 0.0


        res_psnr_sum = 0.0
        res_blind_psnr_sum = 0.0
        mgdf_blind_psnr_sum = 0.0
        cand_res_cnt = 0
        cand_metric_cnt = 0


        align_l1_sum = 0.0
        align_l1_cnt = 0

        with torch.no_grad():
            for idx, batch in enumerate(dataloader):
                lr_blur_seq, hr_sharp_seq, lr_sharp_seq = batch[0], batch[1], batch[2]
                train_mask = batch[3] if len(batch) > 3 else None
                mask_available = batch[4] if len(batch) > 4 else None
                lr_blur_seq = lr_blur_seq.cuda(non_blocking=True)
                hr_sharp_seq = hr_sharp_seq.cuda(non_blocking=True)
                lr_sharp_seq = lr_sharp_seq.cuda(non_blocking=True)
                if train_mask is not None:
                    train_mask = train_mask.cuda(non_blocking=True)
                if mask_available is not None:
                    mask_available = mask_available.cuda(non_blocking=True)
                t = hr_sharp_seq.shape[2]

                eval_mask_2d = None
                if self.config.stage == 2:


                    val_mask_2d = train_mask.float() if train_mask is not None else None
                    _, eval_mask_2d = self._resolve_gt_blind_mask(val_mask_2d, mask_available,
                                                                  lr_blur_seq, hr_sharp_seq, t)


                amp_ctx = torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=False)
                with amp_ctx:
                    if self.config.stage == 2:


                        result_dict = self.model(lr_blur_seq, hr_sharp_seq, detect_mode=self.config.detect_mode)
                    else:
                        result_dict = self.model(lr_blur_seq, hr_sharp_seq)

                if self.config.stage == 1:

                    recon_eval = result_dict['recon'].clamp(0.0, 1.0)
                    report.update_recon_metric(recon_eval, lr_blur_seq[:, :, lr_blur_seq.shape[2] // 2, :, :])


                    if 'hr_warp_motion' in result_dict:
                        center_hr_v = hr_sharp_seq[:, :, t // 2:t // 2 + 1, :, :]
                        hr_target_v = center_hr_v.expand(-1, -1, t, -1, -1)
                        cm_v = train_mask.float() if train_mask is not None else None
                        align_l1_v = self._hr_warping_split_loss(
                            result_dict['hr_warp_motion'], hr_target_v, cm_v, mask_available,
                            lr_blur_seq, hr_sharp_seq, t, result_dict.get('hr_warp_valid'))
                        if torch.isfinite(align_l1_v):
                            align_l1_sum += float(align_l1_v)
                            align_l1_cnt += 1
                else:


                    out_eval = result_dict['output'].clamp(0.0, 1.0)
                    report.update_restoration_metric(out_eval,
                                                     hr_sharp_seq[:, :, hr_sharp_seq.shape[2] // 2, :, :])


                    center_hr_2d = hr_sharp_seq[:, :, t // 2, :, :]
                    center_out_2d = out_eval
                    blind_mask_2d = eval_mask_2d.float()
                    blind_pixels = blind_mask_2d.sum().item()
                    if blind_pixels > 0:
                        diff = center_out_2d - center_hr_2d
                        blind_abs_sum += (diff.abs() * blind_mask_2d).sum().item()
                        blind_sq_sum += ((diff ** 2) * blind_mask_2d).sum().item()
                        blind_pix_sum += blind_pixels


                    _cand_res = result_dict['res'].clamp(0.0, 1.0)
                    _cand_mgdf = result_dict['fdf_output'].clamp(0.0, 1.0)
                    res_psnr_sum += _cand_psnr(_cand_res, center_hr_2d)
                    cand_res_cnt += 1
                    if blind_pixels > 0:
                        res_blind_psnr_sum += _cand_psnr(_cand_res, center_hr_2d, blind_mask_2d)
                        mgdf_blind_psnr_sum += _cand_psnr(_cand_mgdf, center_hr_2d, blind_mask_2d)
                        cand_metric_cnt += 1


                if self.config.stage == 2:
                    blind_detect_val = result_dict.get('blind_detect', None)
                    if blind_detect_val is not None:
                        det_bl_pix = eval_mask_2d.sum().item()
                        det_nbl_pix = (1.0 - eval_mask_2d).sum().item()
                        if det_bl_pix > 0:
                            detect_blind_sum += (blind_detect_val.detach() * eval_mask_2d).sum().item()
                            detect_blind_pix_total += det_bl_pix
                        if det_nbl_pix > 0:
                            detect_nonbl_sum += (blind_detect_val.detach() * (1.0 - eval_mask_2d)).sum().item()
                            detect_nonbl_pix_total += det_nbl_pix

                        if (epoch + 1) % 50 == 0:
                            detect_vis_dir = os.path.join(self.config.save_dir, 'detect_vis')
                            os.makedirs(detect_vis_dir, exist_ok=True)
                            det_img = (blind_detect_val[0, 0].float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                            cv2.imwrite(os.path.join(detect_vis_dir, f'detect_epoch{epoch+1:04d}.png'), det_img)


                if self.config.save_train_img and idx == 0:
                    src = [lr_blur_seq[:, :, t // 2, :, :], result_dict['recon']]
                    if self.config.stage == 2:
                        src.extend([result_dict['output'], hr_sharp_seq[:, :, t // 2, :, :]])


                    self.save_manager.save_batch_images(src, batch_size=lr_blur_seq.shape[0],
                                                        iter_step=epoch, prefix='val')


                align_metrics = None
                if compute_align_metrics:
                    align_metrics = self._compute_align_metrics(result_dict, lr_blur_seq, hr_sharp_seq)

                if align_metrics is not None:
                    bsz = align_metrics['batch_size']
                    align_before_sum += align_metrics['before_l1'] * bsz
                    align_after_sum += align_metrics['after_l1'] * bsz
                    align_gain_sum += align_metrics['gain_pct'] * bsz
                    align_count += bsz
                    if align_metrics['blind_before_l1'] is not None:
                        blind_before_sum += align_metrics['blind_before_l1'] * bsz
                        blind_after_sum += align_metrics['blind_after_l1'] * bsz
                        blind_gain_sum += align_metrics['blind_gain_pct'] * bsz
                        blind_ratio_sum += (align_metrics['blind_ratio'] or 0.0) * bsz
                        blind_count += bsz

        if detect_blind_pix_total > 0:
            detect_mean_val = detect_blind_sum / detect_blind_pix_total
        if detect_nonbl_pix_total > 0:
            nonbl_mean_val = detect_nonbl_sum / detect_nonbl_pix_total


        log_msg = f"VAL Epoch [{epoch + 1}]\t" + report.val_result_str(time.time() - start)


        val_alignment_l1 = (align_l1_sum / align_l1_cnt) if align_l1_cnt > 0 else None
        recon_loss_w = float(getattr(self.config, 'stage1_recon_loss_weight', 1.0))
        if self.config.stage == 1 and val_alignment_l1 is not None:
            log_msg += f"\tAlignment L1: {val_alignment_l1:.6f}"
            if recon_loss_w == 0.0:
                log_msg += "\t(recon weight=0 ⇒ best 由 Alignment L1 选)"

        blind_l1 = None
        blind_psnr = None
        if self.config.stage == 2 and blind_pix_sum > 0:
            blind_l1 = blind_abs_sum / blind_pix_sum
            blind_mse = blind_sq_sum / blind_pix_sum
            blind_psnr = 10.0 * np.log10(1.0 / max(blind_mse, 1e-12))
            log_msg += f"\tBlindL1: {blind_l1:.6f}\tBlindPSNR: {blind_psnr:.3f}\tDetectMean: {detect_mean_val:.4f}\tNonblMean: {nonbl_mean_val:.4f}"


        cand_res_psnr_v = (res_psnr_sum / cand_res_cnt) if cand_res_cnt > 0 else None
        cand_res_blind_v = (res_blind_psnr_sum / cand_metric_cnt) if cand_metric_cnt > 0 else None
        cand_mgdf_blind_v = (mgdf_blind_psnr_sum / cand_metric_cnt) if cand_metric_cnt > 0 else None
        if self.config.stage == 2 and cand_res_psnr_v is not None:
            log_msg += f"\tResPSNR: {cand_res_psnr_v:.3f}"
            if cand_res_blind_v is not None:
                log_msg += (f"\tResBlindPSNR: {cand_res_blind_v:.3f}"
                            f"\tMGDFBlindPSNR: {cand_mgdf_blind_v:.3f}")
        else:
            cand_res_psnr_v = cand_res_blind_v = cand_mgdf_blind_v = None

        val_log.write(log_msg)


        if (self.config.stage == 1 and recon_loss_w == 0.0
                and val_alignment_l1 is not None):
            if val_alignment_l1 < (self.best_alignment_l1 - 1e-6):
                self.best_alignment_l1 = val_alignment_l1
                try:
                    self.save_best_model_tagged(epoch, 'alignment')
                    print(f"[*] New Best Alignment L1 saved at Epoch {epoch + 1} | "
                          f"AlignmentL1: {self.best_alignment_l1:.6f}")
                except Exception as e:
                    print(f"[!] model_best_alignment.pt 保存失败（忽略）: {e}")

        if self.config.stage == 2:
            val_psnr_scalar = float(np.mean(report.psnr)) if len(report.psnr) > 0 else 0.0
            return {
                'val_psnr': val_psnr_scalar,
                'blind_l1': blind_l1,
                'blind_psnr': blind_psnr,


                'res_psnr': cand_res_psnr_v,
                'res_blind_psnr': cand_res_blind_v,
                'mgdf_blind_psnr': cand_mgdf_blind_v,
            }
        return float(np.mean(report.recon_psnr)) if len(report.recon_psnr) > 0 else 0.0
