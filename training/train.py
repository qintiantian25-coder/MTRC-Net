import os
import time
import csv
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import re
from common.utils import Train_Report, TestReport, SaveManager
from models.model import load_state_compat
# Feathering utilities removed from model.py; selective feathering disabled.


class Trainer:
    def __init__(self, config, model):
        self.config = config
        self.model = model


        if self.config.save_train_img:
            self.save_manager = SaveManager(config)


        self.criterion = nn.L1Loss()


        default_milestones = [260, 360, 380, 390]
        milestones = default_milestones
        gamma = 0.5
        use_dynamic_after_drop = bool(getattr(self.config, 'lr_dynamic_after_drop', False))
        lr_drop_epoch = int(getattr(self.config, 'lr_drop_epoch', -1))
        lr_after_drop = float(getattr(self.config, 'lr_after_drop', 0.0))


        self._sched_start_factor = None
        self._sched_min_factor = None

        if use_dynamic_after_drop and lr_drop_epoch > 0 and self.config.num_epochs > lr_drop_epoch and self.config.lr > 0:
            start_lr = lr_after_drop if lr_after_drop > 0 else self.config.lr
            min_lr = float(getattr(self.config, 'dynamic_min_lr', 1e-6))
            start_factor = max(1e-8, min(1.0, start_lr / self.config.lr))
            min_factor = max(1e-8, min(start_factor, min_lr / self.config.lr))
            self._sched_start_factor = start_factor
            self._sched_min_factor = min_factor
            denom = max(1, self.config.num_epochs - lr_drop_epoch - 1)

            def _lr_lambda(epoch_idx):

                if epoch_idx < lr_drop_epoch:
                    return 1.0
                t = min(1.0, max(0.0, (epoch_idx - lr_drop_epoch) / denom))
                return float(min_factor + 0.5 * (start_factor - min_factor) * (1.0 + np.cos(np.pi * t)))

            self._lr_scheduler_dynamic = True
        else:
            self._lr_scheduler_dynamic = False
            if lr_drop_epoch > 0 and lr_after_drop > 0 and self.config.lr > 0:
                milestones = [lr_drop_epoch]
                gamma = max(1e-8, min(1.0, lr_after_drop / self.config.lr))


        self.stage1_deg_offset_enabled = (int(self.config.stage) == 1
                                          and bool(getattr(self.config, 'stage1_deg_offset_enabled', False)))
        self.deg_offset_freeze_base = (self.stage1_deg_offset_enabled
                                       and bool(getattr(self.config,
                                                        'stage1_deg_offset_freeze_base', False)))
        if self.deg_offset_freeze_base:
            self._freeze_base_for_deg_offset_probe()
        self.stage1_deg_offset_nonblind_weight = float(
            getattr(self.config, 'stage1_deg_offset_nonblind_weight', 0.0))
        if self.stage1_deg_offset_enabled and self.stage1_deg_offset_nonblind_weight > 0:
            print(f'[DegOffset Probe] nonblind 抑制已启用：w = '
                  f'{self.stage1_deg_offset_nonblind_weight}（只惩罚 non-blind 区的 |ΔD|，'
                  f'blind 区不惩罚）')


        self.lr_D = float(getattr(self.config, 'lr_D', self.config.lr))
        self.lr_R = float(getattr(self.config, 'lr_R', self.config.lr))
        dnet_params = self.model.degradation_learning_network.parameters()
        if self.deg_offset_freeze_base:
            dnet_params = [p for p in dnet_params if p.requires_grad]
        self.optimizer_D = torch.optim.Adam(dnet_params, lr=self.lr_D)
        if self._lr_scheduler_dynamic:
            self.scheduler_D = torch.optim.lr_scheduler.LambdaLR(self.optimizer_D, lr_lambda=_lr_lambda)
        else:
            self.scheduler_D = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer_D, milestones=milestones, gamma=gamma
            )


        self.freeze_iman = (int(self.config.stage) == 2
                            and bool(getattr(self.config, 'freeze_iman', False)))
        self.freeze_detector = (int(self.config.stage) == 2
                                and bool(getattr(self.config, 'freeze_detector', False)))
        if self.freeze_iman:
            for p in self.model.degradation_learning_network.parameters():
                p.requires_grad_(False)
            print('[*] Stage2 refinement: IMAN frozen')
        if self.freeze_detector:
            for p in self.model.restoration_network.detect_net.parameters():
                p.requires_grad_(False)
            print('[*] Stage2 refinement: IBPD frozen')
        if self.freeze_iman or self.freeze_detector:
            _d_all = list(self.model.degradation_learning_network.parameters())
            _det_all = list(self.model.restoration_network.detect_net.parameters())
            _det_ids = {id(p) for p in _det_all}
            _r_all = [p for p in self.model.restoration_network.parameters()
                      if id(p) not in _det_ids]
            print('[*] Stage2 refinement: AFRN restoration parameters trainable')
            print(f'    IMAN trainable params = {sum(p.numel() for p in _d_all if p.requires_grad)}')
            print(f'    IBPD trainable params = {sum(p.numel() for p in _det_all if p.requires_grad)}')
            print(f'    AFRN restoration trainable params = '
                  f'{sum(p.numel() for p in _r_all if p.requires_grad)}')


        if self.config.stage == 2:
            detect_params = set(id(p) for p in self.model.restoration_network.detect_net.parameters())


            r_params = [p for p in self.model.restoration_network.parameters()
                        if id(p) not in detect_params and p.requires_grad]
            self.optimizer_R = torch.optim.Adam(r_params, lr=self.lr_R)
            detect_lr = float(getattr(self.config, 'detect_lr', 0.001))
            self.optimizer_detect = torch.optim.Adam(
                self.model.restoration_network.detect_net.parameters(), lr=detect_lr
            )
            if self._lr_scheduler_dynamic:
                self.scheduler_R = torch.optim.lr_scheduler.LambdaLR(self.optimizer_R, lr_lambda=_lr_lambda)
            else:
                self.scheduler_R = torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizer_R, milestones=milestones, gamma=gamma
                )


        if int(self.config.stage) == 2:
            _detect_lr = float(getattr(self.config, 'detect_lr', 0.001))
            print('Stage2 learning rates:')
            print(f'  IMAN lr_D = {self.lr_D:.3e}')
            print(f'  AFRN lr_R = {self.lr_R:.3e}')
            print(f'  IBPD lr_detect = {_detect_lr:.3e}')
            if self._lr_scheduler_dynamic:
                print()
                print(f'D after_drop = {self._sched_start_factor * self.lr_D:.3e}')
                print(f'D min_lr     = {self._sched_min_factor * self.lr_D:.3e}')
                print()
                print(f'R after_drop = {self._sched_start_factor * self.lr_R:.3e}')
                print(f'R min_lr     = {self._sched_min_factor * self.lr_R:.3e}')


        self._sched_policy = {}
        for _name in ('scheduler_D', 'scheduler_R'):
            _sch = getattr(self, _name, None)
            if _sch is None:
                continue
            _pol = {}
            if hasattr(_sch, 'lr_lambdas'):
                _pol['lr_lambdas'] = list(_sch.lr_lambdas)
            if hasattr(_sch, 'milestones'):
                _pol['milestones'] = _sch.milestones
            if hasattr(_sch, 'gamma'):
                _pol['gamma'] = _sch.gamma
            self._sched_policy[_name] = _pol


        self.checkpoint_path = os.path.join(self.config.save_dir, f'model_stage{self.config.stage}')
        os.makedirs(self.checkpoint_path, exist_ok=True)

        self.model.cuda()

        # fast:Mixed precision can significantly improve throughput on modern GPUs.
        self.use_amp = bool(getattr(self.config, 'use_amp', True))
        amp_dtype = str(getattr(self.config, 'amp_dtype', 'fp16')).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype == 'bf16' else torch.float16
        self.scaler = torch.amp.GradScaler(
            'cuda',
            enabled=self.use_amp,
            init_scale=float(getattr(self.config, 'amp_init_scale', 65536.0)),
            growth_interval=int(getattr(self.config, 'amp_growth_interval', 2000)),
            backoff_factor=float(getattr(self.config, 'amp_backoff_factor', 0.5))
        )

        # Stability-first knobs: these protect long stage-2 training from late-epoch NaN divergence.
        self.grad_clip_norm = float(getattr(self.config, 'grad_clip_norm', 0.0))
        self.overflow_patience = int(getattr(self.config, 'overflow_patience', 2))
        self.lr_overflow_decay = float(getattr(self.config, 'lr_overflow_decay', 0.5))
        self.min_lr = float(getattr(self.config, 'min_lr', 1e-6))
        self.overflow_lr_decay_cooldown = int(getattr(self.config, 'overflow_lr_decay_cooldown', 200))
        self.overflow_log_interval = int(getattr(self.config, 'overflow_log_interval', 50))
        self.amp_recovery_steps = int(getattr(self.config, 'amp_recovery_steps', 128))
        self.overflow_streak = 0
        self.skipped_non_finite = 0
        self.force_fp32_steps = 0
        self.last_lr_decay_step = -10 ** 9
        self.last_overflow_log_step = -10 ** 9


        self.best_psnr = float('-inf')
        self.best_blind_psnr = float('-inf')
        self.best_blind_l1 = float('inf')


        self.best_alignment_l1 = float('inf')


        self.best_combined_score = float('-inf')
        self._align_grad_diag_done = False
        self.global_step = 0

        self.resume_state_restored = False

    def _clip_gradients(self):
        if self.grad_clip_norm <= 0:
            return
        nn.utils.clip_grad_norm_(self.model.degradation_learning_network.parameters(), self.grad_clip_norm)
        if self.config.stage == 2:
            detect_ids = set(id(p) for p in self.model.restoration_network.detect_net.parameters())
            r_params = [p for p in self.model.restoration_network.parameters() if id(p) not in detect_ids]
            nn.utils.clip_grad_norm_(r_params, self.grad_clip_norm)
            nn.utils.clip_grad_norm_(self.model.restoration_network.detect_net.parameters(), self.grad_clip_norm)

    def _all_grads_finite(self):
        modules = [self.model.degradation_learning_network]
        if self.config.stage == 2:
            modules.append(self.model.restoration_network)

        for module in modules:
            for p in module.parameters():
                if p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all():
                    return False
        return True

    def _decay_optimizer_lr(self, optimizer, scheduler=None):


        changed = False
        base_lrs = getattr(scheduler, 'base_lrs', None)
        for i, group in enumerate(optimizer.param_groups):
            current_lr = group['lr']
            new_lr = max(self.min_lr, current_lr * self.lr_overflow_decay)
            if new_lr < current_lr:
                changed = True
                group['lr'] = new_lr
                if base_lrs is not None and i < len(base_lrs):
                    base_lrs[i] = max(self.min_lr, base_lrs[i] * self.lr_overflow_decay)
        return changed

    def _handle_overflow(self, train_log, global_step, reason):
        self.overflow_streak += 1
        self.skipped_non_finite += 1

        should_log = (global_step - self.last_overflow_log_step) >= self.overflow_log_interval
        if self.overflow_streak < self.overflow_patience:
            if should_log:
                train_log.write(
                    f"[Stability] step={global_step} reason={reason} "
                    f"overflow_streak={self.overflow_streak}/{self.overflow_patience}"
                )
                self.last_overflow_log_step = global_step
            return

        can_decay = (global_step - self.last_lr_decay_step) >= self.overflow_lr_decay_cooldown
        lr_changed = False
        if can_decay:


            if not getattr(self, 'freeze_iman', False):
                lr_changed = self._decay_optimizer_lr(self.optimizer_D,
                                                      getattr(self, 'scheduler_D', None))
            if self.config.stage == 2:
                lr_changed = self._decay_optimizer_lr(self.optimizer_R,
                                                      getattr(self, 'scheduler_R', None)) or lr_changed
            if lr_changed:
                self.last_lr_decay_step = global_step

        if should_log or lr_changed:
            lr_d = self.optimizer_D.param_groups[0]['lr']
            lr_r = self.optimizer_R.param_groups[0]['lr'] if self.config.stage == 2 else 0.0
            msg = (
                f"[Stability] step={global_step} reason={reason} overflow_streak={self.overflow_streak} "
                f"-> LR_D={lr_d:.7f}, LR_R={lr_r:.7f}"
            )
            if not can_decay:
                msg += f" (decay_cooldown={self.overflow_lr_decay_cooldown})"
            elif not lr_changed:
                msg += " (already_at_min_lr)"
            train_log.write(msg)
            self.last_overflow_log_step = global_step

        self.overflow_streak = 0

    def _is_finite_result(self, result_dict):
        for value in result_dict.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return False
        return True

    def smart_recon_loss(self, recon, target):
        # Run hard blind-pixel weighting in fp32 to reduce overflow risk under AMP.
        recon_f = recon.float()
        target_f = target.float()
        abs_diff = torch.abs(recon_f - target_f)
        with torch.no_grad():
            flat_diff = abs_diff.view(-1)
            # fast2:kthvalue is cheaper than topk for obtaining only the threshold.
            # Use configurable top-k fraction (smart_blind_topk_frac) to determine blind pixels.
            topk_frac = float(getattr(self.config, 'smart_blind_topk_frac', 0.005))
            k = max(1, int(flat_diff.numel() * topk_frac))
            kth = max(1, flat_diff.numel() - k + 1)
            min_topk_val = torch.kthvalue(flat_diff, kth).values
            blind_mask = (abs_diff >= min_topk_val).float()

        l1_loss = abs_diff
        l2_loss = (recon_f - target_f) ** 2
        # Use configurable L2 scaling for blind pixels (smart_blind_l2_scale).
        l2_scale = float(getattr(self.config, 'smart_blind_l2_scale', 1000.0))
        weighted_loss = torch.where(blind_mask > 0.5, l2_scale * l2_loss, 1.0 * l1_loss)
        return weighted_loss.mean()

    def _tensor_to_u8(self, x):
        x = x.detach().float().clamp(0.0, 1.0)
        if x.dim() == 3:
            x = x[0]
        x = (x * 255.0).round().to(torch.uint8).cpu().numpy()
        return x

    def _build_blind_masks(self, lr_center, hr_center):

        if lr_center.shape[-2:] != hr_center.shape[-2:]:
            hr_center = F.interpolate(hr_center, size=lr_center.shape[-2:], mode='bilinear', align_corners=False)

        blind_thr = getattr(self.config, 'blind_mask_threshold', 0.08)
        diff = torch.abs(lr_center - hr_center)
        blind_mask = (diff >= blind_thr).float()
        non_blind_mask = 1.0 - blind_mask
        return blind_mask, non_blind_mask

    def _hr_core_box(self, h, w):


        core = int(getattr(self.config, 'hr_supervision_core_size', 0) or 0)
        if core <= 0:
            return 0, 0, 0
        for name, size in (('patch 高度', h), ('patch 宽度', w)):
            if size < core or (size - core) % 2 != 0:
                raise ValueError(
                    f"hr_supervision_core_size={core} 与 {name}={size} 不匹配："
                    f"要求 (size-core) 为非负偶数（每边 context=(size-core)//2，"
                    f"当前为 {size - core}）。请检查 cfg 的 patch_size / "
                    f"hr_supervision_core_size。")
        return core, (h - core) // 2, (w - core) // 2

    def _hr_warping_split_loss(self, hr_warp, hr_target, explicit_mask_2d, mask_available,
                               lr_blur_seq, hr_sharp_seq, t, valid_mask=None):


        h_full, w_full = hr_warp.shape[-2:]
        core, top, left = self._hr_core_box(h_full, w_full)
        if core > 0:
            hr_warp = hr_warp[..., top:top + core, left:left + core]
            hr_target = hr_target[..., top:top + core, left:left + core]
        diff = torch.abs(hr_warp.float() - hr_target.float())
        _, blind_2d = self._resolve_gt_blind_mask(explicit_mask_2d, mask_available,
                                                  lr_blur_seq, hr_sharp_seq, t)
        if blind_2d.shape[-2:] != (h_full, w_full):


            blind_2d = F.interpolate(blind_2d, size=(h_full, w_full), mode='nearest')
        if core > 0:
            blind_2d = blind_2d[..., top:top + core, left:left + core]
        blind = blind_2d.unsqueeze(2).expand(-1, -1, t, -1, -1).float()
        non_blind = 1.0 - blind

        if core > 0:


            valid_mask = None

        if valid_mask is not None:
            valid = valid_mask.float()
            if valid.shape[-2:] != diff.shape[-2:]:
                valid = F.interpolate(valid, size=diff.shape[-2:], mode='nearest')
            blind = blind * valid
            non_blind = non_blind * valid

        non_blind_err = (diff * non_blind).sum() / non_blind.sum().clamp_min(1.0)
        blind_mass = blind.sum()
        if blind_mass < 1.0:
            return non_blind_err
        blind_err = (diff * blind).sum() / blind_mass
        balance = float(getattr(self.config, 'hr_warping_blind_balance', 0.5))
        return balance * blind_err + (1.0 - balance) * non_blind_err

    def _resolve_gt_blind_mask(self, explicit_mask_2d, mask_available, lr_blur_seq, hr_sharp_seq, t):


        center_lr = lr_blur_seq[:, :, t // 2:t // 2 + 1, :, :]
        center_hr = hr_sharp_seq[:, :, t // 2:t // 2 + 1, :, :]
        diff_mask_5d, _ = self._build_blind_masks(center_lr, center_hr)
        diff_mask_2d = diff_mask_5d[:, :, 0, :, :]

        if explicit_mask_2d is None or mask_available is None:
            mask_2d = diff_mask_2d
        else:
            explicit_mask_2d = explicit_mask_2d.float()
            available = mask_available.to(explicit_mask_2d.device).bool().view(-1, 1, 1, 1)
            mask_2d = torch.where(available, explicit_mask_2d, diff_mask_2d)

        mask_5d = mask_2d.unsqueeze(2)
        return mask_5d, mask_2d

    def _save_align_vis(self, epoch, idx, ref_seq, warped_seq):

        if ref_seq.shape[2] < 2:
            return

        t = ref_seq.shape[2]
        c_idx = t // 2
        n_idx = c_idx - 1 if c_idx > 0 else c_idx + 1

        ref = ref_seq[0, :, n_idx, :, :]
        warped = warped_seq[0, :, n_idx, :, :]
        center = ref_seq[0, :, c_idx, :, :]

        before_diff = torch.abs(ref - center)
        after_diff = torch.abs(warped - center)

        ref_img = self._tensor_to_u8(ref)
        warped_img = self._tensor_to_u8(warped)
        center_img = self._tensor_to_u8(center)
        before_img = self._tensor_to_u8(before_diff)
        after_img = self._tensor_to_u8(after_diff)

        panel = np.concatenate([ref_img, warped_img, center_img, before_img, after_img], axis=1)
        save_dir = os.path.join(self.config.save_dir, 'align_vis')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'epoch{epoch + 1:04d}_iter{idx + 1:04d}.png')
        cv2.imwrite(save_path, panel)

    def _compute_align_metrics(self, result_dict, lr_blur_seq, hr_sharp_seq):

        if 'lr_warp' in result_dict:
            ref_seq = lr_blur_seq
            warped_seq = result_dict['lr_warp']
        elif 'hr_warp' in result_dict:
            ref_seq = hr_sharp_seq
            warped_seq = result_dict['hr_warp']
        else:
            return None

        t = ref_seq.shape[2]
        c_idx = t // 2
        nbr_idx = [i for i in range(t) if i != c_idx]
        if len(nbr_idx) == 0:
            return None

        center = ref_seq[:, :, c_idx:c_idx + 1, :, :]
        center_rep = center.repeat(1, 1, len(nbr_idx), 1, 1)

        ref_neighbors = ref_seq[:, :, nbr_idx, :, :]
        warped_neighbors = warped_seq[:, :, nbr_idx, :, :]

        before_l1 = torch.mean(torch.abs(ref_neighbors - center_rep))
        after_l1 = torch.mean(torch.abs(warped_neighbors - center_rep))
        gain_pct = (before_l1 - after_l1) / (before_l1 + 1e-8) * 100.0

        blind_before_l1 = None
        blind_after_l1 = None
        blind_gain_pct = None
        blind_ratio = None


        if 'lr_warp' in result_dict:
            center_lr = lr_blur_seq[:, :, c_idx:c_idx + 1, :, :]
            center_hr = hr_sharp_seq[:, :, c_idx:c_idx + 1, :, :]
            blind_mask, _ = self._build_blind_masks(center_lr, center_hr)
            blind_ratio = blind_mask.mean().item()

            blind_mask_rep = blind_mask.repeat(1, 1, len(nbr_idx), 1, 1)
            blind_count = blind_mask_rep.sum()
            if blind_count.item() > 0:
                center_hr_rep = center_hr.repeat(1, 1, len(nbr_idx), 1, 1)
                blind_before_l1 = (torch.abs(ref_neighbors - center_hr_rep) * blind_mask_rep).sum() / blind_count
                blind_after_l1 = (torch.abs(warped_neighbors - center_hr_rep) * blind_mask_rep).sum() / blind_count
                blind_gain_pct = (blind_before_l1 - blind_after_l1) / (blind_before_l1 + 1e-8) * 100.0

        return {
            'before_l1': before_l1.item(),
            'after_l1': after_l1.item(),
            'gain_pct': gain_pct.item(),
            'blind_before_l1': None if blind_before_l1 is None else blind_before_l1.item(),
            'blind_after_l1': None if blind_after_l1 is None else blind_after_l1.item(),
            'blind_gain_pct': None if blind_gain_pct is None else blind_gain_pct.item(),
            'blind_ratio': blind_ratio,
            'batch_size': ref_seq.shape[0],
            'ref_seq': ref_seq,
            'warped_seq': warped_seq
        }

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

                if self.config.stage == 2 and hasattr(self.model, 'restoration_network'):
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
                    s2_detect_sum = s2_blindl1_sum = s2_blindres_sum = s2_boundary_sum = 0.0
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

                amp_ctx = torch.amp.autocast('cuda', dtype=self.amp_dtype) if self.use_amp else nullcontext()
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
                'blind_psnr': blind_psnr
            }
        return float(np.mean(report.recon_psnr)) if len(report.recon_psnr) > 0 else 0.0

    def test(self, dataloader):
        self.model.eval()
        save_triple = os.path.join(self.config.save_dir, 'triple_comparison')
        save_pure = os.path.join(self.config.save_dir, 'test')
        os.makedirs(save_triple, exist_ok=True)
        os.makedirs(save_pure, exist_ok=True)

        gt_root = os.path.join(self.config.dataset_path, 'test_sharp')
        has_gt = os.path.isdir(gt_root)
        gt_finder = {}
        gt_rel_finder = {}
        if has_gt:
            for root, _, files in os.walk(gt_root):
                for f in files:
                    if f.lower().endswith('.png'):
                        p = os.path.join(root, f)
                        gt_finder[f] = p
                        rel = os.path.relpath(p, gt_root).replace('\\', '/')
                        gt_rel_finder[rel] = p

        def eval_group_csv(group_name):
            group_label = group_name if group_name else 'root'
            group_output_dir = os.path.join(save_pure, group_name) if group_name else save_pure
            if not os.path.isdir(group_output_dir):
                return
            print(f"===> 子文件夹 {group_label} 推理完成，开始生成该子文件夹 CSV...")
            self.test_quantitative_result(
                gt_dir=gt_root,
                output_dir=group_output_dir,
                image_border=0,
                group_name=group_name if group_name else None,
                csv_subdir=group_label,
                write_split_csv=False,
                write_summary_csv=False,
            )

        print(f"===> 开始精准推理与可视化...")

        current_group = None

        with torch.no_grad():
            for idx, (lr_blur_seq, relative_path) in enumerate(dataloader):

                t_idx = lr_blur_seq.shape[2] // 2


                relative_name = None
                if isinstance(relative_path, (list, tuple)) and len(relative_path) == 1:

                    relative_name = relative_path[0]
                elif isinstance(relative_path, (list, tuple)) and len(relative_path) > t_idx:

                    target_item = relative_path[t_idx]
                    relative_name = target_item[0] if isinstance(target_item, (list, tuple)) else target_item
                else:

                    if isinstance(relative_path, (list, tuple)):
                        relative_name = relative_path[0]
                    else:
                        relative_name = relative_path

                relative_name = str(relative_name).replace('\\', '/')
                current_frame_name = os.path.basename(relative_name)

                if not current_frame_name.lower().endswith('.png'):
                    current_frame_name += '.png'
                if not relative_name.lower().endswith('.png'):
                    relative_name += '.png'

                rel_dir = os.path.dirname(relative_name).replace('\\', '/')
                seq_name = rel_dir.split('/')[0] if rel_dir else ''
                if current_group is None:
                    current_group = seq_name
                elif seq_name != current_group:
                    eval_group_csv(current_group)
                    current_group = seq_name


                lr_blur_seq = lr_blur_seq.cuda()
                result_dict = self.model(lr_blur_seq, detect_mode=self.config.detect_mode)


                output = result_dict['output'].clamp(0.0, 1.0)


                input_blind = lr_blur_seq[:, :, t_idx, :, :]
                gt_path = gt_rel_finder.get(relative_name)
                if gt_path is None:
                    gt_path = gt_finder.get(current_frame_name)

                import torchvision
                rel_dir = os.path.dirname(relative_name)
                pure_dir = os.path.join(save_pure, rel_dir) if rel_dir else save_pure
                os.makedirs(pure_dir, exist_ok=True)
                torchvision.utils.save_image(output, os.path.join(pure_dir, current_frame_name))

                if gt_path:
                    gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                    gt_tensor = torch.from_numpy(gt_img).float() / 255.0
                    gt_tensor = gt_tensor.unsqueeze(0).unsqueeze(0).cuda()
                    if output.shape != gt_tensor.shape:
                        output = F.interpolate(output, size=(gt_tensor.shape[2], gt_tensor.shape[3]), mode='bilinear')
                    if input_blind.shape != gt_tensor.shape:
                        input_blind = F.interpolate(input_blind, size=(gt_tensor.shape[2], gt_tensor.shape[3]),
                                                    mode='bilinear')
                    comparison = torch.cat([input_blind, output, gt_tensor], dim=3)
                else:
                    comparison = torch.cat([input_blind, output], dim=3)

                triple_dir = os.path.join(save_triple, rel_dir) if rel_dir else save_triple
                os.makedirs(triple_dir, exist_ok=True)
                torchvision.utils.save_image(comparison, os.path.join(triple_dir, f"triple_{current_frame_name}"))

                if (idx + 1) % 10 == 0:
                    print(f"进度: {idx + 1}/{len(dataloader)} | 正在保存: {current_frame_name}")

            if current_group is not None:
                eval_group_csv(current_group)

    def test_quantitative_result(self, gt_dir, output_dir, image_border, group_name=None, csv_subdir=None,
                                 write_split_csv=True, write_summary_csv=True):
        from common.utils import TestReport
        report = TestReport()

        def load_blind_coords(csv_path):

            if not os.path.exists(csv_path):
                return None
            coords = []
            with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or 'x' not in reader.fieldnames or 'y' not in reader.fieldnames:
                    return None
                for row in reader:
                    try:
                        coords.append((int(float(row['x'])), int(float(row['y']))))
                    except Exception:
                        continue
            if len(coords) == 0:
                return None
            arr = np.unique(np.array(coords, dtype=np.int32), axis=0)
            return arr

        def load_flash_map(csv_path):


            if not os.path.exists(csv_path):
                return {}
            flash_map = {}
            with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or 'frame_name' not in reader.fieldnames or 'x' not in reader.fieldnames or 'y' not in reader.fieldnames:
                    return {}
                for row in reader:
                    try:
                        fname = os.path.basename(row['frame_name'])
                        x = int(float(row['x']))
                        y = int(float(row['y']))
                    except Exception:
                        continue
                    flash_map.setdefault(fname, set()).add((x, y))

            # convert sets to lists for deterministic iteration
            for k in list(flash_map.keys()):
                flash_map[k] = list(flash_map[k])
            return flash_map

        def natural_sort_key(s):
            return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


        out_records = []
        for root, _, files in os.walk(output_dir):
            for f in files:
                if not f.endswith('.png'):
                    continue
                out_path = os.path.join(root, f)
                rel_path = os.path.relpath(out_path, output_dir).replace('\\', '/')
                seq = rel_path.split('/')[0] if '/' in rel_path else (group_name or '')
                out_records.append({
                    'out_path': out_path,
                    'img_name': f,
                    'rel_path': rel_path,
                    'seq': seq,
                })
        out_records = sorted(out_records, key=lambda r: natural_sort_key(r['rel_path']))

        seq_records = {}
        for rec in out_records:
            seq_records.setdefault(rec['seq'] or 'root', []).append(rec)


        gt_rel_map, gt_name_map = {}, {}
        for root, _, files in os.walk(gt_dir):
            for f in files:
                if not f.endswith('.png'):
                    continue
                p = os.path.join(root, f)
                rel = os.path.relpath(p, gt_dir).replace('\\', '/')
                gt_rel_map[rel] = p
                gt_name_map.setdefault(f, []).append(p)

        input_root = os.path.join(self.config.dataset_path, 'test_blur')
        input_rel_map, input_name_map = {}, {}
        if os.path.exists(input_root):
            for root, _, files in os.walk(input_root):
                for f in files:
                    if not f.endswith('.png'):
                        continue
                    p = os.path.join(root, f)
                    rel = os.path.relpath(p, input_root).replace('\\', '/')
                    input_rel_map[rel] = p
                    input_name_map.setdefault(f, []).append(p)


        mask_root = os.path.join(self.config.dataset_path, 'test_mask')
        legacy_mask_csv = getattr(
            self.config,
            'test_mask_csv',
            os.path.join(self.config.dataset_path, 'test_mask', '001', 'blind_pixel_coords.csv')
        )
        seq_mask_cache = {}

        def resolve_seq_masks(seq_name):
            key = seq_name or '__root__'
            if key in seq_mask_cache:
                return seq_mask_cache[key]

            if seq_name:
                blind_csv = os.path.join(mask_root, seq_name, 'blind_pixel_coords.csv')
                flash_csv = os.path.join(mask_root, seq_name, 'flash_pixel_coords.csv')
            else:
                blind_csv = legacy_mask_csv
                flash_csv = os.path.join(os.path.dirname(legacy_mask_csv), 'flash_pixel_coords.csv')

            seq_mask_cache[key] = {
                'blind_csv': blind_csv,
                'blind_coords': load_blind_coords(blind_csv),
                'flash_map': load_flash_map(flash_csv)
            }
            return seq_mask_cache[key]

        def resolve_by_name(name_map, img_name, seq_hint):
            candidates = name_map.get(img_name, [])
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1 and seq_hint:
                for c in candidates:
                    rel = os.path.relpath(c, gt_dir if name_map is gt_name_map else input_root).replace('\\', '/')
                    if rel.split('/')[0] == seq_hint:
                        return c
            return None

        save_blind_dir = os.path.join(self.config.save_dir, 'blind_eval', csv_subdir) if csv_subdir else os.path.join(self.config.save_dir, 'blind_eval')
        os.makedirs(save_blind_dir, exist_ok=True)
        total_per_image_logs = []
        total_seq_logs = {}
        total_seq_stats = {}
        total_blind_abs_sum = 0.0
        total_blind_sq_sum = 0.0
        total_blind_abs_in_sum = 0.0
        total_blind_sq_in_sum = 0.0
        total_blind_pix_sum = 0
        save_blind_csv = os.path.join(save_blind_dir, 'test_blind_metrics.csv')

        keys = [
            'image', 'seq', 'psnr', 'ssim',
            'blind_mae', 'blind_rmse', 'blind_psnr',
            'blind_mae_input', 'blind_mae_gain_abs', 'blind_mae_gain_pct', 'blind_count'
        ]
        summary_keys = [
            'seq', 'images', 'blind_count',
            'blind_mae', 'blind_rmse', 'blind_psnr',
            'input_blind_mae', 'input_blind_psnr',
            'blind_mae_gain_abs', 'blind_mae_gain_pct'
        ]

        print(f"===> 开始定量打分，准备比对 {len(out_records)} 张图片...")
        for seq_name in sorted(seq_records.keys(), key=natural_sort_key):
            seq_recs = sorted(seq_records[seq_name], key=lambda r: natural_sort_key(r['rel_path']))
            seq_logs = []
            seq_stats = {
                'blind_abs_sum': 0.0,
                'blind_sq_sum': 0.0,
                'blind_abs_in_sum': 0.0,
                'blind_sq_in_sum': 0.0,
                'blind_pix_sum': 0,
            }

            for rec in seq_recs:
                img_name = rec['img_name']
                rel_name = rec['rel_path']
                out_path = rec['out_path']
                seq_hint = '' if seq_name == 'root' else seq_name

                gt_path = gt_rel_map.get(rel_name)
                if gt_path is None and seq_hint:
                    gt_path = gt_rel_map.get(f"{seq_hint}/{img_name}")
                if gt_path is None:
                    gt_path = resolve_by_name(gt_name_map, img_name, seq_hint)

                if not (gt_path and os.path.exists(out_path)):
                    continue

                out_img = cv2.imread(out_path, cv2.IMREAD_GRAYSCALE)
                gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                if gt_img is None or out_img is None:
                    continue

                if out_img.shape != gt_img.shape:
                    out_img = cv2.resize(out_img, (gt_img.shape[1], gt_img.shape[0]))

                report.update_metric(gt_img, out_img, rel_name)
                full_psnr = float(report.total_rgb_psnr[-1])
                full_ssim = float(report.total_ssim[-1])

                row = {
                    'image': rel_name,
                    'seq': seq_name,
                    'psnr': full_psnr,
                    'ssim': full_ssim,
                    'blind_mae': None,
                    'blind_rmse': None,
                    'blind_psnr': None,
                    'blind_mae_input': None,
                    'blind_mae_gain_abs': None,
                    'blind_mae_gain_pct': None,
                    'blind_count': 0,
                }

                merged_coords = []
                h, w = gt_img.shape[:2]
                seq_mask = resolve_seq_masks(seq_hint)
                blind_coords = seq_mask['blind_coords']
                flash_map = seq_mask['flash_map']

                if blind_coords is not None:
                    x = blind_coords[:, 0]
                    y = blind_coords[:, 1]
                    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    if np.any(valid):
                        merged_coords.extend(list(zip(x[valid].tolist(), y[valid].tolist())))

                frame_flash = flash_map.get(img_name, []) if flash_map else []
                for (fx, fy) in frame_flash:
                    if 0 <= fx < w and 0 <= fy < h:
                        merged_coords.append((fx, fy))

                if len(merged_coords) > 0:
                    coords_arr = np.unique(np.array(merged_coords, dtype=np.int32), axis=0)
                    if coords_arr.size > 0:
                        x = coords_arr[:, 0]
                        y = coords_arr[:, 1]
                        gt_vals = gt_img[y, x].astype(np.float64)
                        out_vals = out_img[y, x].astype(np.float64)
                        err = out_vals - gt_vals

                        blind_abs = np.abs(err)
                        blind_sq = err ** 2

                        blind_abs_sum = float(blind_abs.sum())
                        blind_sq_sum = float(blind_sq.sum())
                        blind_count = int(len(err))

                        seq_stats['blind_abs_sum'] += blind_abs_sum
                        seq_stats['blind_sq_sum'] += blind_sq_sum
                        seq_stats['blind_pix_sum'] += blind_count
                        total_blind_abs_sum += blind_abs_sum
                        total_blind_sq_sum += blind_sq_sum
                        total_blind_pix_sum += blind_count

                        in_path = input_rel_map.get(rel_name)
                        if in_path is None and seq_hint:
                            in_path = input_rel_map.get(f"{seq_hint}/{img_name}")
                        if in_path is None:
                            in_path = resolve_by_name(input_name_map, img_name, seq_hint)

                        in_mae = None
                        if in_path and os.path.exists(in_path):
                            in_img = cv2.imread(in_path, cv2.IMREAD_GRAYSCALE)
                            if in_img is not None:
                                if in_img.shape != gt_img.shape:
                                    in_img = cv2.resize(in_img, (gt_img.shape[1], gt_img.shape[0]))
                                in_vals = in_img[y, x].astype(np.float64)
                                in_err = in_vals - gt_vals
                                in_abs = np.abs(in_err)
                                in_sq = in_err ** 2
                                in_abs_sum = float(in_abs.sum())
                                in_sq_sum = float(in_sq.sum())
                                total_blind_abs_in_sum += in_abs_sum
                                total_blind_sq_in_sum += in_sq_sum
                                seq_stats['blind_abs_in_sum'] += in_abs_sum
                                seq_stats['blind_sq_in_sum'] += in_sq_sum
                                in_mae = float(in_abs.mean())

                        row.update({
                            'blind_mae': float(blind_abs.mean()),
                            'blind_rmse': float(np.sqrt(blind_sq.mean())),
                            'blind_psnr': float(10.0 * np.log10((255.0 * 255.0) / max(float(blind_sq.mean()), 1e-12))),
                            'blind_mae_input': in_mae,
                            'blind_count': blind_count,
                        })
                        if in_mae is not None:
                            row['blind_mae_gain_abs'] = in_mae - row['blind_mae']
                            row['blind_mae_gain_pct'] = 100.0 * row['blind_mae_gain_abs'] / (in_mae + 1e-12)

                seq_logs.append(row)
                total_per_image_logs.append(row)

            total_seq_logs[seq_name] = seq_logs
            total_seq_stats[seq_name] = seq_stats

            if write_split_csv and len(seq_logs) > 0:
                seq_label = seq_name or 'root'
                seq_csv = os.path.join(save_blind_dir, f"test_blind_metrics_{seq_label}.csv")
                with open(seq_csv, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=keys)
                    writer.writeheader()
                    for row in seq_logs:
                        writer.writerow(row)
                print(f"Per-seq metrics saved to: {seq_csv}")

        report.print_final_result()

        if len(total_per_image_logs) > 0:
            with open(save_blind_csv, 'w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for row in total_per_image_logs:
                    writer.writerow(row)
            print(f"Per-image test metrics saved to: {save_blind_csv}")

            if write_summary_csv:
                summary_csv = os.path.join(save_blind_dir, 'test_blind_summary_by_seq.csv')
                with open(summary_csv, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=summary_keys)
                    writer.writeheader()
                    for seq_name in sorted(total_seq_logs.keys(), key=natural_sort_key):
                        st = total_seq_stats.get(seq_name, {})
                        pix = int(st.get('blind_pix_sum', 0))
                        row = {
                            'seq': seq_name,
                            'images': len(total_seq_logs.get(seq_name, [])),
                            'blind_count': pix,
                            'blind_mae': None,
                            'blind_rmse': None,
                            'blind_psnr': None,
                            'input_blind_mae': None,
                            'input_blind_psnr': None,
                            'blind_mae_gain_abs': None,
                            'blind_mae_gain_pct': None,
                        }
                        if pix > 0:
                            mae = st['blind_abs_sum'] / pix
                            mse = st['blind_sq_sum'] / pix
                            row['blind_mae'] = float(mae)
                            row['blind_rmse'] = float(np.sqrt(mse))
                            row['blind_psnr'] = float(10.0 * np.log10((255.0 * 255.0) / max(mse, 1e-12)))
                            if st['blind_abs_in_sum'] > 0:
                                in_mae = st['blind_abs_in_sum'] / pix
                                in_mse = st['blind_sq_in_sum'] / pix
                                row['input_blind_mae'] = float(in_mae)
                                row['input_blind_psnr'] = float(10.0 * np.log10((255.0 * 255.0) / max(in_mse, 1e-12)))
                                row['blind_mae_gain_abs'] = float(in_mae - mae)
                                row['blind_mae_gain_pct'] = float(100.0 * row['blind_mae_gain_abs'] / (in_mae + 1e-12))
                        writer.writerow(row)
                print(f"Per-seq summary saved to: {summary_csv}")

        if total_blind_pix_sum > 0:
            blind_mae = total_blind_abs_sum / total_blind_pix_sum
            blind_mse = total_blind_sq_sum / total_blind_pix_sum
            blind_rmse = float(np.sqrt(blind_mse))
            blind_psnr = float(10.0 * np.log10((255.0 * 255.0) / max(blind_mse, 1e-12)))

            print("===> Blind-Pixel Focused Metrics")
            print(f"MaskRoot: {mask_root}")
            print(f"BlindCount(total sampled): {total_blind_pix_sum}")
            print(f"Blind MAE: {blind_mae:.6f} | Blind RMSE: {blind_rmse:.6f} | Blind PSNR: {blind_psnr:.3f}")

            if total_blind_abs_in_sum > 0:
                blind_mae_in = total_blind_abs_in_sum / total_blind_pix_sum
                blind_mse_in = total_blind_sq_in_sum / total_blind_pix_sum
                blind_psnr_in = float(10.0 * np.log10((255.0 * 255.0) / max(blind_mse_in, 1e-12)))
                gain_abs = blind_mae_in - blind_mae
                gain_pct = 100.0 * gain_abs / (blind_mae_in + 1e-12)
                print(
                    f"Input Blind MAE: {blind_mae_in:.6f} | Input Blind PSNR: {blind_psnr_in:.3f} | "
                    f"MAE Gain: {gain_abs:.6f} ({gain_pct:.2f}%)"
                )

            if len(total_per_image_logs) > 0:
                print(f"Blind per-image metrics saved to: {save_blind_csv}")

    def _build_checkpoint_dict(self, epoch):

        save_dict = {
            'epoch': epoch,
            'model_D_state_dict': self.model.degradation_learning_network.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'scheduler_D_state_dict': self.scheduler_D.state_dict() if hasattr(self, 'scheduler_D') else None,


            'best_psnr': float(self.best_psnr),
            'best_blind_psnr': float(self.best_blind_psnr),
            'best_blind_l1': float(self.best_blind_l1),


            'best_alignment_l1': float(self.best_alignment_l1),


            'best_combined_score': float(self.best_combined_score),
            'global_step': self.global_step,
            'scaler_state_dict': self.scaler.state_dict() if getattr(self, 'scaler', None) is not None else None,


            'amp_state': {
                'overflow_streak': int(self.overflow_streak),
                'skipped_non_finite': int(self.skipped_non_finite),
                'force_fp32_steps': int(self.force_fp32_steps),
                'last_lr_decay_step': int(self.last_lr_decay_step),
                'last_overflow_log_step': int(self.last_overflow_log_step),
            },
        }
        if self.config.stage == 2:
            save_dict.update({
                'model_R_state_dict': self.model.restoration_network.state_dict(),
                'optimizer_R_state_dict': self.optimizer_R.state_dict(),
                'optimizer_detect_state_dict': self.optimizer_detect.state_dict(),
                'scheduler_R_state_dict': self.scheduler_R.state_dict() if hasattr(self, 'scheduler_R') else None,
            })
        return save_dict

    def save_checkpoint(self, epoch, tag='latest'):
        save_dict = self._build_checkpoint_dict(epoch)
        torch.save(save_dict, os.path.join(self.checkpoint_path, f'{tag}.pt'))
        print(f"[*] Checkpoint saved: {self.checkpoint_path}/{tag}.pt  (epoch={epoch})")

    def save_best_model(self, epoch):
        save_dict = self._build_checkpoint_dict(epoch)
        torch.save(save_dict, os.path.join(self.checkpoint_path, 'model_best.pt'))

    def save_best_model_tagged(self, epoch, tag):
        save_dict = self._build_checkpoint_dict(epoch)
        torch.save(save_dict, os.path.join(self.checkpoint_path, f'model_best_{tag}.pt'))

    def _maybe_print_align_grad_diag(self):


        if not (self.config.stage == 1
                and float(getattr(self.config, 'stage1_recon_loss_weight', 1.0)) == 0.0
                and not self._align_grad_diag_done):
            return
        self._align_grad_diag_done = True

        dnet = self.model.degradation_learning_network
        named = dict(dnet.named_parameters())
        groups = [
            ('feature_extractor', 'feature_extractor.'),
            ('MMAR_blocks(总)', 'MMAR_blocks.'),
            ('  └ conv_f(运动精炼)', 'MMAR_blocks.0.conv_f.'),


            ('  └ rdb_KD(BRNet 专用)', 'MMAR_blocks.0.rdb_KD.'),
            ('  └ conv_KD(BRNet 专用)', 'MMAR_blocks.0.conv_KD.'),
            ('f_conv(流头)', 'f_conv.'),
            ('d_conv(KD/degradation)', 'd_conv.'),
            ('a_conv(anchor/D_TA)', 'a_conv.'),
        ]
        print('[AlignGradDiag] stage1_recon_loss_weight = 0 —— 首步反向后的梯度分布（只读诊断）:')
        nonfinite_total = 0
        for label, prefix in groups:
            n = n_with = 0
            tot = 0.0
            for name, p in named.items():
                if not name.startswith(prefix):
                    continue
                n += 1
                g = p.grad
                if g is None:
                    continue
                n_with += 1
                if not torch.isfinite(g).all():
                    nonfinite_total += 1
                tot += float(g.detach().abs().sum())
            state = '有梯度' if tot > 0 else ('无梯度(0/None)' if n else '(无此参数)')
            print(f'[AlignGradDiag]   {label:24s} params={n:3d} with_grad={n_with:3d} '
                  f'Σ|g|={tot:.4e}  {state}')
        print('[AlignGradDiag] 期望：f_conv / conv_f 有梯度(HR 对齐)；a_conv 有梯度(D_TA)；'
              'feature_extractor 有梯度(经 D_TA 的 F 通路)。')
        print('[AlignGradDiag]       d_conv 应为**无梯度** —— BDNet 里对 KD 的监督只有 recon，'
              '已被 weight=0 精确切断（rdb_KD/conv_KD 属 BRNet 的 is_DA 分支，BDNet 里不存在）。')
        print(f'[AlignGradDiag] 非有限梯度参数数 = {nonfinite_total}；'
              f'{"!! 发现 NaN/Inf" if nonfinite_total else "未发现 NaN/Inf"}')

    def _freeze_base_for_deg_offset_probe(self):


        dnet = self.model.degradation_learning_network
        if getattr(dnet, 'deg_offset_head', None) is None:
            raise RuntimeError(
                '[DegOffset Probe] 打开了 stage1_deg_offset_freeze_base，但 BDNet 里没有 '
                'deg_offset_head —— 请同时打开 [network] stage1_deg_offset_enabled=True 且 stage=1')
        all_named = list(dnet.named_parameters())
        for p in dnet.parameters():
            p.requires_grad = False
        for p in dnet.deg_offset_head.parameters():
            p.requires_grad = True

        trainable = [(n, p) for n, p in dnet.named_parameters() if p.requires_grad]
        print(f'[DegOffset Probe] trainable parameter tensors = {len(trainable)} / {len(all_named)}')
        print(f'[DegOffset Probe] trainable parameters = {sum(p.numel() for _, p in trainable)}')
        for n, p in trainable:
            print(f'[DegOffset Probe]   trainable: {n}  {tuple(p.shape)}')

        illegal = [n for n, _ in trainable if not n.startswith('deg_offset_head.')]
        if illegal:
            raise RuntimeError('[DegOffset Probe] 冻结边界泄漏，以下参数仍可训练，禁止开始训练 -> '
                               + ', '.join(illegal))

    def _load_dnet_state(self, state_dict):


        if not self.stage1_deg_offset_enabled:
            load_state_compat(self.model.degradation_learning_network, state_dict)
            return
        res = load_state_compat(self.model.degradation_learning_network, state_dict, strict=False)
        allowed = 'deg_offset_head.'
        allowed_missing = [k for k in res.missing_keys if k.startswith(allowed)]
        other_missing = [k for k in res.missing_keys if not k.startswith(allowed)]
        unexpected = list(res.unexpected_keys)
        if unexpected or other_missing:
            raise RuntimeError(
                '[DegOffset Probe] checkpoint 与当前结构不兼容：'
                f'unexpected_keys={unexpected}；除 deg_offset_head.* 之外的 missing_keys={other_missing}')
        print(f'[DegOffset Probe] 加载旧结构 checkpoint：允许缺失 {len(allowed_missing)} 个 '
              f'deg_offset_head.* 键（保留 zero-init）；unexpected_keys=[]；其余权重全部命中')

    def _load_restoration_state(self, state_dict, context=''):


        if not bool(getattr(self.config, 'allow_restoration_partial_load', False)):
            load_state_compat(self.model.restoration_network, state_dict)      # strict=True
            return

        res = load_state_compat(self.model.restoration_network, state_dict, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)
        raw_allow = str(getattr(self.config, 'restoration_partial_load_allow', '') or '')
        prefixes = tuple(s.strip() for s in raw_allow.split(',') if s.strip())
        bad_missing = [k for k in missing if not (prefixes and k.startswith(prefixes))]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"[AFRN] 宽容加载被拒绝（context={context or 'n/a'}）："
                f"unexpected_keys={unexpected}；不在允许前缀 {prefixes} 内的 missing_keys={bad_missing}")
        print(f"[!] AFRN 宽容加载已启用（allow_restoration_partial_load=True, "
              f"context={context or 'n/a'}）：missing_keys={missing}（全部命中允许前缀 {prefixes}）")

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------


    #


    def _iman_lr_match_r_enabled(self):

        return bool(getattr(self.config, 'resume_iman_lr_match_r', False))

    def _check_iman_lr_match_r_preconditions(self, ckpt, mode):

        if not self._iman_lr_match_r_enabled():
            return
        if int(self.config.stage) != 2:
            raise RuntimeError(
                f"resume_iman_lr_match_r=True 只对 Stage-2 有意义（当前 stage={self.config.stage}）")
        if mode != 'resume':
            raise RuntimeError(
                f"resume_iman_lr_match_r=True 要求 resume_mode='resume'（当前 mode={mode!r}）："
                f"finetune 只加载权重，会重置 Adam 动量 / scheduler / GradScaler / global_step / "
                f"best 指标，不是严格 full-state continuation，会给单变量实验引入额外变量。")
        for _attr in ('optimizer_R', 'scheduler_D', 'scheduler_R'):
            if not hasattr(self, _attr):
                raise RuntimeError(
                    f"resume_iman_lr_match_r=True 但当前 Trainer 没有 {_attr}（Stage-2 结构不完整）")
        _missing = [k for k in ('optimizer_D_state_dict', 'optimizer_R_state_dict',
                                'scheduler_D_state_dict', 'scheduler_R_state_dict')
                    if not ckpt.get(k)]
        if _missing:
            raise RuntimeError(
                f"resume_iman_lr_match_r=True 需要完整训练状态，但 checkpoint 缺少 {_missing}；"
                f"拒绝静默 fallback —— 本实验要求严格 full-state continuation。")

    def _apply_iman_lr_match_r(self, ckpt):


        opt_D, opt_R = self.optimizer_D, self.optimizer_R
        sch_D, sch_R = self.scheduler_D, self.scheduler_R

        if len(opt_D.param_groups) != len(opt_R.param_groups):
            raise RuntimeError(
                f"optimizer_D / optimizer_R 的 param_groups 数量不一致："
                f"D={len(opt_D.param_groups)} R={len(opt_R.param_groups)}")

        def _adam_tensor_count(opt):
            return sum(1 for st in opt.state.values()
                       for v in st.values() if torch.is_tensor(v))

        _n_entries_before = len(opt_D.state)
        _n_tensors_before = _adam_tensor_count(opt_D)
        _lr_D_before = [g['lr'] for g in opt_D.param_groups]
        _lr_R_before = [g['lr'] for g in opt_R.param_groups]
        _base_D_before = list(sch_D.base_lrs)
        _base_R_before = list(sch_R.base_lrs)


        for _g_d, _g_r in zip(opt_D.param_groups, opt_R.param_groups):
            _g_d['lr'] = _g_r['lr']


        _new_base = list(sch_R.base_lrs)
        sch_D.base_lrs = list(_new_base)

        for _i, _g_d in enumerate(opt_D.param_groups):
            if 'initial_lr' in _g_d:
                _g_d['initial_lr'] = _new_base[_i] if _i < len(_new_base) else _new_base[0]

        if hasattr(sch_D, '_last_lr'):
            sch_D._last_lr = [g['lr'] for g in opt_D.param_groups]


        _n_entries_after = len(opt_D.state)
        _n_tensors_after = _adam_tensor_count(opt_D)
        _adam_ok = (_n_entries_after == _n_entries_before
                    and _n_tensors_after == _n_tensors_before
                    and _n_entries_before > 0)

        _ep = ckpt.get('epoch', None)
        _next_ep = f'E{int(_ep) + 2}' if _ep is not None else 'E?'
        print('[Stage2 IMAN-LR Match-R Override]')
        print(f'  checkpoint epoch: {_ep} (0 基 ⇒ 恢复后第一轮 = {_next_ep})')
        print(f'  global_step: {int(ckpt.get("global_step", 0))}')
        print('  Before override:')
        print(f'    IMAN actual LR = {_lr_D_before[0]:.6e}')
        print(f'    AFRN actual LR = {_lr_R_before[0]:.6e}')
        print(f'    IMAN scheduler base_lr = {_base_D_before[0]:.6e}')
        print(f'    AFRN scheduler base_lr = {_base_R_before[0]:.6e}')
        print('  After override:')
        print(f'    IMAN actual LR = {opt_D.param_groups[0]["lr"]:.6e}')
        print(f'    AFRN actual LR = {opt_R.param_groups[0]["lr"]:.6e}')
        print(f'    IMAN scheduler base_lr = {sch_D.base_lrs[0]:.6e}')
        print(f'    AFRN scheduler base_lr = {sch_R.base_lrs[0]:.6e}')
        print(f'  scheduler_D.last_epoch = {sch_D.last_epoch}')
        print(f'  scheduler_R.last_epoch = {sch_R.last_epoch}')
        print(f'  LR_D/LR_R: {_lr_D_before[0] / _lr_R_before[0]:.4f} -> '
              f'{opt_D.param_groups[0]["lr"] / opt_R.param_groups[0]["lr"]:.4f}')
        print(f'  Adam_D state preserved: {"YES" if _adam_ok else "NO"} '
              f'(state entries {_n_entries_before}->{_n_entries_after}, '
              f'tensors {_n_tensors_before}->{_n_tensors_after})')


        if [g['lr'] for g in opt_D.param_groups] != [g['lr'] for g in opt_R.param_groups]:
            raise RuntimeError('IMAN-LR 对齐失败：override 后 optimizer_D 的 LR != optimizer_R')
        if list(sch_D.base_lrs) != list(sch_R.base_lrs):
            raise RuntimeError('IMAN-LR 对齐失败：override 后 scheduler_D.base_lrs != scheduler_R.base_lrs')
        if sch_D.last_epoch != sch_R.last_epoch:
            raise RuntimeError(
                f'IMAN-LR 对齐失败：scheduler_D.last_epoch={sch_D.last_epoch} != '
                f'scheduler_R.last_epoch={sch_R.last_epoch}')
        if not _adam_ok:
            raise RuntimeError('IMAN-LR 对齐后 optimizer_D 的 Adam state 数量发生变化，已中止')
        print('  checks: IMAN actual LR == AFRN actual LR  : OK')
        print('          IMAN scheduler base == AFRN base  : OK')
        print('          scheduler_D.last_epoch == R       : OK')

    def _load_training_file(self, path):
        if getattr(self.config, 'ipt_experiment_id', '') == 'exp07_trcm_full':
            # Exp07 serializes RNG state as primitives, including on resume.
            return torch.load(path, map_location='cpu', weights_only=True)
        if getattr(self.config, 'ablation_mode', 'full') in ('point_sampling', 'without_explicit_differences'):
            # Trusted local checkpoints contain NumPy RNG state. Remap CUDA devices on resume.
            return torch.load(path, map_location='cpu', weights_only=False)
        return torch.load(path)

    def load_checkpoint(self, path=None, mode='resume'):


        self.resume_state_restored = False

        def _restore(ckpt):


            self._check_iman_lr_match_r_preconditions(ckpt, mode)


            self._load_dnet_state(ckpt['model_D_state_dict'])
            if self.config.stage == 2 and 'model_R_state_dict' in ckpt:
                self._load_restoration_state(ckpt['model_R_state_dict'],
                                             context=f"resume:{os.path.basename(path or '')}")

            if mode == 'finetune':


                print("[*] Finetune 模式：只加载模型权重（优化器/调度器/GradScaler/best 指标均不继承，"
                      "从 epoch 0 起按当前 cfg 的余弦窗口重新开始）")
                return -1

            has_opt_d = bool(ckpt.get('optimizer_D_state_dict'))
            if has_opt_d:
                self.optimizer_D.load_state_dict(ckpt['optimizer_D_state_dict'])
            if hasattr(self, 'scheduler_D') and ckpt.get('scheduler_D_state_dict'):
                self.scheduler_D.load_state_dict(ckpt['scheduler_D_state_dict'])
            if self.config.stage == 2 and 'model_R_state_dict' in ckpt:
                if ckpt.get('optimizer_R_state_dict'):
                    self.optimizer_R.load_state_dict(ckpt['optimizer_R_state_dict'])
                if hasattr(self, 'optimizer_detect') and ckpt.get('optimizer_detect_state_dict'):
                    self.optimizer_detect.load_state_dict(ckpt['optimizer_detect_state_dict'])
                if hasattr(self, 'scheduler_R') and ckpt.get('scheduler_R_state_dict'):
                    self.scheduler_R.load_state_dict(ckpt['scheduler_R_state_dict'])


            for _name, _pol in getattr(self, '_sched_policy', {}).items():
                _sch = getattr(self, _name, None)
                if _sch is None:
                    continue
                for _k, _v in _pol.items():
                    setattr(_sch, _k, _v)


            if self._iman_lr_match_r_enabled():
                self._apply_iman_lr_match_r(ckpt)

            if not has_opt_d:

                for pg in self.optimizer_D.param_groups:
                    pg['lr'] = self.config.lr
                if hasattr(self, 'optimizer_R'):
                    for pg in self.optimizer_R.param_groups:
                        pg['lr'] = self.config.lr
                if hasattr(self, 'optimizer_detect'):
                    detect_lr = float(getattr(self.config, 'detect_lr', 0.001))
                    for pg in self.optimizer_detect.param_groups:
                        pg['lr'] = detect_lr
                print("[!] checkpoint 未包含优化器状态，LR 回落为当前 cfg 初值")
                return ckpt.get('epoch', 0)


            lr_d = self.optimizer_D.param_groups[0]['lr']
            lr_str = f"D={lr_d:.3e}"
            if hasattr(self, 'optimizer_R'):
                lr_str += f" R={self.optimizer_R.param_groups[0]['lr']:.3e}"

            if 'best_psnr' in ckpt:
                self.best_psnr = float(ckpt['best_psnr'])
                self.best_blind_psnr = float(ckpt['best_blind_psnr'])
                self.best_blind_l1 = float(ckpt['best_blind_l1'])

                self.best_alignment_l1 = float(ckpt.get('best_alignment_l1', float('inf')))


                self.best_combined_score = float(ckpt.get('best_combined_score', float('-inf')))
                best_str = (f"best_psnr={self.best_psnr:.3f} "
                            f"best_blindpsnr={self.best_blind_psnr:.3f}")
            else:
                best_str = "无（旧格式 checkpoint）"
                print("[!] 该 checkpoint 未保存历史 best 指标，恢复后第一轮验证可能被误判为 New Best；"
                      "如需严格续训请使用本版本保存的 latest.pt")
            self.global_step = int(ckpt.get('global_step', 0))
            if ckpt.get('scaler_state_dict'):
                try:
                    self.scaler.load_state_dict(ckpt['scaler_state_dict'])
                except Exception as e:
                    print(f"[!] GradScaler 状态恢复失败（忽略，按 cfg 初值继续）: {e}")

            amp_state = ckpt.get('amp_state') or {}
            if amp_state:
                self.overflow_streak = int(amp_state.get('overflow_streak', self.overflow_streak))
                self.skipped_non_finite = int(amp_state.get('skipped_non_finite', self.skipped_non_finite))
                self.force_fp32_steps = int(amp_state.get('force_fp32_steps', self.force_fp32_steps))
                self.last_lr_decay_step = int(amp_state.get('last_lr_decay_step', self.last_lr_decay_step))
                self.last_overflow_log_step = int(amp_state.get('last_overflow_log_step', self.last_overflow_log_step))
            self.resume_state_restored = True
            print(f"[*] Resume 模式：LR 沿用中断前实际值 {lr_str}，global_step={self.global_step}，{best_str}")
            return ckpt.get('epoch', 0)

        if path:
            ckpt = self._load_training_file(path)
            epoch = _restore(ckpt)
            if epoch < 0:
                print(f"[*] Loaded weights from {path}（不继承训练状态，从 epoch 0 开始）")
            else:
                print(f"[*] Resumed from {path} at epoch {epoch}")
            return epoch
        latest_path = os.path.join(self.checkpoint_path, 'latest.pt')
        if os.path.exists(latest_path):
            ckpt = torch.load(latest_path)
            return _restore(ckpt)
        return -1


    CKPT_STRATEGY_FILES = {
        'blindpsnr': ('model_best_blindpsnr.pt', 'model_best_psnr.pt', 'model_best.pt'),
        'psnr': ('model_best_psnr.pt', 'model_best_blindpsnr.pt', 'model_best.pt'),
        'combined': ('model_best_combined.pt', 'model_best_psnr.pt',
                     'model_best_blindpsnr.pt', 'model_best.pt'),
        'joint': ('model_best.pt', 'model_best_psnr.pt', 'model_best_blindpsnr.pt'),
        'blockv1_trc': ('model_best_blockv1_trc.pt', 'model_best_psnr.pt',
                        'model_best_blindpsnr.pt', 'model_best.pt'),
    }

    def load_best_model(self, prefer_blind=True, strategy=None):


        if strategy is None:
            strategy = str(getattr(self.config, 'test_checkpoint_strategy', 'blindpsnr') or 'blindpsnr')
            if not prefer_blind:

                strategy = 'joint'
        if strategy not in self.CKPT_STRATEGY_FILES:
            raise ValueError(f"未知的 test_checkpoint_strategy={strategy!r}，"
                             f"可选 {sorted(self.CKPT_STRATEGY_FILES)}")
        order = self.CKPT_STRATEGY_FILES[strategy]
        for tag in order:
            p = os.path.join(self.checkpoint_path, tag)
            if os.path.exists(p):
                ckpt = torch.load(p)
                self._load_dnet_state(ckpt['model_D_state_dict'])
                if self.config.stage == 2:
                    self._load_restoration_state(ckpt['model_R_state_dict'], context=f'load_best_model:{tag}')
                print(f"[*] Loaded Best Model (strategy={strategy}, file={tag}, "
                      f"epoch {ckpt.get('epoch', '?')})")
                return
        raise FileNotFoundError(
            f"策略 {strategy} 下没有任何可用的 best checkpoint（找过 {order}）: {self.checkpoint_path}")

    def load_best_stage1_model(self):


        explicit_ckpt = str(getattr(self.config, 'stage1_pretrained_checkpoint', '') or '')
        if explicit_ckpt:
            if not os.path.exists(explicit_ckpt):
                raise FileNotFoundError(
                    f"stage1_pretrained_checkpoint 指向的文件不存在: {explicit_ckpt}")
            ckpt = self._load_training_file(explicit_ckpt)
            load_state_compat(self.model.degradation_learning_network, ckpt['model_D_state_dict'])
            print(f"[*] Loaded Stage 1 BDNet from stage1_pretrained_checkpoint: {explicit_ckpt}")
            return

        # Prefer explicit stage1_pretrained_dir so Stage2 can save to a new folder safely.
        if getattr(self.config, 'stage1_pretrained_dir', ''):
            stage1_path = os.path.join(self.config.stage1_pretrained_dir, 'model_stage1')
        else:
            stage1_path = self.checkpoint_path.replace('stage2', 'stage1')
        best_path = os.path.join(stage1_path, 'model_best_psnr.pt')
        if not os.path.exists(best_path):
            best_path = os.path.join(stage1_path, 'model_best.pt')
        ckpt = torch.load(best_path)
        load_state_compat(self.model.degradation_learning_network, ckpt['model_D_state_dict'])
        print(f"[*] Loaded Stage 1 Best BDNet from {best_path}")
