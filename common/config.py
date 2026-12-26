import os
import configparser


class Config:
    def __init__(self, config_path):
        parser = configparser.ConfigParser()

        with open(config_path, 'r', encoding='utf-8') as f:
            parser.read_file(f)

        # experiment
        self.seed = int(parser.get('experiment', 'seed'))

        # training
        self.dataset_path = parser.get('training', 'dataset_path')
        self.save_dir = parser.get('training', 'save_dir')
        # Optional: keep Stage1 loading path independent from current save_dir.
        # Useful when starting a new Stage2 run in a separate folder.
        self.stage1_pretrained_dir = parser.get('training', 'stage1_pretrained_dir', fallback='')


        self.stage1_pretrained_checkpoint = parser.get('training', 'stage1_pretrained_checkpoint',
                                                       fallback='')
        self.stage = int(parser.get('training', 'stage'))
        self.log_dir = parser.get('training', 'log_dir')
        self.log_dir = os.path.join(self.save_dir, f'stage{self.stage}_{self.log_dir}')

        self.nThreads = int(parser.get("training", "nThreads"))
        self.num_epochs = int(parser.get("training", "num_epochs"))
        self.lr = float(parser.get("training", "lr"))


        self.lr_D = float(parser.get("training", "lr_D", fallback=self.lr))
        self.lr_R = float(parser.get("training", "lr_R", fallback=self.lr))
        # Optional one-shot LR switch: keep one-command training from start to finish.
        self.lr_drop_epoch = int(parser.get("training", "lr_drop_epoch", fallback="-1"))
        self.lr_after_drop = float(parser.get("training", "lr_after_drop", fallback="0"))
        # Dynamic LR mode: keep base LR before drop epoch, then decay automatically (cosine) afterwards.
        self.lr_dynamic_after_drop = parser.getboolean("training", "lr_dynamic_after_drop", fallback=False)
        self.dynamic_min_lr = float(parser.get("training", "dynamic_min_lr", fallback="1e-6"))
        self.batch_size = int(parser.get('training', 'batch_size'))
        self.patch_size = int(parser.get('training', 'patch_size'))
        self.finetuning = (parser.get('training', 'finetuning') == 'True')
        self.save_train_img = (parser.get('training', 'save_train_img') == 'True')

        self.scale = int(parser.get('training', 'scale'))
        self.num_seq = int(parser.get('training', 'num_seq'))


        self.stage1_recon_detach_fy = parser.getboolean("training", "stage1_recon_detach_fy",
                                                        fallback=False)


        self.stage1_recon_fixed_confidence = parser.getboolean("training", "stage1_recon_fixed_confidence",
                                                               fallback=False)


        self.stage1_deg_offset_freeze_base = parser.getboolean("training", "stage1_deg_offset_freeze_base",
                                                               fallback=False)


        #   w * mean_{nonblind}( |ΔD| )


        self.stage1_deg_offset_nonblind_weight = float(
            parser.get("loss", "stage1_deg_offset_nonblind_weight", fallback="0.0"))


        #     total_loss = w * recon_loss + hr_warping_loss + D_TA_loss


        self.stage1_recon_loss_weight = float(parser.get("loss", "stage1_recon_loss_weight", fallback="1.0"))


        #   psnr      → model_best_psnr.pt


        self.test_checkpoint_strategy = parser.get('training', 'test_checkpoint_strategy',
                                                   fallback='blindpsnr').strip().lower()
        valid_test_checkpoint_strategies = {'blindpsnr', 'psnr', 'combined', 'joint',
                                            'blockv1_trc'}
        if self.test_checkpoint_strategy not in valid_test_checkpoint_strategies:
            raise ValueError(
                f"Invalid test_checkpoint_strategy="
                f"{self.test_checkpoint_strategy!r}; "
                f"expected one of "
                f"{sorted(valid_test_checkpoint_strategies)}"
            )


        self.allow_restoration_partial_load = parser.getboolean(
            'training', 'allow_restoration_partial_load', fallback=False)
        self.restoration_partial_load_allow = parser.get(
            'training', 'restoration_partial_load_allow', fallback='')


        self.freeze_iman = parser.getboolean('training', 'freeze_iman', fallback=False)
        self.freeze_detector = parser.getboolean('training', 'freeze_detector', fallback=False)

        # --- Loss weights: centralized in [loss] section for easy tuning ---
        # These weights are used to compose total_loss in training stage.
        self.lr_warping_loss_weight = float(parser.get("loss", "lr_warping_loss_weight", fallback="0.0"))
        self.hr_warping_loss_weight = float(parser.get("loss", "hr_warping_loss_weight", fallback="0.0"))


        self.hr_warping_blind_balance = float(parser.get("loss", "hr_warping_blind_balance", fallback="0.5"))


        self.hr_supervision_core_size = int(parser.get("loss", "hr_supervision_core_size", fallback="0"))
        self.D_TA_loss_weight = float(parser.get("loss", "D_TA_loss_weight", fallback="0.0"))
        self.R_TA_loss_weight = float(parser.get("loss", "R_TA_loss_weight", fallback="0.0"))
        self.BDNet_weight = float(parser.get("loss", "BDNet_weight", fallback="0.0"))


        self.stage2_recon_loss_weight = float(
            parser.get("loss", "stage2_recon_loss_weight", fallback="1.0"))

        self.blind_mask_threshold = float(parser.get("loss", "blind_mask_threshold", fallback=parser.get("training", "blind_mask_threshold", fallback="0.08")))

        self.blind_restore_loss_weight = float(parser.get("loss", "blind_restore_loss_weight", fallback=parser.get("training", "blind_restore_loss_weight", fallback="0.2")))

        self.blind_res_loss_weight = float(parser.get("loss", "blind_res_loss_weight", fallback=parser.get("training", "blind_res_loss_weight", fallback="2.0")))
        # smart_recon parameters: previously hard-coded inside Trainer.smart_recon_loss
        self.smart_blind_l2_scale = float(parser.get("loss", "smart_blind_l2_scale", fallback="1000.0"))
        self.smart_blind_topk_frac = float(parser.get("loss", "smart_blind_topk_frac", fallback="0.005"))
        self.restoration_loss_weight = float(parser.get("loss", "restoration_loss_weight", fallback="1.0"))
        self.blind_boundary_loss_weight = float(parser.get("loss", "blind_boundary_loss_weight", fallback="1.0"))
        self.blind_gate_tv_weight = float(parser.get("loss", "blind_gate_tv_weight", fallback="0.01"))
        self.blind_gate_sparsity_weight = float(parser.get("loss", "blind_gate_sparsity_weight", fallback="0.0"))
        self.boundary_dilate = int(parser.get("loss", "boundary_dilate", fallback="3"))

        self.detect_loss_weight = float(parser.get("loss", "detect_loss_weight", fallback="0.5"))

        self.blind_res_scale = float(parser.get("fusion", "blind_res_scale", fallback="1.0"))


        self.blind_infer_threshold = float(parser.get("fusion", "blind_infer_threshold", fallback="0.08"))
        self.detect_mode = parser.get("fusion", "detect_mode", fallback="detect_gate")

        self.resume_from = parser.get("training", "resume_from", fallback="")


        self.resume_mode = parser.get("training", "resume_mode", fallback="resume").strip().lower()
        if self.resume_mode not in ('resume', 'finetune'):
            raise ValueError(
                f"配置项 [training] resume_mode = '{self.resume_mode}' 非法，只支持 'resume' 或 'finetune'"
            )


        self.resume_iman_lr_match_r = parser.getboolean(
            "training", "resume_iman_lr_match_r", fallback=False)
        self.ipt_experiment_id = parser.get("training", "ipt_experiment_id", fallback="")
        self.candidate_reliability = parser.get(
            "exp16", "candidate_reliability",
            fallback=parser.get("exp15", "candidate_reliability", fallback="geometry_only"),
        )
        if self.candidate_reliability not in (
            "geometry_only", "predicted_soft", "aux_q", "aux_v", "f_decoupled"
        ):
            raise ValueError(f"Invalid candidate_reliability={self.candidate_reliability!r}")
        self.ablation_mode = parser.get("training", "ablation_mode", fallback="full")
        self.trcm_sampling_mode = parser.get(
            "training", "trcm_sampling_mode", fallback="dense"
        ).strip().lower()
        if self.trcm_sampling_mode not in ("dense", "point_sampling"):
            raise ValueError(f"Invalid trcm_sampling_mode={self.trcm_sampling_mode!r}")
        self.trcm_explicit_differences = parser.getboolean(
            "training", "trcm_explicit_differences", fallback=True
        )
        self.reconstruction_mode = parser.get(
            "training", "reconstruction_mode", fallback="residual"
        ).strip().lower()
        if self.reconstruction_mode not in ("residual", "direct"):
            raise ValueError(f"Invalid reconstruction_mode={self.reconstruction_mode!r}")
        self.trcm_zero_motion_flow = parser.getboolean(
            "training", "trcm_zero_motion_flow", fallback=False
        )
        self.matched_control = parser.get(
            "exp16", "matched_control",
            fallback=parser.get("training", "matched_control", fallback=""),
        ).strip()
        self.checkpoint_psnr_tolerance = float(parser.get("training", "checkpoint_psnr_tolerance", fallback="1e-4"))
        self.checkpoint_blind_l1_tolerance = float(parser.get("training", "checkpoint_blind_l1_tolerance", fallback="1e-6"))

        self.gpu = parser.get("training", "gpu")

        # Performance knobs: all have safe fallbacks so old cfg files keep working.
        self.use_amp = parser.getboolean('training', 'use_amp', fallback=True)
        self.amp_dtype = parser.get('training', 'amp_dtype', fallback='fp16')
        self.cudnn_benchmark = parser.getboolean('training', 'cudnn_benchmark', fallback=True)
        self.cuda_launch_blocking = parser.getboolean('training', 'cuda_launch_blocking', fallback=False)
        self.pin_memory = parser.getboolean('training', 'pin_memory', fallback=True)
        self.persistent_workers = parser.getboolean('training', 'persistent_workers', fallback=True)
        self.prefetch_factor = int(parser.get('training', 'prefetch_factor', fallback='2'))
        # Stability knobs: keep defaults backward-compatible while allowing NaN/overflow mitigation.
        self.grad_clip_norm = float(parser.get('training', 'grad_clip_norm', fallback='0.0'))
        self.detect_lr = float(parser.get('training', 'detect_lr', fallback='0.001'))
        self.amp_init_scale = float(parser.get('training', 'amp_init_scale', fallback='65536'))
        self.amp_growth_interval = int(parser.get('training', 'amp_growth_interval', fallback='2000'))
        self.amp_backoff_factor = float(parser.get('training', 'amp_backoff_factor', fallback='0.5'))
        self.overflow_patience = int(parser.get('training', 'overflow_patience', fallback='2'))
        self.lr_overflow_decay = float(parser.get('training', 'lr_overflow_decay', fallback='0.5'))
        self.min_lr = float(parser.get('training', 'min_lr', fallback='1e-6'))
        self.overflow_lr_decay_cooldown = int(parser.get('training', 'overflow_lr_decay_cooldown', fallback='200'))
        self.overflow_log_interval = int(parser.get('training', 'overflow_log_interval', fallback='50'))
        self.amp_recovery_steps = int(parser.get('training', 'amp_recovery_steps', fallback='128'))

        # Network
        self.in_channels = int(parser.get('network', 'in_channels'))
        self.dim = int(parser.get('network', 'dim'))
        self.ds_kernel_size = int(parser.get('network', 'ds_kernel_size'))
        self.us_kernel_size = int(parser.get('network', 'us_kernel_size'))
        self.num_RDB = int(parser.get('network', 'num_RDB'))
        self.growth_rate = int(parser.get('network', 'growth_rate'))
        self.num_dense_layer = int(parser.get('network', 'num_dense_layer'))
        self.num_flow = int(parser.get('network', 'num_flow'))


        if parser.has_option('network', 'num_MMAR'):
            self.num_MMAR = int(parser.get('network', 'num_MMAR'))
        else:
            self.num_MMAR = int(parser.get('network', 'num_FMAR'))
        self.num_transformer_block = int(parser.get('network', 'num_transformer_block'))
        self.num_heads = int(parser.get('network', 'num_heads'))
        self.LayerNorm_type = parser.get('network', 'LayerNorm_type')
        self.ffn_expansion_factor = float(parser.get('network', 'ffn_expansion_factor'))
        self.bias = (parser.get('network', 'bias') == 'True')


        self.blind_kernel_size = int(parser.get('network', 'blind_kernel_size', fallback='3'))
        self.blind_dilation = int(parser.get('network', 'blind_dilation', fallback='2'))


        self.motion_bound_px = float(parser.get('network', 'motion_bound_px', fallback='0.0'))


        self.stage1_independent_conf_head = parser.getboolean('network', 'stage1_independent_conf_head',
                                                              fallback=False)


        self.stage1_deg_offset_enabled = parser.getboolean('network', 'stage1_deg_offset_enabled',
                                                           fallback=False)


        self.stage1_deg_offset_scale = float(parser.get('network', 'stage1_deg_offset_scale',
                                                       fallback='1.0'))


        self.base_alpha = float(parser.get('fusion', 'base_alpha', fallback='0.8'))

        self.base_beta = float(parser.get('fusion', 'base_beta', fallback='0.2'))


        # validation
        self.val_period = int(parser.get('validation', 'val_period'))
        self.save_val_align_vis = parser.getboolean('validation', 'save_val_align_vis', fallback=False)

        self.enable_align_metrics = parser.getboolean('validation', 'enable_align_metrics', fallback=False)
        self.align_metrics_period = int(parser.get('validation', 'align_metrics_period', fallback='1'))

        # test
        # custom_path is optional in some cfg files; keep empty when not provided.
        self.custom_path = parser.get('test', 'custom_path', fallback='')

        self.test_mask_csv = parser.get('test', 'test_mask_csv', fallback='')
        self.test_real_path = parser.get('test', 'test_real_path', fallback='./real_image_test')

        self.need_patch = (parser.get('training', 'need_patch') == 'True')
