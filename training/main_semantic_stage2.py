import argparse
import os
import sys

import torch
import numbers
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.data_blindpixel import get_dataset                        # noqa: E402
from common.utils import Train_Report as Report                       # noqa: E402
from diagnostics.probe_semantic_stage2_candidates import (            # noqa: E402
    format_line as format_cand_line, probe_candidate_metrics,
)
from diagnostics.probe_semantic_stage2_motion import probe_motion_geometry  # noqa: E402
from models.stage2_base import MGAFNet_SemanticStage2, build_from_cfg  # noqa: E402
from training.train_semantic_stage2 import Trainer_SemanticStage2     # noqa: E402


def as_python_float(v):


    if v is None:
        return None
    if torch.is_tensor(v):
        return float(v.detach().float().mean().item())
    return float(v)


def count_parameters(model):

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(config):
    global_step = 0
    train_log = Report(config.save_dir, type='train', stage=config.stage)
    val_log = Report(config.save_dir, type='val', stage=config.stage)

    train_dataloader = get_dataset(config, type='train')
    val_dataloader = get_dataset(config, type='val')

    model = MGAFNet_SemanticStage2(config=config)
    trainer = Trainer_SemanticStage2(config=config, model=model)
    print(f'num parameters: {count_parameters(model)}')

    if config.stage == 2:

        trainer.load_best_stage1_model()

    last_epoch = 0
    if config.finetuning:
        resume_path = getattr(config, 'resume_from', '')
        resume_mode = getattr(config, 'resume_mode', 'resume')
        last_epoch = trainer.load_checkpoint(resume_path if resume_path else None, mode=resume_mode)
        if last_epoch >= 0:
            if not trainer.resume_state_restored:
                if hasattr(trainer, 'scheduler_D'):
                    trainer.scheduler_D.last_epoch = last_epoch
                if hasattr(trainer, 'scheduler_R'):
                    trainer.scheduler_R.last_epoch = last_epoch
            last_epoch += 1
            global_step = trainer.global_step
        else:
            last_epoch = 0

    if (getattr(config, 'ablation_mode', 'full') in ('point_sampling', 'without_explicit_differences')
            or getattr(config, 'ipt_experiment_id', '') == 'exp07_trcm_full'):
        from ipt_experiments.stage3 import fit
        return fit(trainer, train_dataloader, val_dataloader, train_log, val_log, last_epoch)

    for epoch in range(last_epoch, config.num_epochs):
        train_log.write(f'========= Epoch {epoch + 1} of {config.num_epochs} =========')
        try:
            global_step = trainer.train(train_dataloader, train_log, global_step)
        except KeyboardInterrupt:
            print(f'\n[!] Interrupted during epoch {epoch + 1}.')
            latest_ckpt = os.path.join(trainer.checkpoint_path, 'latest.pt')
            if os.path.exists(latest_ckpt):
                print(f'[*] Latest clean checkpoint: {latest_ckpt}  (epoch {epoch - 1}, 0 基)')
            print('[*] Resume with: set finetuning=True and resume_from pointing to latest.pt')
            return

        trainer.global_step = global_step
        trainer.save_checkpoint(epoch)


        if (epoch + 1) % config.val_period == 0 or epoch == 0 or epoch == config.num_epochs - 1:

            val_result = trainer.validate(val_dataloader, val_log, epoch)


            try:
                if config.stage == 2 and hasattr(trainer.model, 'restoration_network'):
                    rn = trainer.model.restoration_network

                    alpha = float(torch.sigmoid(rn.base_alpha_param).detach().cpu().item()) if hasattr(rn, 'base_alpha_param') else float(getattr(config, 'base_alpha', 0.0))
                    beta = float(torch.sigmoid(rn.base_beta_param).detach().cpu().item()) if hasattr(rn, 'base_beta_param') else float(getattr(config, 'base_beta', 0.0))
                    blind_res_scale = float(torch.nn.functional.softplus(rn.blind_res_scale_param).detach().cpu().item()) if hasattr(rn, 'blind_res_scale_param') else float(getattr(config, 'blind_res_scale', 0.0))
                    restoration_w = float(getattr(config, 'restoration_loss_weight', 1.0))
                    blind_restore_w = float(getattr(config, 'blind_restore_loss_weight', 3.0))
                    blind_res_w = float(getattr(config, 'blind_res_loss_weight', 5.0))

                    line = (
                        f"VAL Epoch [{epoch + 1}] alpha: {alpha:.4f} | beta: {beta:.4f} | blind_res_scale: {blind_res_scale:.3f}"
                        f" | restoration_w: {restoration_w:.3f} | blind_restore_w: {blind_restore_w:.3f} | blind_res_w: {blind_res_w:.3f}"
                    )

                    try:
                        val_log.write(line)
                    except Exception:

                        print(line)
            except Exception as e:
                print(f"[!] Warning: failed to print fusion params after validation: {e}")


            if isinstance(val_result, dict):
                current_psnr = float(val_result.get('val_psnr', float('-inf')))
                current_blind_l1 = val_result.get('blind_l1', None)
                current_blind_psnr = val_result.get('blind_psnr', None)
            elif isinstance(val_result, (list, tuple)):
                current_psnr = val_result[0]
                current_blind_l1 = None
                current_blind_psnr = None
            else:
                current_psnr = val_result
                current_blind_l1 = None
                current_blind_psnr = None

            # Robust scalar conversion: accepts Python/NumPy numbers, tensors, lists, and arrays.
            # This prevents np.isinf/np.isnan from crashing when validate() returns non-scalar containers.
            if isinstance(current_psnr, numbers.Number):
                current_psnr = float(current_psnr)
            elif torch.is_tensor(current_psnr):
                current_psnr = float(current_psnr.detach().float().mean().item())
            else:
                try:
                    current_psnr = float(np.asarray(current_psnr, dtype=np.float64).mean())
                except Exception:
                    print(f"[!] Warning: Unsupported PSNR type at Epoch {epoch + 1}: {type(current_psnr)}")
                    continue


            current_blind_l1 = as_python_float(current_blind_l1)
            current_blind_psnr = as_python_float(current_blind_psnr)


            if np.isinf(current_psnr) or np.isnan(current_psnr):
                print(f"[!] Warning: Invalid PSNR detected at Epoch {epoch + 1}")
                continue

            psnr_eps = getattr(config, 'checkpoint_psnr_tolerance', 1e-4)
            blind_eps = getattr(config, 'checkpoint_blind_l1_tolerance', 1e-6)


            better_by_psnr = current_psnr > (trainer.best_psnr + psnr_eps)
            tie_on_psnr = abs(current_psnr - trainer.best_psnr) <= psnr_eps

            # Prefer higher blind_psnr as an independent criterion as well.


            better_by_blindpsnr = (
                current_blind_psnr is not None and
                (current_blind_psnr > trainer.best_blind_psnr + psnr_eps)
            )

            better_by_blindl1 = (
                tie_on_psnr and
                current_blind_psnr is None and
                current_blind_l1 is not None and
                (current_blind_l1 + blind_eps) < trainer.best_blind_l1
            )


            combined_score = None
            better_by_combined = False
            if current_blind_psnr is not None:
                combined_score = float(current_psnr) + float(current_blind_psnr)
                better_by_combined = combined_score > (trainer.best_combined_score + psnr_eps)

            # Parallel saving strategy:
            # - keep best by PSNR
            # - keep best by blind PSNR (if available)
            # This ensures we don't lose models that are specialized for blind-pixel recovery.


            psnr_saved = False
            blindpsnr_saved = False


            if better_by_psnr:
                trainer.best_psnr = current_psnr
            if better_by_blindpsnr and current_blind_psnr is not None:
                trainer.best_blind_psnr = current_blind_psnr
            if better_by_blindl1 and current_blind_l1 is not None:
                trainer.best_blind_l1 = current_blind_l1
            if better_by_combined and combined_score is not None:
                trainer.best_combined_score = combined_score

            if better_by_psnr:
                try:
                    trainer.save_best_model_tagged(epoch, 'psnr')
                    psnr_saved = True
                except Exception:
                    pass
                print(f"[*] New Best PSNR saved at Epoch {epoch + 1} | PSNR: {trainer.best_psnr:.3f}")

            if better_by_blindpsnr and current_blind_psnr is not None:
                try:
                    trainer.save_best_model_tagged(epoch, 'blindpsnr')
                    blindpsnr_saved = True
                except Exception:
                    pass
                print(f"[*] New Best BlindPSNR saved at Epoch {epoch + 1} | BlindPSNR: {trainer.best_blind_psnr:.3f}")


            if better_by_psnr and better_by_blindpsnr and current_blind_psnr is not None:
                try:
                    trainer.save_best_model(epoch)
                    print(f"[*] New Best Joint-Improvement saved at Epoch {epoch + 1}")
                except Exception:
                    pass


            if better_by_combined:
                try:
                    trainer.save_best_model_tagged(epoch, 'combined')
                    print(f"[*] New Best Combined saved at Epoch {epoch + 1} | "
                          f"PSNR {current_psnr:.3f} + BlindPSNR {current_blind_psnr:.3f} "
                          f"= {trainer.best_combined_score:.3f}")
                except Exception:
                    pass


            cand_res_psnr = as_python_float(val_result.get('res_psnr') if isinstance(val_result, dict) else None)
            cand_res_blind = as_python_float(val_result.get('res_blind_psnr') if isinstance(val_result, dict) else None)
            cand_mgdf_blind = as_python_float(val_result.get('mgdf_blind_psnr') if isinstance(val_result, dict) else None)


            def _cand_better(cur, hist):
                return (cur is not None) and (cur > hist + psnr_eps)

            better_res_psnr = _cand_better(cand_res_psnr, trainer.best_res_psnr)
            better_res_blind = _cand_better(cand_res_blind, trainer.best_res_blind_psnr)
            better_mgdf_blind = _cand_better(cand_mgdf_blind, trainer.best_mgdf_blind_psnr)


            if better_res_psnr:
                trainer.best_res_psnr = cand_res_psnr
            if better_res_blind:
                trainer.best_res_blind_psnr = cand_res_blind
            if better_mgdf_blind:
                trainer.best_mgdf_blind_psnr = cand_mgdf_blind

            if cand_res_psnr is not None:
                print(f"[*] Raw Candidate Epoch {epoch + 1} | "
                      f"ResPSNR {cand_res_psnr:.3f}"
                      + (f" | ResBlindPSNR {cand_res_blind:.3f}" if cand_res_blind is not None else "")
                      + (f" | MGDFBlindPSNR {cand_mgdf_blind:.3f}" if cand_mgdf_blind is not None else ""))

            if better_res_psnr:
                try:
                    trainer.save_best_model_tagged(epoch, 'res_psnr')
                    print(f"[*] New Best ResPSNR saved at Epoch {epoch + 1} | "
                          f"ResPSNR: {trainer.best_res_psnr:.3f}")
                except Exception:
                    pass
            if better_res_blind:
                try:
                    trainer.save_best_model_tagged(epoch, 'res_blindpsnr')
                    print(f"[*] New Best ResBlindPSNR saved at Epoch {epoch + 1} | "
                          f"ResBlindPSNR: {trainer.best_res_blind_psnr:.3f}")
                except Exception:
                    pass
            if better_mgdf_blind:
                try:
                    trainer.save_best_model_tagged(epoch, 'mgdf_blindpsnr')
                    print(f"[*] New Best MGDFBlindPSNR saved at Epoch {epoch + 1} | "
                          f"MGDFBlindPSNR: {trainer.best_mgdf_blind_psnr:.3f}")
                except Exception:
                    pass


            trainer.global_step = global_step
            try:
                trainer.save_checkpoint(epoch)
            except Exception as e:
                print(f"[!] Warning: failed to re-save latest checkpoint after validation: {e}")
            # ═══ END TRANSPLANT ═══


            try:
                pres = probe_motion_geometry(trainer.model, config, val_dataloader,
                                             trainer._resolve_gt_blind_mask)
                if pres:
                    a = pres['agg']
                    val_log.write(
                        f'PROBE Epoch [{epoch + 1}]\t[P2/P3 motion, read-only] '
                        f'bal={a["bal"]:.6f} blind={a["b_err"]:.6f} nonblind={a["nb_err"]:.6f} | '
                        f'median|f_Y|={a["med"]:.4f}px p90={a["p90"]:.3f}px '
                        f'uv_cov={a["cov"]:.4f} within96={a["within96"]:.4f}')
            except Exception as e:                                     # noqa: BLE001

                val_log.write(f'PROBE Epoch [{epoch + 1}]\t[P2/P3 motion] FAILED: '
                              f'{type(e).__name__}: {e}')


            try:
                cres = probe_candidate_metrics(trainer.model, config, val_dataloader,
                                               trainer._resolve_gt_blind_mask)
                if cres:
                    val_log.write(f'CAND Epoch [{epoch + 1}]\t'
                                  + format_cand_line(epoch + 1, cres['agg']))
            except Exception as e:                                     # noqa: BLE001
                val_log.write(f'CAND Epoch [{epoch + 1}]\t[Res/MGDF candidates] FAILED: '
                              f'{type(e).__name__}: {e}')

    print('[*] 训练结束')


def resolve_semantic_best_checkpoint(config, trainer):


    strategy = str(getattr(config, 'test_checkpoint_strategy', 'blindpsnr') or 'blindpsnr')
    if strategy not in trainer.CKPT_STRATEGY_FILES:
        raise ValueError(f'未知的 test_checkpoint_strategy={strategy!r}，'
                         f'可选 {sorted(trainer.CKPT_STRATEGY_FILES)}')
    for tag in trainer.CKPT_STRATEGY_FILES[strategy]:
        p = os.path.join(trainer.checkpoint_path, tag)
        if os.path.exists(p):
            return strategy, tag, p
    raise FileNotFoundError(
        f'策略 {strategy} 下没有任何 best checkpoint（找过 '
        f'{trainer.CKPT_STRATEGY_FILES[strategy]}）: {trainer.checkpoint_path}')


def test(config, also_val=False):


    test_dataloader = get_dataset(config, type='test')
    model = MGAFNet_SemanticStage2(config=config)
    trainer = Trainer_SemanticStage2(config=config, model=model)


    if config.stage == 2:
        trainer.load_best_stage1_model()


    strategy, tag, ckpt_path = resolve_semantic_best_checkpoint(config, trainer)
    meta = torch.load(ckpt_path, map_location='cpu')
    print(f'[*] Semantic Stage-2 test checkpoint: strategy={strategy}  file={tag}')
    print(f'[*]   path         = {ckpt_path}')
    print(f'[*]   stored epoch = {meta.get("epoch", "?")}')
    del meta
    trainer.load_best_model()


    print('[*] evaluate on test split  (Trainer.test, fp32, 2-tuple contract)')
    trainer.test(test_dataloader)


    gt_root = os.path.join(config.dataset_path, 'test_sharp')
    output_root = os.path.join(config.save_dir, 'test')
    print('===> Starting Final Quantitative Summary...')
    trainer.test_quantitative_result(
        gt_dir=gt_root,
        output_dir=output_root,
        image_border=0,
        write_split_csv=False,
    )


    if also_val:
        val_dataloader = get_dataset(config, type='val')
        val_log = Report(config.save_dir, type='val', stage=config.stage)
        print('[*] evaluate on val split  (Trainer_SemanticStage2.validate, fp32)')
        trainer.validate(val_dataloader, val_log, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--also-val', action='store_true',
                    help='--test 时额外用 fp32 validate() 复核 val split（默认关闭）')
    ap.add_argument('--config_path', type=str, required=True)
    args = ap.parse_args(argv)

    import random
    import numpy as np

    config, _model_probe = build_from_cfg(os.path.abspath(args.config_path), verbose=True)


    seed = int(getattr(config, 'seed', 1234))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    if getattr(config, 'cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    os.makedirs(config.save_dir, exist_ok=True)
    print()
    print('[Semantic Stage-2]')
    print(f'  save_dir        = {config.save_dir}')
    print(f'  freeze_iman     = {getattr(config, "freeze_iman", False)}')
    print(f'  freeze_detector = {getattr(config, "freeze_detector", False)}')
    print(f'  center_free     = {getattr(config, "s2_fdf_center_free", None)}')
    print(f'  blindres_off    = {getattr(config, "s2_blindres_off", None)}')
    print(f'  L1 res-self     = w={getattr(config, "s2_res_self_loss_weight", None)} '
          f'bal={getattr(config, "s2_res_self_blind_balance", None)}')
    print(f'  L1 MGDF-blind   = w={getattr(config, "s2_mgdf_blind_loss_weight", None)} '
          f'(mean_{{GT blind}}|MGDF_raw − GT|, 不过 alpha)')
    print(f'  stage1 ckpt     = {getattr(config, "stage1_pretrained_checkpoint", "")}')
    print()

    if args.train:
        train(config)
    if args.test:
        test(config, also_val=args.also_val)
    if not (args.train or args.test):
        print('请指定 --train 或 --test')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
