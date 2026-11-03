import os
import sys
import torch
import random
import argparse
import re
import numpy as np
import numbers


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model import MGAFNet
from training.train import Trainer

from common.utils import Train_Report as Report
from common.data_blindpixel import get_dataset, BlindPixelDataset
from common.config import Config


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


def as_python_float(v):


    if v is None:
        return None
    if torch.is_tensor(v):
        return float(v.detach().float().mean().item())
    return float(v)


def train(config):
    global_step = 0
    train_log = Report(config.save_dir, type='train', stage=config.stage)
    val_log = Report(config.save_dir, type='val', stage=config.stage)

    train_dataloader = get_dataset(config, type='train')

    val_dataloader = get_dataset(config, type='val')

    model = MGAFNet(config=config)
    trainer = Trainer(config=config, model=model)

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

    for epoch in range(last_epoch, config.num_epochs):
        train_log.write(f'========= Epoch {epoch + 1} of {config.num_epochs} =========')
        try:
            global_step = trainer.train(train_dataloader, train_log, global_step)
        except KeyboardInterrupt:
            print(f"\n[!] Interrupted during epoch {epoch + 1}.")

            latest_ckpt = os.path.join(trainer.checkpoint_path, 'latest.pt')
            if os.path.exists(latest_ckpt):
                print(f"[*] Latest clean checkpoint: {latest_ckpt}  (epoch {epoch - 1}, 0 基)")
            else:
                print("[*] 首轮尚未完成，暂无可用 checkpoint")
            print(f"[*] Resume with: set finetuning=True and resume_from pointing to latest.pt")
            return

        trainer.global_step = global_step
        trainer.save_checkpoint(epoch)

        if (epoch + 1) % config.val_period == 0 or epoch == config.num_epochs - 1:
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


            trainer.global_step = global_step
            try:
                trainer.save_checkpoint(epoch)
            except Exception as e:
                print(f"[!] Warning: failed to re-save latest checkpoint after validation: {e}")


def test_real(config):

    real_path = getattr(config, 'test_real_path', './real_image_test')
    if not os.path.isdir(real_path):
        print(f"[!] 真实图像目录不存在: {real_path}")
        return

    dataset = BlindPixelDataset(
        data_root=os.path.dirname(real_path),
        mode='test',
        num_seq=config.num_seq,
        patch_size=config.patch_size,
        blur_root_override=real_path,
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, drop_last=False, shuffle=False,
        num_workers=int(config.nThreads), pin_memory=True
    )

    model = MGAFNet(config=config)
    trainer = Trainer(config=config, model=model)


    trainer.load_best_model(prefer_blind=True)


    config.save_dir = './results/real_test'

    print(f"===> 开始对真实图像进行推理 (detect_mode={config.detect_mode}) ...")
    trainer.test(test_dataloader)
    print("===> 真实图像推理完成，修复结果保存在 test 目录中。")


def test(config):

    test_dataloader = get_dataset(config, type='test')
    model = MGAFNet(config=config)
    trainer = Trainer(config=config, model=model)


    trainer.load_best_model()


    trainer.test(test_dataloader)


    gt_root = os.path.join(config.dataset_path, 'test_sharp')
    output_root = os.path.join(config.save_dir, 'test')

    print("===> Starting Final Quantitative Summary...")
    trainer.test_quantitative_result(
        gt_dir=gt_root,
        output_dir=output_root,
        image_border=0,
        write_split_csv=False
    )


# def test_custom(config):

#     from data import Custom_Dataset
#     data = Custom_Dataset(config)
#     test_dataloader = torch.utils.data.DataLoader(
#         data, batch_size=1, drop_last=False, shuffle=False,
#         num_workers=int(config.nThreads), pin_memory=True
#     )
#     model = MGAFNet(config=config)
#     trainer = Trainer(config=config, model=model)
#     trainer.load_best_model()
#     trainer.test(test_dataloader)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='执行训练')
    parser.add_argument('--test', action='store_true', help='在测试集上评估')
    parser.add_argument('--test_real', action='store_true', help='对真实盲元图像进行推理')
    parser.add_argument('--config_path', type=str, default='./stage1.cfg', help='配置文件路径')
    args = parser.parse_args(argv)

    config = Config(args.config_path)

    # Runtime backend tuning: default to fast path, keep debug sync optional.
    if getattr(config, 'cuda_launch_blocking', False):
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    else:
        os.environ.pop('CUDA_LAUNCH_BLOCKING', None)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = bool(getattr(config, 'cudnn_benchmark', True))
    torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu

    if args.train:
        train(config)
    if args.test_real:
        test_real(config)
    if args.test:
        test(config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
