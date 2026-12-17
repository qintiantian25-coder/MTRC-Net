import argparse
import hashlib
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import training.main_semantic_stage2 as base                              # noqa: E402,F401
from common.determinism import SEED_DEFAULT, set_global_determinism       # noqa: E402
from common.data_blindpixel import BlindPixelDataset                      # noqa: E402
from models.mtrc_net import build_from_cfg_blockv1   # noqa: E402
from training.train_blockv1 import Trainer_BlockV1                        # noqa: E402
from inference.mtrc_inference import (MODES, infer_window,                # noqa: E402
                                      resolve_precision_mode)

EXPECT_SHA = 'cddb34ebb4eb0788f18f015538fc7e5db2669b10e78ab8347be3fb3ac891b522'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config_path', default='./stage3.cfg')
    ap.add_argument('--checkpoint',
                    default='./results/stage3_model.pt')
    ap.add_argument('--expect_sha', default=EXPECT_SHA)
    ap.add_argument('--data_root', default='./data_block_v1')
    ap.add_argument('--out', default='./results/stage3_results/data_block_v1/test_recheck')
    ap.add_argument('--what', choices=('Y_Block', 'Y_Res', 'legacy'), default='Y_Block',
                    help='Y_Block=部署输出（默认）；Y_Res=空间基线；legacy=标准 test 通道保存的旧融合 output')
    ap.add_argument('--limit', type=int, default=0, help='>0 时只处理前 N 个样本（冒烟用）')
    ap.add_argument('--require_paper', action='store_true',
                    help='require paper-fusion MTRCNet (Eq. 4, no G_T)')
    ap.add_argument('--precision_mode', choices=MODES, default='original_fp32',
                    help='original_fp32 (default, unchanged); fast_fp32 (B1); '
                         'fast_mixed (frozen C3 selective FP16)')
    a = ap.parse_args()

    ckpt = os.path.abspath(a.checkpoint)
    got = sha256(ckpt)
    if got != a.expect_sha:
        raise RuntimeError(f'checkpoint SHA 不符：期望 {a.expect_sha[:16]}…，实得 {got[:16]}…')
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    set_global_determinism(SEED_DEFAULT)
    config, model = build_from_cfg_blockv1(os.path.abspath(a.config_path), verbose=False)
    config.save_dir = out
    if not torch.cuda.is_available():
        print('[!] CUDA not available; using CPU. Optimized precision modes '
              'fall back to original_fp32.', file=sys.stderr)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    tr = Trainer_BlockV1(config=config, model=model)
    tr.load_best_stage1_model()
    tr.load_checkpoint(config.resume_from, mode='finetune')
    tr.load_checkpoint(ckpt, mode='finetune')
    if a.require_paper and getattr(model, 'mtrc_fusion_mode', None) not in (
            'paper', 'paper_fill', 'paper_block'):
        raise RuntimeError('require_paper: config is not using a paper fusion mode')
    model.eval()
    effective_mode, fallback_reason = resolve_precision_mode(
        a.precision_mode, model=model, device=device)
    if fallback_reason:
        print(f'[mtrc_inference] warning: {fallback_reason}', file=sys.stderr)
    print(f'[*] ckpt {got[:16]}…  →  {out}  '
          f'（precision_mode requested={a.precision_mode} effective={effective_mode}; '
          f'只出图，不产指标）')

    ds = BlindPixelDataset(os.path.abspath(a.data_root), mode='test',
                           num_seq=config.num_seq, patch_size=config.patch_size)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                     num_workers=int(config.nThreads),
                                     pin_memory=bool(getattr(config, 'pin_memory', True)))
    n_done, t0 = 0, time.time()
    with torch.no_grad():
        for idx, (x, rel) in enumerate(dl):
            if a.limit and idx >= a.limit:
                break
            x = x.to(device)
            if effective_mode == 'original_fp32':
                with torch.amp.autocast(device_type=device.type,
                                        dtype=tr.amp_dtype, enabled=False):
                    rd = model(x, detect_mode=config.detect_mode)
                    o = model.blockv1_outputs()
                if a.what == 'Y_Block':
                    yb = o['Y_Block'][0, 0]
                elif a.what == 'Y_Res':
                    yb = o['Y_Res'][0, 0]
                else:
                    yb = rd['output'][0, 0]
            else:
                if a.what == 'legacy':
                    raise RuntimeError('legacy output is only available in original_fp32')
                res = infer_window(model, x, effective_mode, cfg=config)
                yb = (res['Y_Res'] if a.what == 'Y_Res' else res['Y_final'])[0, 0]
            yb = yb.float().clamp(0.0, 1.0)
            u8 = np.clip(np.round(yb.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            rel = rel[0]
            dst = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                raise RuntimeError(f'{dst} 已存在，拒绝覆盖')
            cv2.imwrite(dst, u8)
            n_done += 1
            if n_done % 50 == 0:
                print(f'    {n_done}  ({time.time() - t0:.0f}s)')
    print(f'[*] 完成：{n_done} 张 → {out}')


if __name__ == '__main__':
    main()
