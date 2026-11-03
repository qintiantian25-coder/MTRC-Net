import argparse
import os
import sys

import numpy as np
import torch
from einops import rearrange

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import Config                                # noqa: E402
from common.data_blindpixel import get_dataset                  # noqa: E402
from models.model import MGAFNet, load_state_compat             # noqa: E402


DEFAULT_INDICES = (0, 20, 40, 60, 80)


@torch.no_grad()
def probe_motion_geometry(model, config, dataloader, resolve_mask_fn,
                          indices=DEFAULT_INDICES, core=128, verbose=True):


    was_training = model.training
    sub_states = {n: m.training for n, m in model.named_modules()}
    model.eval()


    dev = next(model.parameters()).device


    rng_backup = torch.get_rng_state()
    try:
        rows = []
        max_idx = max(indices)
        for idx, batch in enumerate(dataloader):
            if idx > max_idx:
                break
            if idx not in indices:
                continue
            x = batch[0].float().to(dev)
            y = batch[1].float().to(dev)
            mask_in = batch[3].to(dev) if batch[3] is not None else None
            mask_avail = batch[4].to(dev) if len(batch) > 4 and batch[4] is not None else None

            T = x.shape[2]
            t = T // 2
            _F, _KD, f_Y, _f, _anchor = model.degradation_learning_network(x)
            hr_warp, valid = model.bwarp.flow_only(y, f_Y, return_valid=True)

            h, w = hr_warp.shape[-2:]
            if core > 0:
                if h < core or w < core or (h - core) % 2 or (w - core) % 2:
                    raise ValueError(f'core={core} 与画面 {h}×{w} 不匹配（要求差为非负偶数）')
                top, left = (h - core) // 2, (w - core) // 2
                sl = (slice(None), slice(None), slice(None),
                      slice(top, top + core), slice(left, left + core))
                sl2d = (slice(None), slice(None),
                        slice(top, top + core), slice(left, left + core))
            else:
                sl = (slice(None),) * 5
                sl2d = (slice(None),) * 4

            hr_target = y[:, :, t:t + 1].expand(-1, -1, T, -1, -1)[sl]
            diff = torch.abs(hr_warp[sl].float() - hr_target.float())


            if mask_in is not None:
                while mask_in.dim() > 4:
                    mask_in = mask_in.squeeze(2)
            _m5, blind_2d = resolve_mask_fn(mask_in, mask_avail, x, y, t)
            blind_2d = blind_2d[sl2d]
            blind = blind_2d.unsqueeze(2).expand(-1, -1, T, -1, -1).float()
            non_blind = 1.0 - blind

            nb_err = float((diff * non_blind).sum() / non_blind.sum().clamp_min(1.0))
            bmass = blind.sum()
            b_err = float((diff * blind).sum() / bmass) if float(bmass) >= 1.0 else float('nan')
            bal = (0.5 * b_err + 0.5 * nb_err) if b_err == b_err else nb_err

            uv = f_Y[sl][:, :2]
            uv_nb = uv[:, :, [i for i in range(T) if i != t]]
            disp = torch.sqrt((uv_nb ** 2).sum(dim=1))
            med = float(disp.median())
            p90 = float(disp.flatten().quantile(0.90))
            cov = float(valid[sl].float().mean())
            within96 = float((disp <= 96.0).float().mean())

            rows.append(dict(idx=idx, blind_ratio=float(blind.mean()), b_err=b_err,
                             nb_err=nb_err, bal=bal, med=med, p90=p90,
                             cov=cov, within96=within96))
            if verbose:
                print(f'    [probe] idx={idx:>4} blind_ratio={float(blind.mean()):.4f} '
                      f'L1 b={b_err:.6f} nb={nb_err:.6f} bal={bal:.6f} | '
                      f'median|f_Y|={med:.4f}px p90={p90:.3f}px cov={cov:.4f} within96={within96:.4f}')
    finally:

        for n, m in model.named_modules():
            if n in sub_states:
                m.training = sub_states[n]
        model.train(was_training)
        torch.set_rng_state(rng_backup)

    if not rows:
        return {}
    agg = {k: float(np.mean([r[k] for r in rows]))
           for k in ('b_err', 'nb_err', 'bal', 'med', 'p90', 'cov', 'within96', 'blind_ratio')}
    return {'agg': agg, 'rows': rows}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='IMAN(BDNet) 权重所在 checkpoint')
    ap.add_argument('--label', default='')
    ap.add_argument('--config', default='./experiment.stage2.cfg')
    ap.add_argument('--core', type=int, default=128)
    ap.add_argument('--indices', type=int, nargs='*', default=list(DEFAULT_INDICES))
    ap.add_argument('--save', default='')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--load-r', action='store_true',
                    help='加载 model_R_state_dict（默认不加载）。本探针只用 IMAN 与 ImageBWarp，'
                         '**从不运行 BRNet** ⇒ model_R 对被测的任何量都无影响；默认关闭是为了让 '
                         'A1/A2（BRNet 缺 30 个键）也能用同一脚本，同时仍对 model_D 做 strict 校验。')
    return ap.parse_args()


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    label = args.label or os.path.basename(args.checkpoint)

    config = Config(os.path.abspath(args.config))
    config.stage = 2
    model = MGAFNet(config)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if 'model_D_state_dict' not in ck:
        raise RuntimeError(f'{args.checkpoint} 缺 model_D_state_dict')
    load_state_compat(model.degradation_learning_network, ck['model_D_state_dict'], strict=True)
    has_r = 'model_R_state_dict' in ck
    r_loaded = False
    if has_r and args.load_r:
        load_state_compat(model.restoration_network, ck['model_R_state_dict'], strict=True)
        r_loaded = True
    model.eval()

    from training.train import Trainer
    tr = Trainer.__new__(Trainer)
    tr.config = config

    print('=' * 100)
    print(f'P2/P3 几何运动探针   label = {label}')
    print(f'  checkpoint = {args.checkpoint}')
    print(f'  stored epoch = {ck.get("epoch")} (display E{ck.get("epoch", -1) + 1})   '
          f'checkpoint 内 model_R = {has_r}   已加载 model_R = {r_loaded}')
    print(f'  model_D 加载：strict=True 通过（被测量量的唯一来源）')
    print(f'  说明：探针只运行 IMAN(BDNet) 与 ImageBWarp.flow_only，**从不运行 BRNet** ⇒ '
          f'model_R 是否加载对下表任何数值都无影响。')
    print(f'  core = {args.core} × {args.core}（固定中央）   val 子集索引 = {args.indices}')
    print('=' * 100)

    loader = get_dataset(config, type='val')
    res = probe_motion_geometry(model, config, loader, tr._resolve_gt_blind_mask,
                                indices=tuple(args.indices), core=args.core)

    agg = res['agg']
    print('-' * 100)
    print(f'  【{label} 汇总】均衡 motion L1 = {agg["bal"]:.6f}   '
          f'blind = {agg["b_err"]:.6f}   nonblind = {agg["nb_err"]:.6f}')
    print(f'                  median|f_Y| = {agg["med"]:.4f} px   p90 = {agg["p90"]:.3f} px   '
          f'uv_coverage = {agg["cov"]:.4f}   within96px = {agg["within96"]:.4f}   '
          f'blind_ratio = {agg["blind_ratio"]:.4f}')
    print('=' * 100)

    if args.save:
        import csv
        with open(args.save, 'w', encoding='utf-8', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=['label', 'idx', 'blind_ratio', 'b_err',
                                                'nb_err', 'bal', 'med', 'p90', 'cov', 'within96'])
            wr.writeheader()
            for r in res['rows']:
                wr.writerow(dict(label=label, **r))
        print(f'[OK] 写出 {args.save}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
