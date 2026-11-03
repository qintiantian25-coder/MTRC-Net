import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


DEFAULT_INDICES = (0, 20, 40, 60, 80)


def _psnr(a, b, m=None):

    d = (a - b) ** 2
    if m is None:
        mse = float(d.mean())
    else:
        mse = float((d * m).sum() / m.sum().clamp_min(1.0))
    return float('inf') if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


@torch.no_grad()
def probe_candidate_metrics(model, config, dataloader, resolve_mask_fn,
                            indices=DEFAULT_INDICES, verbose=True):


    was_training = model.training
    sub_states = {n: m.training for n, m in model.named_modules()}
    model.eval()
    dev = next(model.parameters()).device
    rng_backup = torch.get_rng_state()
    rnet = model.restoration_network
    alpha = float(torch.sigmoid(rnet.base_alpha_param.detach()).cpu())
    beta = float(torch.sigmoid(rnet.base_beta_param.detach()).cpu())
    rows = []
    try:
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


            rd = model(x, y, detect_mode=config.detect_mode)
            T = x.shape[2]
            t = T // 2
            gt = y[:, :, t, :, :].clamp(0, 1)
            res = rd['res'].clamp(0, 1)
            mgdf = rd['fdf_output'].clamp(0, 1)
            out = rd['output'].clamp(0, 1)

            if mask_in is not None:
                while mask_in.dim() > 4:
                    mask_in = mask_in.squeeze(2)
            _m5, blind_2d = resolve_mask_fn(mask_in, mask_avail, x, y, t)
            blind_2d = blind_2d.float()
            bm = blind_2d.expand_as(gt)

            r = dict(idx=idx, blind_ratio=float(bm.mean()))
            for tag, p in (('res', res), ('mgdf', mgdf)):
                r[f'{tag}_psnr'] = _psnr(p, gt)
                r[f'{tag}_blind_psnr'] = _psnr(p, gt, bm)
                r[f'{tag}_mean'] = float(p.mean())
                r[f'{tag}_std'] = float(p.std())
            r['mgdf_blind_mae'] = float(((mgdf - gt).abs() * bm).sum() / bm.sum().clamp_min(1.0))
            r['res_blind_mae'] = float(((res - gt).abs() * bm).sum() / bm.sum().clamp_min(1.0))


            r['res_absmean'] = float(res.abs().mean())
            r['mgdf_absmean'] = float(mgdf.abs().mean())
            r['ratio_fdf_res'] = float(r['mgdf_absmean'] / max(r['res_absmean'], 1e-6))


            M = rd['blind_mask'].float()                     # = blind_mask × blind_gate
            term = M * alpha * mgdf
            bM = bm
            r['D_contrib_absmean_blind'] = float((term.abs() * bM).sum() / bM.sum().clamp_min(1.0))
            r['D_contrib_signed_mean_blind'] = float((term * bM).sum() / bM.sum().clamp_min(1.0))
            r['D_M_blind_mean'] = float((M * bM).sum() / bM.sum().clamp_min(1.0))
            r['D_alpha'] = alpha
            r['D_beta'] = beta

            out_wo = ((1.0 - M) * res + M * (beta * res)).clamp(0, 1)
            r['D_dPSNR_blind'] = _psnr(out, gt, bM) - _psnr(out_wo, gt, bM)
            r['D_dMAE_blind'] = (float(((out_wo - gt).abs() * bM).sum() / bM.sum().clamp_min(1.0))
                                 - float(((out - gt).abs() * bM).sum() / bM.sum().clamp_min(1.0)))
            rows.append(r)
            if verbose:
                print(f'    [cand] idx={idx:>4} blind_ratio={r["blind_ratio"]:.4f} | '
                      f'Res psnr={r["res_psnr"]:.3f} bpsnr={r["res_blind_psnr"]:.3f} '
                      f'mean={r["res_mean"]:.4f} std={r["res_std"]:.4f} | '
                      f'MGDF psnr={r["mgdf_psnr"]:.3f} bpsnr={r["mgdf_blind_psnr"]:.3f} '
                      f'mean={r["mgdf_mean"]:.4f} std={r["mgdf_std"]:.4f} '
                      f'bMAE={r["mgdf_blind_mae"]:.5f} | ratio={r["ratio_fdf_res"]:.4f} | '
                      f'D: |term|={r["D_contrib_absmean_blind"]:.5f} '
                      f'dPSNR_b={r["D_dPSNR_blind"]:+.3f} dMAE_b={r["D_dMAE_blind"]:+.5f}')
    finally:
        for n, m in model.named_modules():
            if n in sub_states:
                m.training = sub_states[n]
        model.train(was_training)
        torch.set_rng_state(rng_backup)

    if not rows:
        return {}
    keys = [k for k in rows[0] if k != 'idx']
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    return {'agg': agg, 'rows': rows}


def format_line(epoch_display, agg):

    return (f'[Res/MGDF candidates, read-only] '
            f'Res: psnr={agg["res_psnr"]:.3f} blind_psnr={agg["res_blind_psnr"]:.3f} '
            f'blind_mae={agg["res_blind_mae"]:.5f} '
            f'mean={agg["res_mean"]:.4f} std={agg["res_std"]:.4f} | '
            f'MGDF: psnr={agg["mgdf_psnr"]:.3f} blind_psnr={agg["mgdf_blind_psnr"]:.3f} '
            f'mean={agg["mgdf_mean"]:.4f} std={agg["mgdf_std"]:.4f} '
            f'blind_mae={agg["mgdf_blind_mae"]:.5f} | '
            f'|Res|={agg["res_absmean"]:.4f} |MGDF|={agg["mgdf_absmean"]:.4f} '
            f'ratio|MGDF|/|Res|={agg["ratio_fdf_res"]:.4f} | '
            f'D-contrib: |term|_blind={agg["D_contrib_absmean_blind"]:.5f} '
            f'M_blind={agg["D_M_blind_mean"]:.4f} alpha={agg["D_alpha"]:.4f} '
            f'beta={agg["D_beta"]:.4f} dPSNR_blind={agg["D_dPSNR_blind"]:+.3f} '
            f'dMAE_blind={agg["D_dMAE_blind"]:+.5f}')


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', default='./experiment_semantic_stage2.cfg')
    ap.add_argument('--label', default='')
    ap.add_argument('--indices', type=int, nargs='*', default=list(DEFAULT_INDICES))
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--load-r', action='store_true',
                    help='本探针**必须**运行 BRNet（Res/MGDF 都是 BRNet 的输出），'
                         '因此 model_R 必须加载；默认开启，留此开关只为显式化该依赖。')
    return ap.parse_args()


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    from common.config import Config
    from common.data_blindpixel import get_dataset
    from models.model import load_state_compat
    from models.stage2_base import MGAFNet_SemanticStage2, read_semantic_section

    cfg = Config(os.path.abspath(args.config))
    for k, v in read_semantic_section(os.path.abspath(args.config)).items():
        if k != 'save_dir':
            setattr(cfg, k, v)
    model = MGAFNet_SemanticStage2(cfg)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    for key, sub in (('model_D_state_dict', model.degradation_learning_network),
                     ('model_R_state_dict', model.restoration_network)):
        if key in ck:
            load_state_compat(sub, ck[key], strict=True)
        else:
            raise RuntimeError(f'{args.checkpoint} 缺 {key}')
    model.eval()

    from training.train_semantic_stage2 import Trainer_SemanticStage2
    tr = Trainer_SemanticStage2.__new__(Trainer_SemanticStage2)
    tr.config = cfg

    label = args.label or os.path.basename(args.checkpoint)
    print('=' * 104)
    print(f'Res/MGDF 候选图指标探针   label = {label}')
    print(f'  checkpoint = {args.checkpoint}   stored epoch = {ck.get("epoch")}')
    print(f'  口径：model(x, y, detect_mode={cfg.detect_mode})（**不传** GT mask）；'
          f'GT mask 只用于统计；所有张量先 clamp(0,1)')
    print(f'  固定子集 = {args.indices}（与 P2/P3 motion 探针同一子集）')
    print('=' * 104)
    res = probe_candidate_metrics(model, cfg, get_dataset(cfg, type='val'),
                                  tr._resolve_gt_blind_mask, indices=tuple(args.indices))
    if not res:
        print('!! 未取到任何样本')
        return 1
    print('-' * 104)
    print('  【汇总】')
    print('  ' + format_line(0, res['agg']))
    print('=' * 104)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
