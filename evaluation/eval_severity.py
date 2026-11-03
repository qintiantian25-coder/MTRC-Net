import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import training.main_semantic_stage2 as base                              # noqa: E402
from common.determinism import (                                          # noqa: E402
    SEED_DEFAULT, collect_nondeterministic_ops, set_global_determinism,
)
from common.jsonio import dump_json                                       # noqa: E402
from common.data_blindpixel import BlindPixelDataset                      # noqa: E402
from models.mtrc_net import (                        # noqa: E402
    MGAFNet_BlockV1, build_from_cfg_blockv1,
)
from training.train_blockv1 import (                                      # noqa: E402
    DEPTH_STRATA, REGIONS, Trainer_BlockV1, _np_block_gate,
)

SEVERITIES = ('Q06', 'Q12', 'Q18', 'Q30')
CKPT = os.path.join(ROOT, 'results/stage3_model.pt')
CKPT_SHA = 'cddb34ebb4eb0788f18f015538fc7e5db2669b10e78ab8347be3fb3ac891b522'
CFG = os.path.join(ROOT, 'stage3.cfg')
HERE = os.path.join(ROOT, 'results/stage3_results/data_block_v1/q30/recheck')
ROOTS = os.path.join(ROOT, 'results/stage3_results/q30_roots')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def psnr_to_rmse(p):

    return 255.0 / (10.0 ** (float(p) / 20.0))


def build_trainer(outdir, cfg_path=CFG, ckpt_path=CKPT):
    base.MGAFNet_SemanticStage2 = MGAFNet_BlockV1
    base.build_from_cfg = build_from_cfg_blockv1
    base.Trainer_SemanticStage2 = Trainer_BlockV1
    config, model = build_from_cfg_blockv1(cfg_path, verbose=False)
    config.save_dir = outdir
    model = model.cuda()
    tr = Trainer_BlockV1(config=config, model=model)
    tr.load_best_stage1_model()
    tr.load_checkpoint(config.resume_from, mode='finetune')
    tr.load_checkpoint(ckpt_path, mode='finetune')
    return config, model, tr


def loader_for(q, config, roots=None):

    root = os.path.join(roots, q) if roots else os.path.join(ROOTS, q)
    ds = BlindPixelDataset(root, mode='val',
                           num_seq=config.num_seq, patch_size=config.patch_size)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                     num_workers=int(config.nThreads),
                                     pin_memory=bool(getattr(config, 'pin_memory', True)))
    return ds, dl


@torch.no_grad()
def per_sample(model, tr, ds, loader):

    rows, agg = [], {r: dict(n=0, se_res=0.0, se_blk=0.0)
                     for r in ('block_interior', 'depth_ge6', 'all_blind', 'full')}
    for si, b in enumerate(loader):
        lr_s, hr_s, tm = b[0].cuda(), b[1].cuda(), b[3]
        t = hr_s.shape[2]
        gt = hr_s[:, :, t // 2, :, :].float()[0, 0].cpu().numpy()
        blind = (tm.float()[:, 0] > 0.5)[0].cpu().numpy()

        with torch.amp.autocast('cuda', dtype=tr.amp_dtype, enabled=False):
            model(lr_s, hr_s, detect_mode=tr.config.detect_mode)
            o = model.blockv1_outputs()
        R = o['R_raw'][0, 0].detach().float().cpu().numpy()
        dT = o['delta_T'][0, 0].detach().float().cpu().numpy()
        M_pred = o['M_block_pred'][0, 0].detach().float().cpu().numpy() > 0.5
        M_gt, depth = _np_block_gate(blind[None].astype(np.float32))
        M_gt, depth = M_gt[0], depth[0]
        y_res = np.clip(R, 0.0, 1.0)
        y_blk = np.clip(y_res + M_pred.astype(np.float32) * dT, 0.0, 1.0)
        e_res = np.abs(y_res - gt) * 255.0
        e_blk = np.abs(y_blk - gt) * 255.0
        reg = {'block_interior': M_gt,
               'depth_ge6': blind & (depth >= 6),
               'all_blind': blind,
               'full': np.ones_like(blind, bool)}
        _sm = ds.samples[si]
        row = dict(idx=si, seq=_sm['seq'],
                   start_idx=_sm['start_idx'],
                   center_frame=_sm['frame_names'][len(_sm['frame_names']) // 2],
                   frames=list(_sm['frame_names']))
        for rname, m in reg.items():
            n = int(m.sum())
            if n == 0:
                row[f'{rname}_dPSNR'] = float('nan')
                row[f'{rname}_n'] = 0
                continue
            se_res_i = float((e_res[m] ** 2).sum())
            se_blk_i = float((e_blk[m] ** 2).sum())


            pr_i = 10 * np.log10(255.0 ** 2 / max(se_res_i / n, 1e-12))
            pb_i = 10 * np.log10(255.0 ** 2 / max(se_blk_i / n, 1e-12))
            row[f'{rname}_dPSNR'] = float(pb_i - pr_i)
            row[f'{rname}_n'] = n
            row[f'{rname}_psnr_res'] = float(pr_i)
            row[f'{rname}_psnr_blk'] = float(pb_i)

            a = agg[rname]
            a['n'] += n
            a['se_res'] += se_res_i
            a['se_blk'] += se_blk_i
        rows.append(row)
        if (si + 1) % 100 == 0:
            print(f'      per-sample {si+1} ...', flush=True)
    pooled = {}
    for rname, a in agg.items():
        if a['n'] == 0:
            continue
        pr = 10 * np.log10(255.0 ** 2 / max(a['se_res'] / a['n'], 1e-12))
        pb = 10 * np.log10(255.0 ** 2 / max(a['se_blk'] / a['n'], 1e-12))
        pooled[rname] = dict(n=a['n'], d_psnr=float(pb - pr), psnr_res=float(pr),
                             psnr_blk=float(pb))
    return rows, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=HERE)
    ap.add_argument('--skip-validate', action='store_true')
    ap.add_argument('--config_path', default=CFG)
    ap.add_argument('--checkpoint', default=CKPT)
    ap.add_argument('--expect_sha', default=CKPT_SHA)
    ap.add_argument('--severities', nargs='+', default=list(SEVERITIES),
                    help='severity labels; each label maps to <roots>/<label>')
    ap.add_argument('--roots', default=ROOTS,
                    help='root containing one val_* triplet per severity')
    ap.add_argument('--require_paper', action='store_true',
                    help='require paper-fusion MTRCNet (Eq. 4, no G_T)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.abspath(a.checkpoint)
    got_sha = sha256(ckpt)
    if a.expect_sha and got_sha != a.expect_sha:
        raise RuntimeError(f'checkpoint SHA mismatch: expected {a.expect_sha[:16]}..., got {got_sha[:16]}...')
    det = set_global_determinism(SEED_DEFAULT)
    nondet = []
    print(f'[*] checkpoint = {ckpt}  sha256={got_sha[:16]}...')
    print(f'[*] cfg = {os.path.abspath(a.config_path)}')

    config, model, tr = build_trainer(a.out, os.path.abspath(a.config_path), ckpt)
    if a.require_paper and getattr(model, 'mtrc_fusion_mode', None) not in (
            'paper', 'paper_fill', 'paper_block'):
        raise RuntimeError('require_paper: config is not using a paper fusion mode')
    print('[*] checkpoint loaded')

    nodes, persample, cross = {}, {}, {}
    t0 = time.time()
    with collect_nondeterministic_ops(nondet):
        for qi, q in enumerate(a.severities):
            print(f'\n{"="*90}\n[{q}] 评测开始（461 样本）\n{"="*90}', flush=True)
            ds_q, dl = loader_for(q, config, a.roots)
            if not a.skip_validate:
                tr.validate(dl, base.Report(a.out, type='val', stage=config.stage), qi)
                node = copy.deepcopy(tr._bv1_val)
                node['_severity'] = q
                nodes[q] = node
                r = node['regions']
                print(f'  [validate] {q}: interior ΔPSNR={r["block_interior"]["d_psnr"]:+.4f} '
                      f'≥6={r["depth_ge6"]["d_psnr"]:+.4f} full={r["full"]["d_psnr"]:+.4f} '
                      f'({time.time()-t0:.0f}s)', flush=True)
            print(f'  [per-sample] 开始 ...', flush=True)
            ds_q2, dl2 = loader_for(q, config, a.roots)
            rows, pooled = per_sample(model, tr, ds_q2, dl2)
            persample[q] = rows
            cross[q] = pooled
            print(f'  [per-sample] {q}: interior ΔPSNR={pooled["block_interior"]["d_psnr"]:+.4f} '
                  f'≥6={pooled["depth_ge6"]["d_psnr"]:+.4f} '
                  f'（{len(rows)} 样本，{time.time()-t0:.0f}s）', flush=True)

    if nodes:
        dump_json(os.path.join(a.out, 'severity_nodes.json'), nodes)
    else:
        print('[!] --skip-validate：未跑 validate，**不写** severity_nodes.json'
              '（避免用空字典覆盖已有主表证据）')
    dump_json(os.path.join(a.out, 'severity_persample.json'), persample)
    dump_json(os.path.join(a.out, 'severity_crosscheck.json'),
              dict(persample_pooled=cross, seed=SEED_DEFAULT, determinism=det,
                   nondeterministic_ops=nondet, checkpoint=ckpt, checkpoint_sha256=got_sha))
    print(f'\n[*] 写出 severity_nodes.json / severity_persample.json；'
          f'总耗时 {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
