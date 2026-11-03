#!/usr/bin/env python
"""Unified MTRC-Net entry point.

Examples:
    python main.py --train --config_path ./stage1.cfg
    python main.py --train --config_path ./stage2.cfg
    python main.py --train --config_path ./stage3.cfg
    python main.py --test  --config_path ./stage3.cfg
"""
import argparse
import configparser
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def read_pipeline_stage(cfg_path):
    cp = configparser.ConfigParser()
    cp.read(cfg_path)
    raw = cp.get('training', 'pipeline_stage', fallback='').strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            raise SystemExit(f'[main] invalid pipeline_stage={raw!r} in {cfg_path}')
    name = os.path.basename(cfg_path).lower()
    for i in (1, 2, 3):
        if f'stage{i}' in name:
            return i
    # Backward-compatible inference from known Stage-3 markers.
    if cp.has_section('semantic_stage2'):
        if cp.has_option('semantic_stage2', 's2_trc_loss_mode'):
            return 3
        if cp.has_option('semantic_stage2', 's2_mgdf_blind_loss_weight'):
            return 2
    if cp.get('training', 'stage', fallback='') == '1':
        return 1
    raise SystemExit(
        f'[main] cannot infer pipeline stage from {cfg_path}; '
        f'add [training] pipeline_stage = 1/2/3')


def main(argv=None):
    ap = argparse.ArgumentParser(description='MTRC-Net unified training entry')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--test_real', action='store_true')
    ap.add_argument('--also-val', action='store_true')
    ap.add_argument('--config_path', required=True)
    ap.add_argument('--dry-run', action='store_true',
                    help='only print the selected stage and target entry')
    a = ap.parse_args(argv)

    if not (a.train or a.test or a.test_real):
        ap.error('specify --train, --test or --test_real')

    cfg = os.path.abspath(a.config_path)
    stage = read_pipeline_stage(cfg)
    if a.test_real and stage != 1:
        raise SystemExit('[main] --test_real is only supported by Stage-1')

    if stage == 1:
        target = 'training/main.py'
        child = []
    elif stage == 2:
        target = 'training/main_semantic_stage2_spatial.py'
        child = []
    elif stage == 3:
        target = 'training/main_blockv1.py'
        child = []
    else:
        raise SystemExit(f'[main] unsupported pipeline_stage={stage}')

    if a.train:
        child.append('--train')
    if a.test:
        child.append('--test')
    if a.test_real:
        child.append('--test_real')
    if a.also_val:
        if stage != 2:
            raise SystemExit('[main] --also-val is only supported by Stage-2')
        child.append('--also-val')
    child += ['--config_path', cfg]

    print(f'[main] stage={stage}  entry={target}')
    print(f'[main] argv={" ".join(child)}')
    if a.dry_run:
        return 0

    if stage == 1:
        from training.main import main as run
    elif stage == 2:
        from training.main_semantic_stage2_spatial import main as run
    else:
        from training.main_blockv1 import main as run
    return run(child)


if __name__ == '__main__':
    raise SystemExit(main())
