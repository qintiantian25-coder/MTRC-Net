#!/usr/bin/env python
"""Unified MTRC-Net entry point.

Examples:
    python main.py --train --config_path ./stage1.cfg
    python main.py --train --config_path ./stage2.cfg
    python main.py --train --config_path ./stage3.cfg
    python main.py --test  --config_path ./stage3.cfg
    python main.py --evaluate --config_path ./stage3.cfg
    python main.py --infer --config_path ./stage3.cfg
"""
import argparse
import configparser
import hashlib
import os
import subprocess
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


def _config(cfg_path):
    cp = configparser.ConfigParser()
    cp.read(cfg_path, encoding='utf-8')
    return cp


def _get(cp, section, key, default=''):
    if not cp.has_section(section):
        return default
    return cp.get(section, key, fallback=default).strip()


def _as_bool(value):
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _precision_mode(cp, section, default='original_fp32'):
    value = _get(cp, section, 'precision_mode', default).strip().lower()
    from inference.mtrc_inference import MODES
    if value not in MODES:
        raise SystemExit(
            f'[main] invalid precision_mode={value!r} in [{section}] '
            f'(expected one of {MODES})')
    return value


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _has_png(root):
    return any(
        name.lower().endswith('.png')
        for _, _, files in os.walk(root)
        for name in files
    )


def run_evaluate(cfg_path, dry_run=False):
    cp = _config(cfg_path)
    checkpoint = _get(cp, 'evaluation', 'checkpoint', './results/stage3_model.pt')
    data_root = _get(cp, 'evaluation', 'data_root', './data_block_v1')
    output_dir = _get(cp, 'evaluation', 'output_dir', './results/stage3_eval/test')
    gt_dir = _get(cp, 'evaluation', 'gt_dir', os.path.join(data_root, 'test_sharp'))
    input_dir = _get(cp, 'evaluation', 'input_dir', os.path.join(data_root, 'test_blur'))
    mask_dir = _get(cp, 'evaluation', 'mask_dir', os.path.join(data_root, 'test_mask'))
    save_dir = _get(cp, 'evaluation', 'save_dir', './results/stage3_eval/metrics')
    threshold = _get(cp, 'evaluation', 'threshold', '10.0')
    blind_thresholds = _get(cp, 'evaluation', 'blind_thresholds', '5 10 20').split()
    precision_mode = _precision_mode(cp, 'evaluation', 'original_fp32')

    missing = [p for p in (checkpoint, data_root) if not os.path.exists(p)]
    if missing:
        raise SystemExit(f'[main] missing evaluation path(s): {missing}')

    infer_cmd = [
        sys.executable, os.path.join(ROOT, 'evaluation', 'infer_blockv1_test_images.py'),
        '--config_path', cfg_path,
        '--checkpoint', checkpoint,
        '--expect_sha', _sha256(checkpoint),
        '--data_root', data_root,
        '--out', output_dir,
        '--require_paper', '--what', 'Y_Block',
        '--precision_mode', precision_mode,
    ]
    eval_cmd = [
        sys.executable, os.path.join(ROOT, 'evaluation', 'evaluate.py'),
        '--output', output_dir,
        '--gt', gt_dir,
        '--input', input_dir,
        '--mask', mask_dir,
        '--save', save_dir,
        '--threshold', threshold,
        '--blind-thresholds', *blind_thresholds,
    ]

    print(f'[main] checkpoint = {checkpoint}')
    print(f'[main] data_root  = {data_root}')
    print(f'[main] output_dir = {output_dir}')
    print(f'[main] save_dir   = {save_dir}')
    print(f'[main] precision_mode = {precision_mode}')
    if dry_run:
        print('[main] infer :', ' '.join(infer_cmd))
        print('[main] eval  :', ' '.join(eval_cmd))
        return 0

    if not _has_png(output_dir):
        subprocess.run(infer_cmd, check=True)
    else:
        print(f'[main] reuse existing outputs in {output_dir}')
    subprocess.run(eval_cmd, check=True)
    return 0


def run_infer(cfg_path, dry_run=False):
    cp = _config(cfg_path)
    checkpoint = _get(cp, 'inference', 'checkpoint', './results/stage3_model.pt')
    model = _get(cp, 'inference', 'model', 'mtrc')
    input_image = _get(cp, 'inference', 'input_image', '')
    input_dir = _get(cp, 'inference', 'input_dir', './ceshi')
    output_dir = _get(cp, 'inference', 'output_dir', './results/inference')
    mode = _get(cp, 'inference', 'mode', 'adjacent').lower()
    tile = _get(cp, 'inference', 'tile', '256')
    overlap = _get(cp, 'inference', 'overlap', '32')
    full_frame = _as_bool(_get(cp, 'inference', 'full_frame', 'False'))
    precision_mode = _precision_mode(cp, 'inference', 'original_fp32')

    if not os.path.exists(checkpoint):
        raise SystemExit(f'[main] missing checkpoint: {checkpoint}')

    if input_image:
        if not os.path.isdir(output_dir) and not output_dir.lower().endswith('.png'):
            os.makedirs(output_dir, exist_ok=True)
        out_path = output_dir
        if not out_path.lower().endswith('.png'):
            stem = os.path.splitext(os.path.basename(input_image))[0]
            out_path = os.path.join(output_dir, f'{stem}_restored.png')
        cmd = [
            sys.executable, os.path.join(ROOT, 'inference', 'infer_single.py'),
            input_image, cfg_path, checkpoint,
            '--model', model, '--tile', tile, '--overlap', overlap,
            '--precision_mode', precision_mode, out_path,
        ]
    else:
        if not os.path.isdir(input_dir):
            raise SystemExit(f'[main] missing input directory: {input_dir}')
        cmd = [
            sys.executable, os.path.join(ROOT, 'inference', 'infer_ceshi.py'),
            cfg_path, checkpoint,
            '--model', model, '--input-dir', input_dir, '--output-dir', output_dir,
            '--precision_mode', precision_mode,
        ]
        if full_frame:
            cmd.append('--full-frame')
        else:
            cmd += ['--tile', tile, '--overlap', overlap]
        cmd.append('--repeat' if mode == 'repeat' else '--adjacent')

    print(f'[main] checkpoint = {checkpoint}')
    print(f'[main] input      = {input_image or input_dir}')
    print(f'[main] output     = {output_dir}')
    print(f'[main] precision_mode = {precision_mode}')
    if dry_run:
        print('[main] infer :', ' '.join(cmd))
        return 0
    subprocess.run(cmd, check=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='MTRC-Net unified entry point')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--test_real', action='store_true')
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--infer', action='store_true')
    ap.add_argument('--also-val', action='store_true')
    ap.add_argument('--config_path', required=True)
    ap.add_argument('--dry-run', action='store_true',
                    help='only print the selected stage and command')
    a = ap.parse_args(argv)

    actions = [a.train, a.test, a.test_real, a.evaluate, a.infer]
    if sum(bool(x) for x in actions) != 1:
        ap.error('specify exactly one of --train, --test, --test_real, --evaluate, --infer')

    cfg = os.path.abspath(a.config_path)
    stage = read_pipeline_stage(cfg)
    if a.test_real and stage != 1:
        raise SystemExit('[main] --test_real is only supported by Stage-1')
    if (a.evaluate or a.infer) and stage != 3:
        raise SystemExit('[main] --evaluate / --infer are only supported by Stage-3')
    if a.also_val and stage != 2:
        raise SystemExit('[main] --also-val is only supported by Stage-2')

    if a.evaluate:
        return run_evaluate(cfg, a.dry_run)
    if a.infer:
        return run_infer(cfg, a.dry_run)

    if stage == 1:
        target = 'training/main.py'
        child = []
    elif stage == 2:
        target = 'training/main_semantic_stage2_spatial.py'
        child = []
    else:
        target = 'training/main_blockv1.py'
        child = []

    if a.train:
        child.append('--train')
    if a.test:
        child.append('--test')
    if a.test_real:
        child.append('--test_real')
    if a.also_val:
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
