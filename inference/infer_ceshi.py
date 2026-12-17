import argparse
import os
import sys
import torch
import numpy as np
from PIL import Image


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import Config
from common.utils import natural_sort_key, tile_grid, tile_blend_mask
from models.model import MGAFNet, load_state_compat
from models.stage3_trcm import read_semantic_section
from models.mtrc_net import build_mtrc_net
from inference.mtrc_inference import (
    MODES, get_configured_precision_mode, infer_window, resolve_precision_mode,
)


def load_image_to_gray(fpath):
    img = Image.open(fpath)
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img, dtype=np.float32) / 255.0


def list_pngs(d):

    return sorted([f for f in os.listdir(d) if f.lower().endswith('.png')],
                  key=natural_sort_key)


def effective_overlap(tile, overlap, h, w):


    tile_h, tile_w = min(tile, h), min(tile, w)
    return max(0, min(overlap, min(tile_h, tile_w) // 4))


def tile_infer(model, seq_5, num_seq, detect_mode, tile_size=256, overlap=32,
               precision_mode='original_fp32', cfg=None):


    _, h, w = seq_5.shape

    output = np.zeros((h, w), dtype=np.float32)
    detect = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)


    y_starts, x_starts, tile_h, tile_w, overlap = tile_grid(h, w, tile_size, overlap)

    device = next(model.parameters()).device

    for ys in y_starts:
        for xs in x_starts:
            ye = ys + tile_h
            xe = xs + tile_w
            patch_5 = seq_5[:, ys:ye, xs:xe]  # [5, Ht, Wt]

            # → [1, 1, 5, Ht, Wt]
            x = torch.from_numpy(patch_5)[None, None, ...].to(device)

            with torch.no_grad():
                result = infer_window(model, x, precision_mode, cfg=cfg)
                out_patch = result['Y_final'].detach().float().cpu().squeeze().numpy()
                det_patch = result['blind_detect'].detach().float().cpu().squeeze().numpy()

            out_patch = np.clip(out_patch, 0, 1)
            det_patch = np.clip(det_patch, 0, 1)

            mask_2d = tile_blend_mask(tile_h, tile_w, overlap, ys, xs, h, w)
            output[ys:ye, xs:xe] += out_patch * mask_2d
            detect[ys:ye, xs:xe] += det_patch * mask_2d
            weight[ys:ye, xs:xe] += mask_2d

    output /= (weight + 1e-8)
    detect /= (weight + 1e-8)
    return output, detect


def infer_full_frame(model, seq_5, detect_mode, precision_mode='original_fp32', cfg=None):


    device = next(model.parameters()).device
    x = torch.from_numpy(seq_5)[None, None, ...].to(device)  # [1, 1, 5, H, W]

    model.eval()
    with torch.no_grad():
        result = infer_window(model, x, precision_mode, cfg=cfg)
        out_full = result['Y_final'].detach().float().cpu().squeeze().numpy()
        det_full = result['blind_detect'].detach().float().cpu().squeeze().numpy()

    return np.clip(out_full, 0, 1), np.clip(det_full, 0, 1)


def build_sequence(all_frames, center_idx, mode):


    N = len(all_frames)
    if mode == 'adjacent':
        indices = []
        for offset in (-2, -1, 0, 1, 2):
            idx = center_idx + offset
            idx = max(0, min(N - 1, idx))
            indices.append(idx)
        return np.stack([all_frames[i] for i in indices], axis=0)  # [5, H, W]
    else:
        c = all_frames[center_idx]
        return np.stack([c] * 5, axis=0)


def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description='MTRC-Net 真实序列盲元修复推理（分块羽化拼接 / 整帧）')
    parser.add_argument('config_path', help='配置文件路径 (.cfg)')
    parser.add_argument('checkpoint_path', help='checkpoint 路径 (.pt)')
    parser.add_argument('--model', choices=('auto', 'legacy', 'mtrc'), default='auto',
                        help='auto=paper cfg 用 MTRCNet，否则 legacy MGAFNet')
    parser.add_argument('--precision_mode', choices=MODES, default=None,
                        help='推理精度模式；未指定时读取 cfg [inference] precision_mode '
                             '(缺省 original_fp32)')

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--adjacent', dest='mode', action='store_const', const='adjacent',
                            help='取实际 ±2 相邻帧组成 5 帧序列（默认），Fdf 参与补偿')
    mode_group.add_argument('--repeat', dest='mode', action='store_const', const='repeat',
                            help='每帧复制 5 次，Fdf 无增益，仅作纯空间域对照')
    parser.set_defaults(mode='adjacent')

    parser.add_argument('--tile', type=int, default=256, metavar='N',
                        help='分块边长（默认 256；--full-frame 时忽略）')
    parser.add_argument('--overlap', type=int, default=32, metavar='N',
                        help='相邻分块重叠像素数（默认 32；须满足 0 <= overlap < tile；'
                             '--full-frame 时忽略）')
    parser.add_argument('--full-frame', action='store_true',
                        help='不做 tile 切分，整帧 [1,1,5,H,W] 一次前向')
    parser.add_argument('--input-dir', default='./ceshi', metavar='PATH',
                        help='序列根目录，每个子目录（如 001）是一个序列（默认 ./ceshi）')
    parser.add_argument('--output-dir', default=None, metavar='PATH',
                        help='结果输出根目录（默认 ./results/ceshi_infer_{mode}）')

    args = parser.parse_args(argv)


    if args.full_frame:

        extra = ''
        if args.tile != 256 or args.overlap != 32:
            extra = f'（已忽略传入的 --tile {args.tile} / --overlap {args.overlap}）'
        print(f'[!] --full-frame 已开启：不做 tile 切分，tile / overlap 不生效{extra}')
    else:
        if args.tile < 1:
            parser.error(f'--tile 必须 >= 1，当前为 {args.tile}')
        if args.overlap < 0:
            parser.error(f'--overlap 必须 >= 0，当前为 {args.overlap}')
        if args.overlap >= args.tile:
            parser.error(f'--overlap 必须 < --tile，当前 overlap={args.overlap} / tile={args.tile}')

    if not os.path.isdir(args.input_dir):
        parser.error(f'--input-dir 不存在或不是目录: {args.input_dir}')

    return args


def main():
    args = parse_args()

    mode = args.mode
    mode_label = {
        'adjacent': 'adjacent（±2 相邻帧，Fdf 参与补偿）',
        'repeat': 'repeat（中心帧复制 5 次，纯空间域对照）',
    }[mode]
    input_dir = args.input_dir

    out_root = args.output_dir if args.output_dir is not None else f'./results/ceshi_infer_{mode}'

    model_kind = args.model
    if model_kind == 'auto':
        sem = read_semantic_section(args.config_path)
        fusion = str(sem.get('s2_mtrc_fusion_mode', 'paper')).lower()
        loss = str(sem.get('s2_trc_loss_mode', 'legacy')).lower()
        model_kind = 'mtrc' if (fusion in ('paper', 'paper_fill', 'paper_block')
                                and loss in ('paper', 'paper_l1', 'l1')) \
            else 'legacy'
    if model_kind == 'mtrc':
        config, model = build_mtrc_net(args.config_path, verbose=True)
    else:
        config = Config(args.config_path)
        model = MGAFNet(config=config)

    try:
        requested_mode = (args.precision_mode if args.precision_mode is not None
                          else get_configured_precision_mode(
                              args.config_path, 'inference', 'original_fp32'))
    except ValueError as exc:
        print(f'[x] {exc}'); sys.exit(1)
    print(f"[*] Loading: {args.checkpoint_path}  (model={model_kind})")
    ckpt = torch.load(args.checkpoint_path, map_location='cpu')
    load_state_compat(model.degradation_learning_network, ckpt['model_D_state_dict'])
    if config.stage == 2:
        load_state_compat(model.restoration_network, ckpt['model_R_state_dict'])
    stored_epoch = ckpt.get('epoch', '?')

    if not torch.cuda.is_available():
        print('[!] CUDA not available; using CPU. Optimized precision modes '
              'fall back to original_fp32.', file=sys.stderr)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    effective_mode, fallback_reason = resolve_precision_mode(
        requested_mode, model=model, device=device)
    if fallback_reason:
        print(f'[mtrc_inference] warning: {fallback_reason}', file=sys.stderr)
    print(f'[mtrc_inference] precision_mode: requested={requested_mode} '
          f'effective={effective_mode}')
    detect_mode = getattr(config, 'detect_mode', 'detect')


    seq_names = sorted([d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))],
                       key=natural_sort_key)
    if not seq_names:
        print(f"[x] {input_dir} 下没有任何序列子目录（期望 <input-dir>/<seq>/*.png）")
        sys.exit(1)


    first_seq_dir = os.path.join(input_dir, seq_names[0])
    first_pngs = list_pngs(first_seq_dir)
    if first_pngs:
        with Image.open(os.path.join(first_seq_dir, first_pngs[0])) as im:
            res_w, res_h = im.size
    else:
        res_w, res_h = None, None


    print('=' * 72)
    print(f' MTRC-Net 真实序列推理 (infer_ceshi; model={model_kind})')
    print(f' checkpoint   : {args.checkpoint_path}')
    print(f' stored epoch : {stored_epoch}')
    print(f' mode         : {mode_label}')
    print(f' input dir    : {os.path.abspath(input_dir)}')
    print(f' output dir   : {os.path.abspath(out_root)}')
    if res_w is not None:
        print(f' image res    : {res_w}x{res_h} (W x H)  [首序列首帧]')
    else:
        print(' image res    : n/a（首序列下没有 .png）')
    print(f' full-frame   : {args.full_frame}')
    if args.full_frame:
        print(f' tile size    : {args.tile}  (不生效)')
        print(f' overlap      : {args.overlap}  (不生效)')
        if res_w is not None:
            print(f' 输入张量     : [1, 1, {config.num_seq}, {res_h}, {res_w}]，整幅图一次前向')
    else:
        print(f' tile size    : {args.tile}')
        print(f' overlap      : {args.overlap}')
        if res_w is not None:
            eff = effective_overlap(args.tile, args.overlap, res_h, res_w)
            if eff != args.overlap:
                print(f'[!] 注意: tile_grid 会把 overlap 收紧到 min(tile_h, tile_w)//4 = {eff}px，'
                      f'请求的 {args.overlap}px 不会完全生效')
    print('=' * 72)

    for seq_name in seq_names:
        seq_dir = os.path.join(input_dir, seq_name)

        fnames = list_pngs(seq_dir)
        if not fnames:
            continue


        all_frames = []
        for fn in fnames:
            all_frames.append(load_image_to_gray(os.path.join(seq_dir, fn)))
        N = len(all_frames)
        h, w = all_frames[0].shape

        out_dir = os.path.join(out_root, seq_name)
        det_dir = os.path.join(out_root, f"{seq_name}_detect")
        cmp_dir = os.path.join(out_root, f"{seq_name}_compare")
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(det_dir, exist_ok=True)
        os.makedirs(cmp_dir, exist_ok=True)

        print(f"\n--- {seq_name}: {N} frames, {w}x{h} ---")
        for i, fname in enumerate(fnames):
            seq_5 = build_sequence(all_frames, i, mode)

            if args.full_frame:
                output, detect = infer_full_frame(
                    model, seq_5, detect_mode,
                    precision_mode=effective_mode, cfg=config)
            else:
                output, detect = tile_infer(
                    model, seq_5, config.num_seq, detect_mode,
                    tile_size=args.tile, overlap=args.overlap,
                    precision_mode=effective_mode, cfg=config)

            out_img = (output * 255).astype(np.uint8)
            Image.fromarray(out_img).save(os.path.join(out_dir, fname))

            det_vis = (detect * 255).astype(np.uint8)
            Image.fromarray(det_vis).save(os.path.join(det_dir, fname))


            in_uint8 = (all_frames[i] * 255).astype(np.uint8)
            cmp = np.hstack([in_uint8, out_img])
            Image.fromarray(cmp).save(os.path.join(cmp_dir, fname))

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{N}")

        print(f"  → {out_dir}")
        print(f"  → {det_dir}")

    print(f"\nDone. Output: {out_root}")


if __name__ == '__main__':
    main()
