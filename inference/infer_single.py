import os
import sys
import torch
import numpy as np
from PIL import Image


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import Config
from common.utils import tile_grid, tile_blend_mask
from models.model import MGAFNet, load_state_compat
from models.stage3_trcm import read_semantic_section
from models.mtrc_net import build_mtrc_net
from inference.mtrc_inference import (
    MODES, get_configured_precision_mode, infer_window, resolve_precision_mode,
)


def load_image(fpath):
    img = Image.open(fpath)
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img, dtype=np.float32) / 255.0


def tile_infer_batched(model, frame, num_seq, detect_mode, tile_size=512, overlap=64, batch_size=8,
                       precision_mode='original_fp32', cfg=None):

    h, w = frame.shape

    output = np.zeros((h, w), dtype=np.float32)
    detect = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)


    y_starts, x_starts, tile_h, tile_w, overlap = tile_grid(h, w, tile_size, overlap)

    device = next(model.parameters()).device


    coords = [(ys, xs) for ys in y_starts for xs in x_starts]
    total = len(coords)
    print(f"  tiles: {total} ({len(y_starts)}×{len(x_starts)}), "
          f"tile={tile_h}×{tile_w}, overlap={overlap}, batch={batch_size}")


    for b_start in range(0, total, batch_size):
        b_end = min(b_start + batch_size, total)
        batch_coords = coords[b_start:b_end]

        patches = []
        for ys, xs in batch_coords:
            patches.append(frame[ys:ys+tile_h, xs:xs+tile_w])

        # [B, 5, Ht, Wt] → [B, 1, 5, Ht, Wt]
        x = np.stack([np.stack([p]*num_seq, axis=0) for p in patches], axis=0)
        x = torch.from_numpy(x).unsqueeze(1).to(device)

        if cfg is None:
            from types import SimpleNamespace
            cfg = SimpleNamespace(detect_mode=detect_mode)
        with torch.no_grad():
            result = infer_window(model, x, precision_mode, cfg=cfg)
            outs = result['Y_final'].detach().float().cpu().squeeze(1).numpy()  # [B, Ht, Wt]
            dets = result['blind_detect'].detach().float().cpu().squeeze(1).numpy()  # [B, Ht, Wt]

        for k, (ys, xs) in enumerate(batch_coords):
            mask_2d = tile_blend_mask(tile_h, tile_w, overlap, ys, xs, h, w)
            out_patch = np.clip(outs[k], 0, 1)
            det_patch = np.clip(dets[k], 0, 1)
            output[ys:ys+tile_h, xs:xs+tile_w] += out_patch * mask_2d
            detect[ys:ys+tile_h, xs:xs+tile_w] += det_patch * mask_2d
            weight[ys:ys+tile_h, xs:xs+tile_w] += mask_2d

        if (b_end) % (batch_size * 5) == 0 or b_end == total:
            print(f"  {b_end}/{total}")

    output /= (weight + 1e-8)
    detect /= (weight + 1e-8)
    return output, detect


def main():
    tile_size = 512
    overlap = 64
    batch_size = 8
    model_kind = 'auto'
    precision_mode_arg = None

    positional = []
    i = 1
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == '--tile':
            tile_size = int(sys.argv[i+1]); i += 2
        elif a == '--batch':
            batch_size = int(sys.argv[i+1]); i += 2
        elif a == '--overlap':
            overlap = int(sys.argv[i+1]); i += 2
        elif a == '--model':
            model_kind = sys.argv[i+1]; i += 2
        elif a == '--precision_mode':
            precision_mode_arg = sys.argv[i+1]; i += 2
        elif a.startswith('--precision_mode='):
            precision_mode_arg = a.split('=', 1)[1]; i += 1
        else:
            positional.append(a); i += 1

    if model_kind not in ('auto', 'legacy', 'mtrc'):
        print('--model must be auto / legacy / mtrc'); sys.exit(1)
    if precision_mode_arg is not None and precision_mode_arg not in MODES:
        print(f'--precision_mode must be one of {MODES}'); sys.exit(1)
    if len(positional) < 3:
        print("用法: python infer_single.py <输入图> <config.cfg> <checkpoint.pt> "
              "[--tile 512] [--batch 8] [--model auto|legacy|mtrc] "
              "[--precision_mode original_fp32|fast_fp32|fast_mixed] [输出图]")
        sys.exit(1)

    img_path = positional[0]
    config_path = positional[1]
    checkpoint_path = positional[2]
    out_path = positional[3] if len(positional) >= 4 else \
        f"./results/{os.path.splitext(os.path.basename(img_path))[0]}_restored.png"
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)


    if model_kind == 'auto':
        sem = read_semantic_section(config_path)
        fusion = str(sem.get('s2_mtrc_fusion_mode', 'paper')).lower()
        loss = str(sem.get('s2_trc_loss_mode', 'legacy')).lower()
        model_kind = 'mtrc' if (fusion in ('paper', 'paper_fill', 'paper_block')
                                and loss in ('paper', 'paper_l1', 'l1')) \
            else 'legacy'
    if model_kind == 'mtrc':
        config, model = build_mtrc_net(config_path, verbose=True)
    else:
        config = Config(config_path)
        model = MGAFNet(config=config)

    try:
        precision_mode = (precision_mode_arg if precision_mode_arg is not None
                          else get_configured_precision_mode(
                              config_path, 'inference', 'original_fp32'))
    except ValueError as exc:
        print(f'[x] {exc}'); sys.exit(1)
    print(f"[*] Loading: {checkpoint_path}  (model={model_kind})")
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    load_state_compat(model.degradation_learning_network, ckpt['model_D_state_dict'])
    if config.stage == 2:
        load_state_compat(model.restoration_network, ckpt['model_R_state_dict'])
    print(f"[*] Loaded model (epoch {ckpt.get('epoch', '?')})")
    if not torch.cuda.is_available():
        print('[!] CUDA not available; using CPU. Optimized precision modes '
              'fall back to original_fp32.', file=sys.stderr)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    effective_mode, fallback_reason = resolve_precision_mode(
        precision_mode, model=model, device=device)
    if fallback_reason:
        print(f'[mtrc_inference] warning: {fallback_reason}', file=sys.stderr)
    print(f'[mtrc_inference] precision_mode: requested={precision_mode} '
          f'effective={effective_mode}')

    detect_mode = getattr(config, 'detect_mode', 'detect')


    print(f"[*] Loading image: {img_path}")
    arr = load_image(img_path)
    print(f"[*] Image size: {arr.shape[1]}×{arr.shape[0]}")


    print(f"[*] Running inference...")
    output, detect = tile_infer_batched(model, arr, config.num_seq, detect_mode,
                                        tile_size=tile_size, overlap=overlap,
                                        batch_size=batch_size,
                                        precision_mode=effective_mode, cfg=config)


    out_img = (np.clip(output, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(out_img).save(out_path)
    print(f"[*] Saved: {out_path}")

    det_path = out_path.replace('.png', '_detect.png')
    det_vis = (np.clip(detect, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(det_vis).save(det_path)
    print(f"[*] Saved: {det_path}")


if __name__ == '__main__':
    main()
