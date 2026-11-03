import argparse
import csv
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation import block_macrocompact_generator as G                          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(ROOT, 'data')

SEED_BASE = 20261011
SPLIT_NAMESPACE = {'train': 0, 'val': 100000, 'test': 200000}
FORMAL_DIRNAME = 'data_block_v1'
DEPTH_VMAX = 16.0
PLACE_MARGIN = 3
PER_GROUP = 10


SEVERITY_LEVELS = (('Q06', 2), ('Q12', 4), ('Q18', 6), ('Q30', 10))


def seed_for(split, seq):
    return SEED_BASE + SPLIT_NAMESPACE[split] + int(''.join(c for c in seq if c.isdigit()) or 0)


def frame_list(src_dir):

    return sorted([f for f in os.listdir(src_dir) if f.lower().endswith('.png')],
                  key=lambda s: int(''.join(ch for ch in s if ch.isdigit()) or 0))


def _too_close(occupied, pts, cx, cy, margin=PLACE_MARGIN):
    for x, y in pts:
        ax, ay = cx + x, cy + y
        for dx in range(-margin, margin + 1):
            for dy in range(-margin, margin + 1):
                if (ax + dx, ay + dy) in occupied:
                    return True
    return False


def place_components(w, h, rng, per_group, margin_block):


    occupied, placed = set(), []
    cid = 0
    for (name, lo, hi) in G.SCALE_GROUPS:
        n_ok = 0
        for _ in range(per_group * 80):
            if n_ok >= per_group:
                break
            P, g, bw, bh = G.make_blob(rng, lo, hi)
            cx = int(rng.integers(margin_block + bw, w - margin_block - bw))
            cy = int(rng.integers(margin_block + bh, h - margin_block - bh))
            if _too_close(occupied, P, cx, cy):
                continue
            for x, y in P:
                occupied.add((cx + x, cy + y))
            m = G.rasterize(P)[0]
            rrng = np.random.default_rng(int(rng.integers(2 ** 63)))
            labels, *_ = G.assign_clustered(P, m, bw, bh, rrng)
            vals = {p: (G.get_mostly_black_color() if lab == 'dark' else G.BRIGHT_VALUE)
                    for p, lab in sorted(labels.items())}
            cid += 1
            placed.append(dict(cid=cid, P=P, g=g, m=m, bw=bw, bh=bh, cx=cx, cy=cy,
                               group=name, labels=labels, vals=vals))
            n_ok += 1
        if n_ok < per_group:
            raise RuntimeError(f'{name}: 只放置了 {n_ok}/{per_group}')
    return placed


def generate_sequence(src_dir, rng_seed, per_group=PER_GROUP, max_frames=0):

    frames = frame_list(src_dir)
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        return [], [], 0, 0, []
    img0 = cv2.imread(os.path.join(src_dir, frames[0]), cv2.IMREAD_GRAYSCALE)
    h, w = img0.shape[:2]
    margin_block = max(20, int(120 * (min(w, h) / 512.0)))
    rng = np.random.default_rng(rng_seed)
    random.seed(rng_seed)
    placed = place_components(w, h, rng, per_group, margin_block)
    clean = [cv2.imread(os.path.join(src_dir, f), cv2.IMREAD_GRAYSCALE) for f in frames]
    return frames, clean, w, h, placed


def component_meta(rec, w, h):

    P, g, m, bw, bh = rec['P'], rec['g'], rec['m'], rec['bw'], rec['bh']
    xs = [p[0] for p in P]; ys = [p[1] for p in P]
    ov = G.outline_metrics(m)
    n_dark = sum(1 for v in rec['labels'].values() if v == 'dark')
    dm = np.zeros((bh, bw), np.uint8)
    for (x, y), lab in rec['labels'].items():
        if lab == 'dark':
            dm[y, x] = 1
    nd, _, dst, _ = cv2.connectedComponentsWithStats(dm, connectivity=G.CONNECTIVITY)
    dareas = [int(dst[j, cv2.CC_STAT_AREA]) for j in range(1, nd)]
    return dict(component_id=rec['cid'], scale_group=rec['group'],
                area=g['area'], bbox_x=rec['cx'] + min(xs), bbox_y=rec['cy'] + min(ys),
                bbox_w=bw, bbox_h=bh,
                equivalent_side=round(g['equivalent_side'], 4),
                elongation=round(g['elongation'], 4),
                compactness=round(g['compactness'], 4),
                bbox_diag_over_sqrt_area=round(g['bbox_diag_over_sqrt_area'], 4),
                solidity=round(ov['solidity'], 4),
                circularity=round(ov['circularity'], 4),
                perimeter_over_hull=round(ov['per_over_hull'], 4),
                max_depth=round(g['max_depth'], 4), mean_depth=round(g['mean_depth'], 4),
                bright_count=g['area'] - n_dark, dark_count=n_dark,
                dark_ratio=round(n_dark / g['area'], 4),
                n_dark_subclusters=len(dareas),
                largest_dark_subcluster=(max(dareas) if dareas else 0))


META_COLS = ['component_id', 'scale_group', 'area', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h',
             'equivalent_side', 'elongation', 'compactness', 'bbox_diag_over_sqrt_area',
             'solidity', 'circularity', 'perimeter_over_hull', 'max_depth', 'mean_depth',
             'bright_count', 'dark_count', 'dark_ratio', 'n_dark_subclusters',
             'largest_dark_subcluster']


def materialize(out_root, split, seq, src_dir, frames, clean, w, h, placed, keep_cids,
                *, write_sharp, write_blur, extra=None):


    sel = [r for r in placed if r['cid'] in keep_cids]
    mask = np.zeros((h, w), np.uint8)
    pix = {}
    for r in sel:
        for (x, y), lab in r['labels'].items():
            ax, ay = r['cx'] + x, r['cy'] + y
            pix[(ax, ay)] = r['vals'][(x, y)]
            mask[ay, ax] = 1
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, G.DIST_MASK_SIZE)

    if write_sharp:
        shd = os.path.join(out_root, f'{split}_sharp', seq)
        os.makedirs(shd, exist_ok=True)
        for fn, img in zip(frames, clean):
            cv2.imwrite(os.path.join(shd, fn), img)
    if write_blur:
        bld = os.path.join(out_root, f'{split}_blur', seq)
        os.makedirs(bld, exist_ok=True)
        for fn, img in zip(frames, clean):
            d = img.copy()
            for (x, y), v in pix.items():
                d[y, x] = v
            cv2.imwrite(os.path.join(bld, fn), d)

    mdir = os.path.join(out_root, f'{split}_mask', seq)
    os.makedirs(mdir, exist_ok=True)
    img0 = clean[0]
    with open(os.path.join(mdir, 'blind_pixel_coords.csv'), 'w', encoding='utf-8', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['x', 'y', 'original_gray', 'simulated_gray'])
        for (x, y) in sorted(pix):
            wr.writerow([x, y, int(img0[y, x]), int(pix[(x, y)])])
    meta = [component_meta(r, w, h) for r in sel]
    with open(os.path.join(mdir, 'component_metadata.csv'), 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=META_COLS)
        wr.writeheader()
        for r in meta:
            wr.writerow(r)
    cv2.imwrite(os.path.join(mdir, 'blind_pixel_mask.png'), mask * 255)
    cv2.imwrite(os.path.join(mdir, 'blind_pixel_depth.png'),
                np.clip(depth / DEPTH_VMAX * 255, 0, 255).astype(np.uint8))

    dv = depth[mask > 0]
    counts = {n: sum(1 for r in sel if r['group'] == n) for n, _, _ in G.SCALE_GROUPS}
    st = dict(n_components=len(sel), n_blind_pixels=int(mask.sum()),
              image_px=int(h * w), blind_ratio=float(mask.sum() / (h * w)),
              S_M_L=counts, component_ids=sorted(r['cid'] for r in sel),
              elong_max=float(max(r['g']['elongation'] for r in sel)) if sel else 0.0,
              holes=sum(G.hole_count(r['m']) for r in sel),
              depth_hist={f'[{a:g},{b:g})': (float(((dv >= a) & (dv < b)).mean()) if dv.size else 0.0)
                          for a, b in ((1, 2), (2, 4), (4, 6))},
              depth_ge6=(float((dv >= 6).mean()) if dv.size else 0.0))
    if extra:
        st.update(extra)
    return meta, mask, depth, st


def generator_manifest(split, seq, seed, frames, placed, w, h):
    return dict(dataset='data_block_v1', generator='simulation/block_macrocompact_generator.py',
                generator_max_elongation=G.MAX_ELONGATION,
                split=split, sequence=seq, seed=seed,
                split_namespace=SPLIT_NAMESPACE, seed_base=SEED_BASE,
                n_frames=len(frames), image_wh=[w, h],
                blocks_per_sequence=PER_GROUP * len(G.SCALE_GROUPS),
                per_scale_group={n: sum(1 for r in placed if r['group'] == n)
                                 for n, _, _ in G.SCALE_GROUPS},
                scale_groups={n: [lo, hi] for n, lo, hi in G.SCALE_GROUPS},
                geometry_constraints=dict(max_elongation=G.MAX_ELONGATION,
                                          alpha_bbox_diag=G.ALPHA_BBOX_DIAG,
                                          min_compactness=G.MIN_COMPACTNESS,
                                          min_max_depth=G.MIN_MAX_DEPTH,
                                          connectivity=G.CONNECTIVITY,
                                          dist_mask_size=G.DIST_MASK_SIZE,
                                          hole_count=0, single_cc=True),
                radiometric=dict(bright_value=G.BRIGHT_VALUE,
                                 dark='get_mostly_black_color() (0-15)',
                                 f_dark=list(G.DARK_CFG['f_dark']),
                                 dark_size_frac=G.DARK_SIZE_FRAC,
                                 dark_smd_frac=G.DARK_SMD_FRAC,
                                 dark_max_frac=G.DARK_MAX_FRAC,
                                 rim_dither=G.RIM_DITHER, corr_len=G.CORR_LEN,
                                 min_dark_cluster=G.MIN_DARK_CLUSTER),
                cross_frame_consistent=True, note='geometry / response labels / gray values fixed across all frames')


def parse_splits(s):
    out = []
    for part in s.split():
        sp, _, seqs = part.partition(':')
        out.append((sp, [q for q in seqs.split(',') if q]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-root', required=True)
    ap.add_argument('--formal-approved', action='store_true')
    ap.add_argument('--severity', action='store_true',
                    help='同时生成 test_severity/Q06|Q12|Q18|Q30（嵌套子集）')
    ap.add_argument('--src-root', default=SRC_ROOT)
    ap.add_argument('--splits', default='train:001,002,003,004,005,006,007 val:001,002 '
                                        'test:001,002,003,004,005,006')
    ap.add_argument('--per-group', type=int, default=PER_GROUP)
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()

    out_root = os.path.abspath(a.dataset_root)
    if os.path.basename(out_root).rstrip('/') == FORMAL_DIRNAME and not a.formal_approved:
        raise SystemExit(f'拒绝：写 {FORMAL_DIRNAME}/ 需要 --formal-approved')

    print('[*] Block-v1 正式数据生成')
    print(f'    generator = simulation/block_macrocompact_generator.py '
          f'(MAX_ELONGATION={G.MAX_ELONGATION})  seed_base={SEED_BASE}')
    print(f'    namespace = {SPLIT_NAMESPACE}   每 sequence {a.per_group}x3 blocks')
    os.makedirs(out_root, exist_ok=True)

    all_meta, per_seq, sev_levels = [], {}, {}
    for split, seqs in parse_splits(a.splits):
        for seq in seqs:
            src = os.path.join(a.src_root, f'{split}_sharp', seq)
            if not os.path.isdir(src):
                print(f'    [!] 跳过（无源）：{src}')
                continue
            sd = seed_for(split, seq)
            frames, clean, w, h, placed = generate_sequence(
                src, sd, per_group=a.per_group, max_frames=a.max_frames)
            meta, _, _, st = materialize(out_root, split, seq, src, frames, clean, w, h,
                                         placed, {r['cid'] for r in placed},
                                         write_sharp=True, write_blur=True)
            for r in meta:
                r['split'], r['seq'] = split, seq
            all_meta += meta
            per_seq[f'{split}/{seq}'] = st
            with open(os.path.join(out_root, f'{split}_mask', seq, 'generator_manifest.json'),
                      'w', encoding='utf-8') as f:
                json.dump(generator_manifest(split, seq, sd, frames, placed, w, h), f,
                          ensure_ascii=False, indent=2)
            print(f'    [{split}/{seq}] seed={sd} 帧={len(frames)} 组件={st["n_components"]} '
                  f'S/M/L={st["S_M_L"]["Block-S"]}/{st["S_M_L"]["Block-M"]}/{st["S_M_L"]["Block-L"]} '
                  f'盲元比={100*st["blind_ratio"]:.2f}%  elong_max={st["elong_max"]:.3f} '
                  f'holes={st["holes"]}')


            if a.severity and split == 'test':
                by_group = {}
                for r in placed:
                    by_group.setdefault(r['group'], []).append(r['cid'])
                for lv, k in SEVERITY_LEVELS:
                    keep = {c for n, _, _ in G.SCALE_GROUPS for c in by_group[n][:k]}
                    lroot = os.path.join(out_root, 'test_severity', lv)
                    m2, _, _, st2 = materialize(lroot, 'test', seq, src, frames, clean, w, h,
                                                placed, keep,
                                                write_sharp=False, write_blur=True,
                                                extra=dict(level=lv, inherits_from='Q30'))
                    with open(os.path.join(lroot, 'test_mask', seq,
                                           'generator_manifest.json'), 'w', encoding='utf-8') as f:
                        json.dump(generator_manifest('test', seq, sd, frames, placed, w, h), f,
                                  ensure_ascii=False, indent=2)
                    sev_levels.setdefault(f'{lv}/{seq}', st2)
                    print(f'        [{lv}] 组件={st2["n_components"]} '
                          f'S/M/L={st2["S_M_L"]["Block-S"]}/{st2["S_M_L"]["Block-M"]}/'
                          f'{st2["S_M_L"]["Block-L"]} 盲元比={100*st2["blind_ratio"]:.2f}%')

    with open(os.path.join(out_root, 'block_v1_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'generator': 'simulation/block_macrocompact_generator.py',
                   'generator_max_elongation': G.MAX_ELONGATION,
                   'seed_base': SEED_BASE, 'split_namespace': SPLIT_NAMESPACE,
                   'per_group': a.per_group, 'per_seq': per_seq,
                   'test_severity': sev_levels, 'n_components': len(all_meta)}, f,
                  ensure_ascii=False, indent=2)
    print(f'\n[*] 共 {len(all_meta)} 个 component，已写 {out_root}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
