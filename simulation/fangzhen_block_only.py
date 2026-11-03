import csv
import math
import os
import random

import cv2
import numpy as np

from simulation.fangzhen_adaptive import (
    get_mostly_black_color, get_random_dark_color,
)


ALPHA_BBOX_DIAG = 2.0
MAX_ELONGATION = 2.0
MIN_COMPACTNESS = 0.50
MIN_MAX_DEPTH = 2
CONNECTIVITY = 8
DIST_MASK_SIZE = 5

SCALE_GROUPS = (('Block-S', 64, 168), ('Block-M', 169, 440), ('Block-L', 441, 900))
RESPONSE_TYPES = ('bright', 'dark', 'mixed')
KINDS = ('irregular', 'nearrect')
MAX_TRIES_PER_BLOB = 400
PLACE_MARGIN = 3


def _disk_offsets(rng, target_area):

    aspect = rng.uniform(1.0, 2.0)
    r = math.sqrt(target_area / (math.pi * aspect))
    rx, ry = r * aspect, r
    pts = set()
    for dy in range(-int(math.ceil(ry)), int(math.ceil(ry)) + 1):
        for dx in range(-int(math.ceil(rx)), int(math.ceil(rx)) + 1):
            if (dx / max(rx, 1e-9)) ** 2 + (dy / max(ry, 1e-9)) ** 2 <= 1.0:
                pts.add((dx, dy))
    if not pts:
        pts = {(0, 0)}

    for _ in range(int(len(pts) * 0.45)):
        if rng.random() < 0.5 and len(pts) > 8:
            bx, by = rng.choice(sorted(pts))


            if all((bx + a, by + b) in pts for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                continue
            cand = pts - {(bx, by)}
            if _is_connected(cand):
                pts = cand
        else:
            bx, by = rng.choice(sorted(pts))
            dx, dy = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)])
            pts.add((bx + dx, by + dy))
    return pts


def _rect_offsets(rng, target_area):

    aspect = rng.uniform(1.0, 2.0)
    h = max(3, int(round(math.sqrt(target_area / aspect))))
    w = max(3, int(round(target_area / h)))
    pts = {(dx, dy) for dx in range(w) for dy in range(h)}
    order = sorted(pts)
    rng.shuffle(order)
    n_rm = int(len(pts) * rng.uniform(0.05, 0.25))
    removed = 0
    for (px, py) in order:
        if removed >= n_rm:
            break

        if all((px + a, py + b) in pts for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            continue
        cand = pts - {(px, py)}
        if _is_connected(cand):
            pts = cand
            removed += 1
    return pts


def _is_connected(pts):
    if not pts:
        return False
    pts = set(pts)
    seed = next(iter(pts))
    seen = {seed}
    stack = [seed]
    while stack:
        x, y = stack.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q in pts and q not in seen:
                    seen.add(q)
                    stack.append(q)
    return len(seen) == len(pts)


def geometry_of_offsets(pts):

    a = len(pts)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    bw = max(xs) - min(xs) + 1
    bh = max(ys) - min(ys) + 1
    m = np.zeros((bh, bw), np.uint8)
    for x, y in pts:
        m[y - min(ys), x - min(xs)] = 1
    d = cv2.distanceTransform(m, cv2.DIST_L2, DIST_MASK_SIZE)
    dv = d[m > 0]
    return dict(area=int(a), bbox_w=int(bw), bbox_h=int(bh),
                equivalent_side=float(math.sqrt(a)),
                elongation=float(max(bw, bh) / max(min(bw, bh), 1)),
                compactness=float(a / (bw * bh)),
                bbox_diag_over_sqrt_area=float(math.hypot(bw, bh) / math.sqrt(a)),
                max_depth=float(dv.max()) if dv.size else 0.0,
                mean_depth=float(dv.mean()) if dv.size else 0.0)


def satisfies_constraints(g):
    return (g['bbox_diag_over_sqrt_area'] <= ALPHA_BBOX_DIAG + 1e-9 and
            g['elongation'] <= MAX_ELONGATION + 1e-9 and
            g['compactness'] >= MIN_COMPACTNESS - 1e-9 and
            g['max_depth'] >= MIN_MAX_DEPTH - 1e-9 and
            _is_connected_geom(g))


def _is_connected_geom(g):
    return True


def make_blob(rng, group, lo, hi):

    kind = rng.choice(KINDS)
    for _ in range(MAX_TRIES_PER_BLOB):
        target = rng.randint(lo, hi)
        pts = _disk_offsets(rng, target) if kind == 'irregular' else _rect_offsets(rng, target)
        if not _is_connected(pts):
            continue
        g = geometry_of_offsets(pts)
        if not (lo <= g['area'] <= hi):
            continue
        if not satisfies_constraints(g):
            continue
        return pts, g, kind
    return None, None, None


def _too_close(occupied, pts, cx, cy, margin=PLACE_MARGIN):
    for x, y in pts:
        ax, ay = cx + x, cy + y
        for dx in range(-margin, margin + 1):
            for dy in range(-margin, margin + 1):
                if (ax + dx, ay + dy) in occupied:
                    return True
    return False


def place_blobs(w, h, rng, per_group, margin_block):

    occupied = set()
    placed = []          # (offsets, geometry, kind, cx, cy, group, response)
    for (name, lo, hi) in SCALE_GROUPS:
        n_ok = 0
        for _ in range(per_group * 60):
            if n_ok >= per_group:
                break
            pts, g, kind = make_blob(rng, name, lo, hi)
            if pts is None:
                continue
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
            cx = rng.randint(margin_block + bw, w - margin_block - bw)
            cy = rng.randint(margin_block + bh, h - margin_block - bh)
            if _too_close(occupied, pts, cx, cy):
                continue
            for x, y in pts:
                occupied.add((cx + x, cy + y))
            placed.append((pts, g, kind, cx, cy, name,
                           RESPONSE_TYPES[n_ok % len(RESPONSE_TYPES)]))
            n_ok += 1
        if n_ok < per_group:
            raise RuntimeError(f'{name}: 只放置了 {n_ok}/{per_group} 个（放宽画布或减小 margin）')
    return placed


def assign_values(rng, pts, response):

    out = {}
    for p in pts:
        if response == 'bright':
            out[p] = 255 if rng.random() < 0.80 else get_random_dark_color()
        elif response == 'dark':
            out[p] = get_mostly_black_color() if rng.random() < 0.90 else 255
        else:                                    # mixed
            out[p] = 255 if rng.random() < 0.50 else get_random_dark_color()
    return out


def write_coords_csv(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        wri = csv.writer(f)
        wri.writerow(['x', 'y', 'original_gray', 'simulated_gray'])
        for (x, y, orig, sim) in records:
            wri.writerow([x, y, orig, sim])


def write_metadata_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ['component_id', 'area', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h',
            'equivalent_side', 'elongation', 'compactness', 'bbox_diag_over_sqrt_area',
            'max_depth', 'mean_depth', 'response_type', 'scale_group']
    with open(path, 'w', encoding='utf-8', newline='') as f:
        wri = csv.DictWriter(f, fieldnames=cols)
        wri.writeheader()
        for r in rows:
            wri.writerow({k: r[k] for k in cols})


def run_block_simulation(src_dir, dst_dir, mask_dir, rng_seed=20261007,
                         per_group=6, max_frames=0):


    rng = random.Random(rng_seed)
    frames = sorted([f for f in os.listdir(src_dir) if f.lower().endswith('.png')],
                    key=lambda s: int(''.join(ch for ch in s if ch.isdigit()) or 0))
    if max_frames:
        frames = frames[:max_frames]
    if not frames:
        return [], None, None, None, {}

    img0 = cv2.imread(os.path.join(src_dir, frames[0]), cv2.IMREAD_GRAYSCALE)
    h, w = img0.shape[:2]
    margin_block = max(20, int(120 * (min(w, h) / 512.0)))

    placed = place_blobs(w, h, rng, per_group, margin_block)

    pixel_val = {}     # (x,y) -> simulated gray
    owner = {}         # (x,y) -> component index
    meta = []
    for ci, (pts, g, kind, cx, cy, group, response) in enumerate(placed, start=1):
        vals = assign_values(rng, pts, response)
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        for p, v in vals.items():
            ax, ay = cx + p[0], cy + p[1]
            pixel_val[(ax, ay)] = v
            owner[(ax, ay)] = ci
        meta.append(dict(component_id=ci, area=g['area'],
                         bbox_x=cx + min(xs), bbox_y=cy + min(ys),
                         bbox_w=g['bbox_w'], bbox_h=g['bbox_h'],
                         equivalent_side=g['equivalent_side'], elongation=g['elongation'],
                         compactness=g['compactness'],
                         bbox_diag_over_sqrt_area=g['bbox_diag_over_sqrt_area'],
                         max_depth=g['max_depth'], mean_depth=g['mean_depth'],
                         response_type=response, scale_group=group, kind=kind))

    mask = np.zeros((h, w), np.uint8)
    for (x, y) in pixel_val:
        mask[y, x] = 1
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, DIST_MASK_SIZE)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=CONNECTIVITY)


    os.makedirs(dst_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    for fn in frames:
        img = cv2.imread(os.path.join(src_dir, fn), cv2.IMREAD_GRAYSCALE)
        out = img.copy()
        for (x, y), v in pixel_val.items():
            out[y, x] = v
        cv2.imwrite(os.path.join(dst_dir, fn), out)


    recs_all = [(x, y, int(img0[y, x]), int(v)) for (x, y), v in pixel_val.items()]
    write_coords_csv(os.path.join(mask_dir, 'blind_pixel_coords.csv'), recs_all)
    write_metadata_csv(os.path.join(mask_dir, 'component_metadata.csv'), meta)

    dv = depth[mask > 0]
    st = dict(n_components=int(n_lab - 1), n_blobs=len(placed),
              n_pixels=int(mask.sum()), image_px=int(h * w),
              blind_ratio=float(mask.sum() / (h * w)),
              depth_hist={f'{a:g}-{b:g}': float(((dv >= a) & (dv < b)).mean()) if dv.size else 0.0
                          for a, b in ((1, 2), (2, 4), (4, 6))},
              depth_ge6=float((dv >= 6).mean()) if dv.size else 0.0)
    return meta, depth, labels, mask, st
