import math

import cv2
import numpy as np

from simulation.fangzhen_block_only import (
    ALPHA_BBOX_DIAG, CONNECTIVITY, DIST_MASK_SIZE, MIN_COMPACTNESS, MIN_MAX_DEPTH,
    SCALE_GROUPS, _is_connected, geometry_of_offsets,
)
from simulation.fangzhen_adaptive import get_mostly_black_color, get_random_dark_color  # noqa: F401


MAX_ELONGATION = 1.50

BRIGHT_VALUE = 255
CORR_LEN = 3.0
MIN_DARK_CLUSTER = 2
SEED_MIN_DIST = 3

LOW_H = {2: (0.045, 0.090), 3: (0.020, 0.055)}
LOW_CAP = 0.13
A_COARSE_PX, CORR_COARSE = 1.10, 3.0
A_FINE_PX, CORR_FINE = 0.60, 1.4
ARC_PER_BIN = 1.2


#   DARK_SIZE_FRAC=0.30 / DARK_MAX_FRAC=0.12 / RIM_DITHER / CORR_LEN / MIN_DARK_CLUSTER


DARK_CFG = dict(f_dark=(0.30, 0.40), size=(2, 8), seed_inset=None)
DARK_SIZE_FRAC = 0.30
DARK_SMD_FRAC = 0.13
DARK_MAX_FRAC = 0.12
RIM_DITHER = 0.18

NEIGH8 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]

def _cyclic_noise(rng, K, amp_px, corr_bins):

    v = rng.normal(0.0, 1.0, K)
    k = np.exp(-0.5 * (np.arange(-8, 9) / corr_bins) ** 2)
    k /= k.sum()
    v = np.convolve(np.tile(v, 3), k, mode='same')[K:2 * K]
    return v * (amp_px / (v.std() + 1e-12))


def radial_profile(rng, target):


    R0 = math.sqrt(target / math.pi)
    K = max(32, int(round(2 * math.pi * max(R0, 1.0) / ARC_PER_BIN)))
    th = np.arange(K) * (2 * math.pi / K)
    f = np.zeros(K)
    for h, (aLo, aHi) in LOW_H.items():
        f += rng.uniform(aLo, aHi) * np.cos(h * th + rng.uniform(0.0, 2 * math.pi))
    f = np.clip(f, -LOW_CAP, LOW_CAP)
    R = R0 * (1.0 + f)
    R = R + _cyclic_noise(rng, K, A_COARSE_PX, CORR_COARSE)
    R = R + _cyclic_noise(rng, K, A_FINE_PX, CORR_FINE)
    A_est = 0.5 * float((R ** 2).sum()) * (2 * math.pi / K)
    R *= math.sqrt(target / A_est)
    return R, K


def grow_compact(rng, target):

    R, K = radial_profile(rng, target)
    S = int(math.ceil(2.3 * float(R.max()))) * 2 + 5
    c = S // 2
    two_pi = 2 * math.pi

    def budget(x, y):
        dx, dy = x - c, y - c
        r = math.hypot(dx, dy)
        k = int(((math.atan2(dy, dx) % two_pi) / two_pi) * K) % K
        return r - float(R[k])

    covered = {(c, c)}
    frontier = {(c + dx, c + dy) for dx, dy in NEIGH8}
    while True:
        best, bs = None, 0.0
        for p in frontier:
            b = budget(p[0], p[1])
            if b <= bs:
                bs, best = b, p
        if best is None:
            break
        covered.add(best); frontier.discard(best)
        for dx, dy in NEIGH8:
            q = (best[0] + dx, best[1] + dy)
            if q not in covered and 0 <= q[0] < S and 0 <= q[1] < S:
                frontier.add(q)
    mx = min(p[0] for p in covered); my = min(p[1] for p in covered)
    return {(x - mx, y - my) for x, y in covered}


def make_blob(rng, lo, hi):
    for _ in range(400):
        target = int(rng.integers(lo, hi + 1))
        P = grow_compact(rng, target)
        r = satisfies_all(P, lo, hi)
        if r is not None:
            return P, r[0], r[2], r[3]
    raise RuntimeError(f'{lo}-{hi}: 未通过约束')


def hole_count(mask):

    h, w = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8), connectivity=4)
    c = 0
    for i in range(1, n):
        x0, y0, bw, bh = (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                          int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]))
        if not (x0 == 0 or y0 == 0 or x0 + bw == w or y0 + bh == h):
            c += 1
    return c


def rasterize(P):
    xs = [p[0] for p in P]; ys = [p[1] for p in P]
    bw, bh = max(xs) + 1, max(ys) + 1
    m = np.zeros((bh, bw), np.uint8)
    for x, y in P:
        m[y, x] = 1
    return m, bw, bh


def outline_metrics(m):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c0 = max(cnts, key=cv2.contourArea)
    A = float(cv2.contourArea(c0))
    per = float(cv2.arcLength(c0, True))
    hull = cv2.convexHull(c0)
    hA = float(cv2.contourArea(hull)); hP = float(cv2.arcLength(hull, True))
    return dict(solidity=(A / hA if hA else 0.0),
                circularity=(4 * math.pi * A / (per * per) if per else 0.0),
                per_over_hull=(per / hP if hP else 0.0))


def satisfies_all(P, lo, hi):

    if not _is_connected(P):
        return None
    m, bw, bh = rasterize(P)
    if cv2.connectedComponentsWithStats(m, connectivity=CONNECTIVITY)[0] - 1 != 1:
        return None
    if hole_count(m) != 0:
        return None
    g = geometry_of_offsets(P)
    if not (lo <= g['area'] <= hi):
        return None
    if not (g['elongation'] <= MAX_ELONGATION + 1e-9
            and g['bbox_diag_over_sqrt_area'] <= ALPHA_BBOX_DIAG + 1e-9
            and g['compactness'] >= MIN_COMPACTNESS - 1e-9
            and g['max_depth'] >= MIN_MAX_DEPTH - 1e-9):
        return None
    return g, m, bw, bh


def _largest_dark_cluster(dark, bw, bh):
    if not dark:
        return 0
    dm = np.zeros((bh, bw), np.uint8)
    for (x, y) in dark:
        dm[y, x] = 1
    n, _, st, _ = cv2.connectedComponentsWithStats(dm, connectivity=CONNECTIVITY)
    return max(int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n))


def _rim_dither(P, dark, rng, p):

    rim = set()
    for (x, y) in dark:
        for dx, dy in NEIGH8:
            q = (x + dx, y + dy)
            if q in P and q not in dark:
                rim.add(q)
    for q in sorted(rim):
        if rng.random() < p:
            dark.add(q)
    return len(rim)


def assign_clustered(P, m, bw, bh, rng):


    global SEED_MIN_DIST
    eq = math.sqrt(len(P))
    cfg = dict(DARK_CFG)
    cfg['size'] = (2, max(3, int(round(DARK_SIZE_FRAC * eq))))
    base_smd = max(3, int(round(DARK_SMD_FRAC * eq)))
    cap = DARK_MAX_FRAC * len(P)
    best = None
    for k in range(3):
        SEED_MIN_DIST = base_smd + 2 * k
        rim_p = max(0.06, RIM_DITHER - 0.06 * k)

        d0, _F, _D, f_t, K, nseed = assign_response(P, m, bw, bh, cfg, rng)
        d0 = set(d0)


        nrim = _rim_dither(P, d0, rng, rim_p)
        lg = _largest_dark_cluster(d0, bw, bh)
        if best is None or lg < best[0]:
            best = (lg, d0, f_t, nseed, nrim, SEED_MIN_DIST, rim_p)
        if lg <= cap:
            break
    lg, dark, f_t, nseed, nrim, smd_used, rim_p_used = best
    out = {p: ('dark' if p in dark else 'bright') for p in P}
    return out, f_t, nseed, nrim, smd_used, lg, rim_p_used


def correlated_field(bw, bh, corr, rng):

    lw = max(2, int(round(bw / corr)))
    lh = max(2, int(round(bh / corr)))
    low = rng.random((lh, lw)).astype(np.float32)
    F = cv2.resize(low, (bw, bh), interpolation=cv2.INTER_LINEAR)
    return cv2.blur(F, (3, 3))


def grow_region(Fmap, member, seed, size, taken):

    region = {seed}
    taken.add(seed)
    frontier = {q for q in ((seed[0] + dx, seed[1] + dy) for dx, dy in NEIGH8)
                if q in member and q not in taken}
    while len(region) < size and frontier:
        p = min(frontier, key=lambda q: Fmap[q])
        frontier.discard(p)
        if p in taken:
            continue
        region.add(p); taken.add(p)
        for dx, dy in NEIGH8:
            q = (p[0] + dx, p[1] + dy)
            if q in member and q not in taken:
                frontier.add(q)
    return region


def assign_response(P, m, bw, bh, cfg, rng):

    D = cv2.distanceTransform(m, cv2.DIST_L2, DIST_MASK_SIZE)
    F = correlated_field(bw, bh, CORR_LEN, rng)
    member = set(P)
    Fmap = {p: float(F[p[1], p[0]]) for p in P}
    area = len(P)

    f_dark = float(rng.uniform(*cfg['f_dark']))
    lo_s, hi_s = cfg['size']
    mean_size = 0.5 * (lo_s + hi_s)
    K = max(2, int(round(f_dark * area / mean_size)))


    cand = sorted(P, key=lambda p: Fmap[p] + 1e-3 * float(rng.random()))
    if cfg['seed_inset'] is not None:
        inset = [p for p in cand if D[p[1], p[0]] >= cfg['seed_inset']]
        cand = inset if inset else cand
    seeds = []
    for p in cand:
        if all(max(abs(p[0] - q[0]), abs(p[1] - q[1])) >= SEED_MIN_DIST for q in seeds):
            seeds.append(p)
        if len(seeds) >= K:
            break

    taken = set()
    dark = set()
    for s in seeds:
        if s in taken:
            continue
        size = int(rng.integers(lo_s, hi_s + 1))
        dark |= grow_region(Fmap, member, s, size, taken)


    dm = np.zeros((bh, bw), np.uint8)
    for x, y in dark:
        dm[y, x] = 1
    n, lab, st, _ = cv2.connectedComponentsWithStats(dm, connectivity=CONNECTIVITY)
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) < MIN_DARK_CLUSTER:
            for (yy, xx) in np.argwhere(lab == i):
                dark.discard((int(xx), int(yy)))
    return dark, F, D, f_dark, K, len(seeds)
