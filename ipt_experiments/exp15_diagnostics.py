"""Post-selection diagnostics. Inputs from the model are detached CPU arrays."""

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from models.candidate_reliability import NEIGHBORS
from .evaluation import _ground_truth_blind_mask, _psnr_from_sse, write_csv
from .phase4_data import KEYS
from .training import _atomic_json


def ratio(a, b):
    return float(a / b) if b else None


class Distribution:
    def __init__(self):
        self.hist = np.zeros(1001, dtype=np.int64)
        self.total = 0.0

    def add(self, values):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Invalid reliability sample")
        self.total += float(values.sum(dtype=np.float64))
        self.hist += np.bincount(
            np.floor(values.astype(np.float64) * 1000).astype(np.int32).ravel(), minlength=1001
        )

    def report(self):
        cdf = self.hist.cumsum()
        n = int(cdf[-1])
        return dict(
            n=n,
            mean=ratio(self.total, n),
            quantile_lower_edges={
                str(q): int(cdf.searchsorted(math.ceil(n * q))) / 1000 if n else None
                for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
            },
            histogram=self.hist.tolist(),
        )


def detection(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        iou=ratio(tp, tp + fp + fn),
    )


class Diagnostics:
    def __init__(self):
        self.cache = {}
        self.hist = {k: Distribution() for k in ("P_valid", "R_valid", "R_all")}
        self.ibpd = defaultdict(Counter)
        self.counts = Counter()
        self.groups = defaultdict(lambda: np.zeros((3, 37), np.float64))

    def add(self, row, trace, delta, masks, gt, spatial, final):
        source, p, v, r = (a[0].detach().cpu().numpy() for a in trace)
        for t in NEIGHBORS:
            # Score the original, unwarped detector in its own frame coordinates.
            truth = _ground_truth_blind_mask(
                Path(row["mask_path"]).parents[1],
                Path(row["image"]),
                Path(row[KEYS[t]]).name,
                *gt.shape,
                self.cache,
            )
            pred = source[0, t] >= 0.5
            stats = dict(
                tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()), fn=int((~pred & truth).sum())
            )
            for key in ("all", str(t)):
                self.ibpd[key].update(stats)
        valid = v.astype(bool)
        if not np.isfinite(source).all() or not np.isfinite(delta).all() or np.any(r[~valid] != 0):
            raise ValueError("Invalid Exp15 diagnostics")
        self.hist["P_valid"].add(p[valid])
        self.hist["R_valid"].add(r[valid])
        self.hist["R_all"].add(r)
        geometric = valid.sum(0)
        reliable = (r > 0.5).sum(0)
        zero = (r == 0).all(0)
        d = np.abs(delta.astype(np.float64))
        self.counts.update(
            pixels=gt.size,
            valid=int(geometric.sum()),
            none=int((reliable == 0).sum()),
            zero=int(zero.sum()),
            zero_abs=float(d[zero].sum()),
            zero_nonzero_delta=int((d[zero] > 0).sum()),
        )
        errors = [np.square(y - gt, dtype=np.float64) for y in (spatial, final)]
        for name, m in masks.items():
            self.counts[name + "_pixels"] += int(m.sum())
            self.counts[name + "_delta"] += float(d[m].sum())
            for kind, c in (("V", geometric), ("R_gt_0.5", reliable)):
                values = self.groups[(kind, name)]
                index = c[m]
                values[0] += np.bincount(index, minlength=37)
                for i, err in enumerate(errors, 1):
                    values[i] += np.bincount(index, weights=err[m], minlength=37)

    def save(self, out):
        rows = []
        for (kind, name), data in self.groups.items():
            for k, (n, a, b) in enumerate(data.T):
                gain = _psnr_from_sse(b, n) - _psnr_from_sse(a, n) if n else None
                rows.append(
                    dict(
                        count_type=kind,
                        region=name,
                        candidates=k,
                        pixels=int(n),
                        spatial_sse=a,
                        exp15_sse=b,
                        gain_db=gain,
                    )
                )
        write_csv(out / "count_vs_gain.csv", rows)
        c = self.counts
        result = dict(
            thresholds=dict(
                blind="source >= 0.5",
                reliable="R > 0.5",
                zero="all R == 0",
                quantiles="nearest rank, lower edge, width 0.001, atom at 1",
            ),
            counts=dict(c),
            geometric_valid_ratio=ratio(c["valid"], 36 * c["pixels"]),
            no_reliable_ratio=ratio(c["none"], c["pixels"]),
            all_zero_ratio=ratio(c["zero"], c["pixels"]),
            all_zero_mean_abs_delta=ratio(c["zero_abs"], c["zero"]),
            mean_abs_delta={
                k[:-6]: ratio(v, c[k[:-6] + "_pixels"])
                for k, v in c.items()
                if k.endswith("_delta") and k != "zero_nonzero_delta"
            },
            ibpd={key: detection(cnt) for key, cnt in self.ibpd.items()},
            distributions={key: dist.report() for key, dist in self.hist.items()},
        )
        _atomic_json(out / "diagnostics.json", result)
        return result
