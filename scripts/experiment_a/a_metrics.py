"""Validation-only decomposition. No model selection or filesystem access."""

import math

import numpy as np

from ipt_experiments.evaluation import _psnr_from_sse
from ipt_experiments.paired_outputs import masks_for, region_sums

REGIONS = ("full", "blind", "interior", "depth_2_4", "depth_4_6", "depth_ge6", "boundary", "non_blind")
PRIMARY = ("full", "interior", "depth_ge6")
RULE = dict(full=0.020, depth_ge6=0.050, interior=0.030, blind=0.0, boundary=-0.050)
SEQUENCE_MIN = -0.10
DEEP = "depth_ge6"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def ratio(x, y):
    return float(x / y) if y else None


def eq(x, y, where):
    check(math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-8), f"{where}: {x} != {y}")


def frame(gt, blind, spatial, final, delta, gate, raw_gate):
    check(gt.dtype == np.uint8 and gt.ndim == 2 and blind.dtype == bool, "invalid GT")
    for a in (blind, spatial, final, delta, gate, raw_gate):
        check(a.shape == gt.shape and np.isfinite(a).all(), "invalid tensor")
    for a in (spatial, final, delta):
        check(a.dtype == np.float32, "expected FP32")
    check(gate.dtype == raw_gate.dtype == bool and not (raw_gate & ~gate).any(), "invalid fill")
    check(np.array_equal(spatial[~gate], final[~gate]), "Output changed outside paper_fill")
    check(np.all((spatial >= 0) & (spatial <= 1) & (final >= 0) & (final <= 1)), "unclipped predictions")
    masks, parts = masks_for(blind)
    unclipped = spatial + delta
    clipped = gate & ((unclipped < 0) | (unclipped > 1))
    center = np.zeros_like(blind)
    y, x = [(s - 128) // 2 for s in gt.shape]
    check(min(y, x) >= 0, "invalid center supervision")
    center[y : y + 128, x : x + 128] = True
    pred = {"res": spatial.astype(np.float64) * 255, "net": final.astype(np.float64) * 255}
    totals = {k: region_sums(v, gt, masks, parts) for k, v in pred.items()}
    squared = {k: np.square(v - gt) for k, v in pred.items()}
    values = {}
    for k in REGIONS:
        m = masks[k]
        d = dict(
            pixels=int(m.sum()),
            on_pixels=int((m & gate).sum()),
            raw_on_pixels=int((m & raw_gate).sum()),
            center_pixels=int((m & center).sum()),
            clipped_pixels=int((m & clipped).sum()),
        )
        for node, err in squared.items():
            d[node + "_sse"] = totals[node][k][1]
            for zone, mask in (("on", gate), ("off", ~gate), ("center", center), ("outer", ~center)):
                d[f"{node}_{zone}_sse"] = float(err[m & mask].sum(dtype=np.float64))
        values[k] = d
    m = masks[DEEP]
    yy, xx = np.nonzero(m)
    # Store primitive, unrounded inputs to support an independent global tail audit.
    deep = dict(
        y=yy.astype("int32"),
        x=xx.astype("int32"),
        gt=gt[m],
        res=spatial[m],
        net=final[m],
        delta=delta[m],
        gate=gate[m],
        raw_gate=raw_gate[m],
    )
    return values, deep


def pooled(samples):
    rows = {}
    for k in REGIONS:
        d = {f: (sum if f.endswith("pixels") else math.fsum)(s[k][f] for s in samples) for f in samples[0][k]}
        n = d["pixels"]
        d.update(
            off_pixels=n - d["on_pixels"],
            coverage=ratio(d["on_pixels"], n),
            raw_coverage=ratio(d["raw_on_pixels"], n),
            clip_rate=ratio(d["clipped_pixels"], n),
        )
        for p in ("res", "net"):
            s = d[p + "_sse"]
            eq(s, d[p + "_on_sse"] + d[p + "_off_sse"], "gate SSE")
            eq(s, d[p + "_center_sse"] + d[p + "_outer_sse"], "center SSE")
            d[p + "_psnr"] = _psnr_from_sse(s, n) if n else None
            d[p + "_off_share"] = ratio(d[p + "_off_sse"], s)
            d[p + "_on_share"] = ratio(d[p + "_on_sse"], s)
        eq(d["res_off_sse"], d["net_off_sse"], "frozen SSE")
        d["gain_db"] = d["net_psnr"] - d["res_psnr"] if n else None
        d["sse_reduction"] = d["res_sse"] - d["net_sse"]
        d["reduction_ratio"] = ratio(d["sse_reduction"], d["res_sse"])
        d["ideal_gain_ceiling_db"] = (
            10 * math.log10(d["net_sse"] / d["net_off_sse"]) if n and d["net_off_sse"] else None
        )
        rows[k] = d
    for k in REGIONS:
        rows[k]["net_share_full_sse"] = ratio(rows[k]["net_sse"], rows["full"]["net_sse"])
    return rows


def tail(e2, full_sse, gate):
    # Concatenate raw squared errors BEFORE sorting, with stable frame/row/column tie-breaking.
    n = len(e2)
    total = float(e2.sum())
    idx = np.argsort(-e2, kind="stable")
    top = idx[: (n + 99) // 100]
    s = float(e2[top].sum())
    k50 = int(np.searchsorted(np.cumsum(e2[idx]), total * 0.50)) + 1 if total else None
    return dict(
        pixels=n,
        deep_sse=total,
        top1_pixels=len(top),
        top1_sse=s,
        top1_deep_share=ratio(s, total),
        top1_full_share=ratio(s, full_sse),
        top1_on_sse=float(e2[top][gate[top]].sum()),
        top1_off_sse=float(e2[top][~gate[top]].sum()),
        top10_deep_share=ratio(float(e2[idx[: (n + 9) // 10]].sum()), total),
        fraction_for_half_sse=ratio(k50, n) if k50 else None,
        median_abs_error=float(np.median(np.sqrt(e2))) if n else None,
        cutoff_abs_error=float(np.sqrt(e2[top[-1]])) if n else None,
        remaining_rmse=math.sqrt(max(0, total - s) / (n - len(top))) if n > len(top) else None,
    )


def deep_stats(a, rows):
    gate = a["gate"]
    gt = a["gt"].astype(np.float64)
    r = a["res"].astype(np.float64) * 255
    d = a["delta"].astype(np.float64) * 255
    e2 = np.square(a["net"].astype(np.float64) * 255 - gt)
    eq(float(e2.sum()), rows[DEEP]["net_sse"], "deep re-pool")
    eq(float(e2[~gate].sum()), rows[DEEP]["net_off_sse"], "deep closed")
    eq(float(np.square(r - gt).sum()), rows[DEEP]["res_sse"], "spatial deep re-pool")
    summary = tail(e2, rows["full"]["net_sse"], gate)
    summary.update({"res_" + k: v for k, v in tail(np.square(r - gt), rows["full"]["res_sse"], gate).items()})
    target = gt - r
    # Exclusive classes on open pixels, computed before clipping. SSE always comes from Y_final.
    opposite = target * d < 0
    small = np.abs(d) < np.abs(target)
    large = np.abs(d) > np.abs(target)
    classes = dict(
        missed=~gate,
        opposite=gate & opposite,
        short=gate & ~opposite & small,
        excess=gate & ~opposite & large,
        exact=gate & (d == target),
    )
    check(np.all(sum(x.astype(int) for x in classes.values()) == 1), "deep class mismatch")
    unclipped = a["res"] + a["delta"]
    classes["clipped"] = gate & ((unclipped < 0) | (unclipped > 1))
    classes["worse_than_res"] = gate & (e2 > np.square(r - gt))
    for name, m in classes.items():
        summary[name + "_pixels"] = int(m.sum())
        summary[name + "_sse"] = float(e2[m].sum())
    eq(
        sum(summary[k + "_sse"] for k in ("missed", "opposite", "short", "excess", "exact")),
        summary["deep_sse"],
        "residual partition",
    )
    t, p = target[gate], d[gate]
    summary.update(
        on_pixels=len(t),
        on_residual_sse=float(np.square(t - p).sum()),
        on_residual_mse=ratio(float(np.square(t - p).sum()), len(t)),
        on_delta_target_std_ratio=ratio(float(p.std()), float(t.std())) if len(t) else None,
        on_pearson=float(np.corrcoef(t, p)[0, 1]) if len(t) > 1 and t.std() and p.std() else None,
    )
    return summary


def decide(result):
    """Apply section 5 once, before any follow-up. Exact ties retain the earlier checkpoint."""
    ref = result["E1"]

    def score(data, scope, k):
        v = data["regions"][scope][k]["net_psnr"]
        check(v is not None and math.isfinite(v), f"Missing required PSNR: {scope}/{k}")
        return v

    diff = {}
    for name, data in result.items():
        changes = {
            scope: {
                k: score(data, scope, k) - score(ref, scope, k) for k in (RULE if scope == "all" else PRIMARY)
            }
            for scope in ("all", "001", "002")
        }
        failed = [k for k, v in RULE.items() if changes["all"][k] < v]
        failed += [seq + "/" + k for seq in ("001", "002") for k in PRIMARY if changes[seq][k] < SEQUENCE_MIN]
        diff[name] = dict(changes=changes, failed=failed)
    passed = [name for name, v in diff.items() if not v["failed"]]
    pick = (
        max(passed, key=lambda name: (*(score(result[name], "all", k) for k in RULE), -result[name]["epoch"]))
        if passed
        else None
    )
    blocked = []
    for k in PRIMARY:
        r = ref["regions"]["all"][k]
        if not r["net_sse"] or (r["net_off_sse"] and r["ideal_gain_ceiling_db"] < RULE[k]):
            blocked.append(k)
    return dict(
        delta_vs_E1=diff, qualified=passed, selected=pick, retained=pick or "E1", ceiling_blocks=blocked
    )
