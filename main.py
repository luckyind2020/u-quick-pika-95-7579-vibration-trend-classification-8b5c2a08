#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR/<id>.in
({"timestamps": [...], "values": [...]}) and writes
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR/<id>.out.

Pure Python 3.13 standard library, deterministic, no network.

Method
------
1. Floor detection. Inactive periods log near-constant low floor readings,
   a tight low cluster separated from the operating level by a large
   multiplicative gap. A genuine low baseline (e.g. before a step) is only
   mistaken for a floor when the gap is huge (the floor sits an order of
   magnitude below the operating level) or when the low readings interleave
   in time with high ones (floors recur through the series; a pre-step
   baseline does not).
2. Rules A/B on the active readings: fewer than 15 active readings, or an
   active span under 14 days, is insufficient_data.
3. Shape analysis on time-binned medians of the active readings (robust
   to glitches, bursts, cycles and heavy-tailed noise). A spike is found
   first (peak far above baseline, mostly recovered by the end, elevation
   lasting at least ~2.5 days); otherwise a single changepoint scan
   (step vs. rising-line model, L1 cost) locates the departure, and the
   post-onset shape decides sustained_rise vs step_stable.
4. Onset is refined to the midpoint of the bracketing active readings,
   or, for a gradual rise, to where the fitted post-onset line crosses
   the pre-onset level. A change is only confirmed with >= 6 active
   readings spanning >= 10 days before onset and >= 7 spanning >= 14
   days after it; otherwise it is insufficient_data.
"""
import json
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _med(xs):
    return median(xs)


def detect_active(ts, vs):
    """Boolean list: True where the reading is an active (operating) reading.

    Inactive periods log near-constant low floor readings. On a log scale
    they form a cluster well below the operating level; an Otsu split on
    log10(values) finds the candidate separation even when a few
    intermediate readings (transient decays) bridge the gap. A genuine low
    baseline (e.g. before a step) is only mistaken for a floor when the
    gap is huge (the floor sits an order of magnitude below the operating
    level) or when the low readings interleave in time with high ones
    (floors recur through the series; a pre-step baseline does not).
    """
    import math

    n = len(vs)
    xs = sorted(math.log10(v) for v in vs if v > 0)
    if len(xs) < 4:
        return [True] * n
    # Otsu split on log values: maximise between-class variance.
    total = sum(xs)
    best_k, best_score = -1, -1.0
    left_sum = 0.0
    for k in range(1, len(xs)):
        left_sum += xs[k - 1]
        w0, w1 = k, len(xs) - k
        if w1 == 0:
            break
        mu0 = left_sum / w0
        mu1 = (total - left_sum) / w1
        score = w0 * w1 * (mu0 - mu1) ** 2
        if score > best_score:
            best_score, best_k = score, k
    if best_k < 0:
        return [True] * n
    mu0 = sum(xs[:best_k]) / best_k
    mu1 = sum(xs[best_k:]) / (len(xs) - best_k)
    if mu1 - mu0 < 0.3:
        return [True] * n
    thr = 10 ** ((mu0 + mu1) / 2.0)
    low = [v < thr for v in vs]
    n_low = sum(low)
    if n_low < 2 or n_low >= n - 3:
        return [True] * n
    low_med = _med([v for v, f in zip(vs, low) if f])
    high_med = _med([v for v, f in zip(vs, low) if not f])
    if high_med > 0 and low_med <= 0.12 * high_med:
        return [not f for f in low]
    act_t = [t for t, f in zip(ts, low) if not f]
    ina_t = [t for t, f in zip(ts, low) if f]
    if act_t and ina_t and any(t > _med(act_t) for t in ina_t):
        return [not f for f in low]
    return [True] * n


def bin_medians(ts, vs, nbins):
    """Time-binned medians: [(center, median, count)] for non-empty bins."""
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0:
        return [(t0, _med(vs), len(vs))]
    width = span / nbins
    bins = [[] for _ in range(nbins)]
    for t, v in zip(ts, vs):
        j = int((t - t0) / width)
        if j >= nbins:
            j = nbins - 1
        bins[j].append(v)
    out = []
    for j, b in enumerate(bins):
        if b:
            out.append((t0 + (j + 0.5) * width, _med(b), len(b)))
    return out


def _linfit(xs, ys):
    """Least-squares line (slope, intercept); None when degenerate."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def best_split(bins):
    """Best single changepoint over bin medians.

    Returns (cost, split_index, kind, pre_level, info) where kind is
    "step" (info = post median) or "rise" (info = (slope, intercept)).
    """
    m = len(bins)
    if m < 6:
        return None
    cs = [b[0] for b in bins]
    ms = [b[1] for b in bins]
    best = None
    for j0 in range(3, m - 2):
        pre = _med(ms[:j0])
        post = ms[j0:]
        post_med = _med(post)
        step_cost = sum(abs(x - pre) for x in ms[:j0])
        step_cost += sum(abs(x - post_med) for x in post)
        cost, kind, info = step_cost, "step", post_med
        if len(post) >= 3:
            fit = _linfit(cs[j0:], post)
            if fit is not None and fit[0] > 0:
                slope, icept = fit
                rise_cost = sum(abs(x - pre) for x in ms[:j0])
                rise_cost += sum(
                    abs(y - (slope * x + icept)) for x, y in zip(cs[j0:], post)
                )
                if rise_cost < cost:
                    cost, kind, info = rise_cost, "rise", (slope, icept)
        if best is None or cost < best[0]:
            best = (cost, j0, kind, pre, info)
    return best


def _crossing_onset(at, av, base, top, persist_days=None):
    """First sustained crossing of the mid-level between base and top.

    A crossing counts when at least 5 of the next 7 active readings stay
    above the mid-level; for a lasting change (persist_days given) the
    median of the readings in the following persist_days must also stay
    above it, so a brief restart transient cannot trigger it.
    Returns the midpoint of the bracketing active readings, else None.
    """
    thr = base + 0.5 * (top - base)
    n = len(at)
    for i in range(n):
        if av[i] <= thr:
            continue
        nxt = av[i : i + 7]
        if len(nxt) < 5 or sum(1 for v in nxt if v > thr) < 5:
            continue
        if persist_days is not None:
            fut = [v for t, v in zip(at[i:], av[i:]) if t <= at[i] + persist_days]
            if len(fut) >= 4:
                above = sum(1 for v in fut if v > thr)
                if _med(fut) <= thr or above < 0.7 * len(fut):
                    continue
        prev_t = at[i - 1] if i > 0 else at[i]
        return (prev_t + at[i]) / 2.0
    return None


def _onset_from_bins(at, av, c_split, base):
    """Midpoint of the active readings bracketing the departure."""
    thr = base * 1.15
    t_lo = None
    t_hi = None
    for t, v in zip(at, av):
        if t < c_split and v <= thr:
            t_lo = t
        if t >= c_split and v > thr and t_hi is None:
            t_hi = t
    if t_lo is not None and t_hi is not None:
        return (t_lo + t_hi) / 2.0
    return c_split


def _confirm(label, onset, at):
    """A change counts only with enough active readings on both sides."""
    pre = [t for t in at if t < onset]
    post = [t for t in at if t >= onset]
    if len(pre) < 6 or (len(pre) >= 2 and pre[-1] - pre[0] < 10):
        return "insufficient_data", None
    if len(post) < 7 or (len(post) >= 2 and post[-1] - post[0] < 14):
        return "insufficient_data", None
    onset = min(max(onset, at[0]), at[-1])
    return label, onset


def classify(ts, vs):
    active = detect_active(ts, vs)
    at = [t for t, a in zip(ts, active) if a]
    av = [v for v, a in zip(vs, active) if a]
    if len(at) < 15:
        return "insufficient_data", None
    span = at[-1] - at[0]
    if span < 14:
        return "insufficient_data", None

    bins = None
    for nb in (24, 16, 12):
        b = bin_medians(at, av, nb)
        if bins is None or len(b) > len(bins):
            bins = b
        if len(b) >= 6:
            break
    cs = [b[0] for b in bins]
    ms = [b[1] for b in bins]
    t0, t1 = at[0], at[-1]
    width = (cs[-1] - cs[0]) / max(1, len(cs) - 1)
    # Robust baseline: low quantile of the first-half bins (a restart
    # transient can inflate the first bins); noise from first-half
    # bin-to-bin jitter, capped so the gate never goes absurd.
    half = [m for c, m in zip(cs, ms) if c <= t0 + span / 2]
    srt = sorted(half)
    base0 = srt[max(0, len(srt) // 4)] if srt else _med(ms[:3])
    diffs = []
    for j in range(len(ms) - 1):
        if cs[j + 1] - cs[j] <= 2.5 * width and cs[j] <= t0 + span / 2:
            diffs.append(abs(ms[j + 1] - ms[j]))
    noise = _med(diffs) if diffs else 0.05 * base0
    noise = min(noise, 0.10 * base0)
    peak = max(ms)
    if peak - base0 <= max(0.18 * base0, 3 * noise):
        return "no_change", None

    # Spike first: a clear peak, mostly recovered by the end, lasting days.
    end_level = _med(ms[-3:])
    pk = ms.index(peak)
    if peak >= base0 * 1.40 and end_level <= base0 + 0.5 * (peak - base0):
        lo = pk
        while lo > 0 and cs[lo] - cs[lo - 1] <= 1.5 * width and ms[lo - 1] > base0 * 1.15:
            lo -= 1
        hi = pk
        while (
            hi < len(ms) - 1
            and cs[hi + 1] - cs[hi] <= 1.5 * width
            and ms[hi + 1] > base0 * 1.15
        ):
            hi += 1
        if (cs[hi] - cs[lo]) + width >= 2.5:
            onset = _crossing_onset(at, av, base0, peak)
            if onset is None:
                onset = _onset_from_bins(at, av, cs[lo], base0)
            return _confirm("spike_recovery", onset, at)

    split = best_split(bins)
    if split is None:
        return "no_change", None
    _, j0, kind, pre, info = split
    base = _med(ms[:j0]) if j0 >= 2 else base0
    post_med = _med(ms[j0:])
    if peak - base <= max(0.18 * base, 3 * noise):
        return "no_change", None
    end_level = _med(ms[-3:])
    if end_level <= base * 1.15:
        return "no_change", None

    step_onset = _crossing_onset(at, av, base, end_level, persist_days=14)
    anchor = step_onset if step_onset is not None else cs[j0]
    post_span = t1 - anchor
    mid = [
        m
        for c, m in zip(cs, ms)
        if anchor + 0.30 * post_span <= c <= anchor + 0.55 * post_span
    ]
    late = [m for c, m in zip(cs, ms) if c >= anchor + 0.80 * post_span]
    mid_level = _med(mid) if mid else post_med
    late_level = _med(late) if late else end_level
    if mid_level > 0 and (late_level - mid_level) > 0.08 * mid_level:
        label = "sustained_rise"
        onset = None
        if len(ms[j0:]) >= 3:
            fit = _linfit(cs[j0:], ms[j0:])
            if fit is not None and fit[0] > 0:
                onset = (base - fit[1]) / fit[0]
                onset = min(max(onset, cs[j0] - 2 * width), cs[j0] + width)
        if onset is None:
            onset = step_onset if step_onset is not None else cs[j0]
    else:
        label = "step_stable"
        onset = (
            step_onset
            if step_onset is not None
            else _onset_from_bins(at, av, cs[j0], base)
        )
    return _confirm(label, onset, at)


def process(inp_path, out_path):
    with open(inp_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": (round(onset, 4) if onset is not None else None)}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        process(os.path.join(in_dir, fn), os.path.join(out_dir, fn[:-3] + ".out"))


if __name__ == "__main__":
    main()
