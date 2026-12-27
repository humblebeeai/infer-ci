"""The bootstrap distribution behind each interval, for infer.web-style histograms.

``compare_models`` and ``verification_rate_ci`` build the full distribution of
resampled values, compute the percentile interval from it and drop it: the
result has no ``return_samples`` option. ``capture()`` keeps a reference to
that exact array while infer-ci runs, by wrapping the helper both functions
pass it to (``ci_result_from_bootstrap``). Nothing is recomputed.

``attach()`` then checks every captured array against its result: the
percentile interval of its finite values must equal ``ci_lower`` and
``ci_upper`` and their count must equal ``n_valid``. A result whose array does
not pass gets no histogram, so a picture can never disagree with the numbers.
"""

import threading
from contextlib import contextmanager

import numpy as np

import infer_ci.comparison as _comparison

try:
    import infer_ci.verification.rates as _verification  # infer-ci 0.4.0 and later
except ModuleNotFoundError:
    import infer_ci.verification as _verification  # 0.3.0, which the Dockerfile installs

BINS = 40  # as in infer.web
_LOCK = threading.Lock()


@contextmanager
def capture():
    """Collect ``(metric, is_diff, distribution)`` for every bootstrap result built inside."""
    captured = []
    modules = (_comparison, _verification)
    with _LOCK:
        originals = {m: m.ci_result_from_bootstrap for m in modules}

        def make_spy(original):
            def spy(boot, *args, **kwargs):
                extra = kwargs.get("extra") or {}
                captured.append((kwargs.get("metric"), "difference" in extra,
                                 np.array(boot.distribution, dtype=np.float64)))
                return original(boot, *args, **kwargs)
            return spy

        try:
            for m in modules:
                m.ci_result_from_bootstrap = make_spy(originals[m])
            yield captured
        finally:
            for m in modules:
                m.ci_result_from_bootstrap = originals[m]


def _matches(dist, result, confidence):
    valid = dist[np.isfinite(dist)]
    if result["n_valid"] is not None and valid.size != result["n_valid"]:
        return False
    if result["ci_lower"] is None and result["ci_upper"] is None:
        return valid.size > 0
    if valid.size == 0:
        return False
    alpha = 1.0 - confidence
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2], method="linear")
    return float(lo) == result["ci_lower"] and float(hi) == result["ci_upper"]


def _edges(valid):
    """Bin edges. A metric on n samples only takes values on a grid (k/n for
    accuracy); equal-width bins that ignore the grid catch 1 or 2 grid values
    each and the bars alternate tall/short. Bins that hold a whole number of
    grid steps avoid that. Values not on a grid get BINS equal bins."""
    values = np.unique(np.round(valid, 12))  # B - A carries 1e-16 noise from the subtraction
    if values.size < 2:
        v = float(values[0])
        half = max(abs(v) / 10, 0.01)
        return np.array([v - half, v + half])
    gaps = np.diff(values)
    step = gaps.min()
    ratio = gaps / step
    if step > 0 and np.all(np.abs(ratio - np.round(ratio)) < 1e-6):
        k = int(round((values[-1] - values[0]) / step)) + 1  # grid points in the range
        per_bin = max(1, -(-k // BINS))
        n_bins = -(-k // per_bin)
        start = values[0] - step / 2
        edges = start + np.arange(n_bins + 1) * per_bin * step
        edges[-1] = max(edges[-1], valid.max() + step / 4)  # keep the largest value inside
        return edges
    return np.histogram_bin_edges(valid, bins=BINS)


def _histogram(dist):
    valid = dist[np.isfinite(dist)]
    counts, edges = np.histogram(valid, bins=_edges(valid))
    return {"bins": [float(e) for e in edges], "counts": [int(c) for c in counts],
            "n_valid": int(valid.size)}


def attach(record, captured):
    """Add ``record["distributions"]``: {result key: histogram or None}.

    Keys are ``"<metric>.model_a"``, ``"<metric>.model_b"``, ``"<metric>.diff"``
    for industrial and ``"<rate>"`` for face.
    """
    confidence = record["settings"]["confidence"]
    out = {}
    by_metric = {}
    for metric, is_diff, dist in captured:
        by_metric.setdefault(metric, []).append((is_diff, dist))
    for name, res in record["results"].items():
        got = by_metric.get(name, [])
        if record["kind"] == "industrial":
            plain = [d for is_diff, d in got if not is_diff]
            diff = [d for is_diff, d in got if is_diff]
            pairs = [("model_a", plain[0] if len(plain) == 2 else None),
                     ("model_b", plain[1] if len(plain) == 2 else None),
                     ("diff", diff[0] if len(diff) == 1 else None)]
            for part, dist in pairs:
                ok = dist is not None and _matches(dist, res[part], confidence)
                out[f"{name}.{part}"] = _histogram(dist) if ok else None
        else:
            dist = got[0][1] if len(got) == 1 else None
            ok = dist is not None and _matches(dist, res, confidence)
            out[name] = _histogram(dist) if ok else None
    record["distributions"] = out
    return record
