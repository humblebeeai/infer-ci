"""A statistic of a numeric value per row, with a (person-level) bootstrap interval.

:func:`continuous_stat_ci` covers the mean, the mean of absolute values, the
median and the 95th percentile of any numeric value per row, for example the
timing error of an attendance event in minutes. With ``groups`` (one group ID
per row, for example the person), each draw samples whole groups with
replacement, so repeated values of the same person are kept together.
"""

from typing import Optional, Sequence

import numpy as np

from .bootstrap_engine import (
    BootstrapResult, _check_confidence, _check_counts, _resample_counts, _unit_index,
    percentile_interval, resolve_chunk_size, resolve_seed)
from .result import CIResult, ci_result_from_bootstrap

#: Statistics of :func:`continuous_stat_ci`: name -> (use absolute values, quantile or None for the mean).
STATISTICS = {
    "mean": (False, None),
    "mean_abs": (True, None),
    "median": (False, 0.5),
    "median_abs": (True, 0.5),
    "p95_abs": (True, 0.95),
}


def _values(values) -> np.ndarray:
    raw = np.asarray(values)
    # True/False or text are not numbers here: float(True) would silently be 1.0.
    # A list like [1.0, True] already becomes float64 in numpy, so check its items.
    items = raw.ravel() if raw.dtype.kind == "O" else (
        values if isinstance(values, (list, tuple)) else ())
    if raw.dtype.kind in "bUSa" or any(
            isinstance(v, (bool, np.bool_, str, bytes)) for v in items):
        raise ValueError("values must be numbers, not booleans or text")
    try:
        x = raw.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError("values must be numbers") from None
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if x.size and not np.isfinite(x).all():
        raise ValueError("values must not contain missing or infinite values")
    return x


def point_estimate(values, statistic: str) -> float:
    """The statistic of ``values`` without an interval (see :func:`continuous_stat_ci`)."""
    if statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}; choose from {list(STATISTICS)}")
    x = _values(values)
    if x.size == 0:
        raise ValueError("need at least one row")
    use_abs, q = STATISTICS[statistic]
    if use_abs:
        x = np.abs(x)
    return float(x.mean()) if q is None else float(np.quantile(x, q, method="linear"))


def _weighted_quantile(sorted_values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Quantile of each weight row, equal to ``np.quantile(method="linear")`` on the
    values repeated by their (whole-number) weights.

    ``sorted_values`` has shape ``(n,)`` in ascending order; ``weights`` has shape
    ``(b, n)`` in the same order. Returns shape ``(b,)``.
    """
    cum = np.cumsum(weights, axis=1)
    total = cum[:, -1]
    h = (total - 1) * q                      # position in the repeated, sorted sample
    lo = np.floor(h)
    hi = np.minimum(lo + 1, total - 1)
    # the value at position k is the first sorted value whose cumulative count exceeds k
    idx_lo = (cum <= lo[:, None]).sum(axis=1)
    idx_hi = (cum <= hi[:, None]).sum(axis=1)
    v_lo, v_hi = sorted_values[idx_lo], sorted_values[idx_hi]
    return v_lo + (h - lo) * (v_hi - v_lo)


def continuous_stat_ci(values, statistic: str = "mean",
                       groups: Optional[Sequence] = None, *,
                       n_resamples: int = 9999, seed: Optional[int] = None,
                       confidence: float = 0.95, min_valid_ratio: float = 0.9,
                       chunk_size: Optional[int] = None,
                       return_distribution: bool = False) -> CIResult:
    """Compute a statistic of one numeric value per row with a percentile bootstrap interval.

    Statistics:

    - ``"mean"``: the mean, for example the average offset of a timing error.
    - ``"mean_abs"``: the mean of the absolute values, for example the average
      difference.
    - ``"median"`` and ``"median_abs"``: the median of the values or of their
      absolute values.
    - ``"p95_abs"``: the 95th percentile of the absolute values: 95% of the
      values are this close to 0 or closer.

    Without ``groups`` every row is resampled on its own. With ``groups``, whole
    groups are resampled, so a person seen on many days counts as one unit. The
    quantiles use numpy's ``"linear"`` method on the resampled rows. With one
    group, only the estimate is kept, with ``SINGLE_PERSON``. The result records
    the statistic, the seed and how it was resampled.

    ``return_distribution=True`` keeps the resampled values in
    ``result.distribution`` (one per resample), for example to draw a histogram.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}; choose from {list(STATISTICS)}")
    _check_confidence(confidence)
    _check_counts(n_resamples, chunk_size)
    x = _values(values)
    row_unit, n_units = _unit_index(len(x), groups)
    used_seed = resolve_seed(seed)
    use_abs, q = STATISTICS[statistic]
    if use_abs:
        x = np.abs(x)

    if q is None:
        # Mean: sum and count per unit, so a resample is (draws @ sums) / (draws @ counts).
        sums = np.zeros(n_units)
        np.add.at(sums, row_unit, x)
        counts = np.bincount(row_unit, minlength=n_units).astype(np.float64)
        estimate = float(x.mean())
        chunk = resolve_chunk_size(chunk_size, n_units)
        dist = np.concatenate([
            (draws @ sums) / (draws @ counts)
            for draws in _resample_counts(n_units, n_resamples, used_seed, chunk, False)])
    else:
        order = np.argsort(x, kind="stable")
        sorted_x, sorted_unit = x[order], row_unit[order]
        estimate = float(np.quantile(x, q, method="linear"))
        chunk = resolve_chunk_size(chunk_size, max(len(x), n_units))
        dist = np.concatenate([
            _weighted_quantile(sorted_x, draws[:, sorted_unit].astype(np.float64), q)
            for draws in _resample_counts(n_units, n_resamples, used_seed, chunk, False)])

    lo, hi, n_valid = percentile_interval(dist, confidence)
    boot = BootstrapResult(
        estimate=estimate, ci_lower=lo, ci_upper=hi, distribution=dist, n_valid=n_valid,
        n_resamples=int(n_resamples), confidence=confidence, seed=used_seed,
        resampling_unit="row" if groups is None else "group",
        n_groups=None if groups is None else n_units)
    return ci_result_from_bootstrap(boot, n=len(x), min_valid_ratio=min_valid_ratio,
                                    metric=statistic, keep_distribution=return_distribution)
