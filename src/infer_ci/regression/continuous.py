"""Statistics of a column of numbers with a row- or group-level bootstrap: ``continuous_stat_ci()``."""

from typing import Optional, Sequence

import numpy as np

from ..intervals.bootstrap import (
    BootstrapResult,
    percentile_interval,
    resample_counts,
    resolve_chunk_size,
    unit_index,
)
from ..result import CIResult, ci_result_from_bootstrap
from .._validation import (
    check_arguments, check_confidence, check_counts, check_same_length, flatten_column,
    numeric_values, resolve_seed,
)
from ._formulas import STATISTICS, statistic_value


def point_estimate(values, statistic: str) -> float:
    """The statistic of ``values`` without an interval (see :func:`continuous_stat_ci`)."""
    if statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}; choose from {list(STATISTICS)}")
    x = numeric_values(values)
    if x.size == 0:
        raise ValueError("need at least one row")
    return float(statistic_value(x, statistic))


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
    check_confidence(confidence)
    check_counts(n_resamples, chunk_size)
    x = numeric_values(values)
    row_unit, n_units = unit_index(len(x), groups)
    used_seed = resolve_seed(seed)
    estimate = float(statistic_value(x, statistic))
    use_abs, q = STATISTICS[statistic]
    if use_abs:
        x = np.abs(x)

    if q is None:
        # Mean: sum and count per unit, so a resample is (draws @ sums) / (draws @ counts).
        sums = np.zeros(n_units)
        np.add.at(sums, row_unit, x)
        counts = np.bincount(row_unit, minlength=n_units).astype(np.float64)
        chunk = resolve_chunk_size(chunk_size, n_units)
        dist = np.concatenate([
            (draws @ sums) / (draws @ counts)
            for draws in resample_counts(n_units, n_resamples, used_seed, chunk, False)])
    else:
        order = np.argsort(x, kind="stable")
        sorted_x, sorted_unit = x[order], row_unit[order]
        chunk = resolve_chunk_size(chunk_size, max(len(x), n_units))
        dist = np.concatenate([
            _weighted_quantile(sorted_x, draws[:, sorted_unit].astype(np.float64), q)
            for draws in resample_counts(n_units, n_resamples, used_seed, chunk, False)])

    lo, hi, n_valid = percentile_interval(dist, confidence)
    boot = BootstrapResult(
        estimate=estimate, ci_lower=lo, ci_upper=hi, distribution=dist, n_valid=n_valid,
        n_resamples=int(n_resamples), confidence=confidence, seed=used_seed,
        resampling_unit="row" if groups is None else "group",
        n_groups=None if groups is None else n_units)
    return ci_result_from_bootstrap(boot, n=len(x), min_valid_ratio=min_valid_ratio,
                                    metric=statistic, keep_distribution=return_distribution)


def continuous_metric(statistic: str):
    """A function with the signature of the regression metric functions for a
    statistic of ``continuous_stat_ci()`` on ``y_pred - y_true``.

    It keeps every entry of ``MetricEvaluator.regression_metrics`` callable in
    the same way. ``evaluate()`` does not use it; it calls
    ``continuous_stat_ci()`` and keeps the whole result.
    """
    def metric(y_true, y_pred, confidence_level: float = 0.95,
               method: str = 'bootstrap_percentile', compute_ci: bool = True, **kwargs):
        if method != 'bootstrap_percentile':
            raise ValueError(
                f"method={method!r} is not supported for this metric. Available: {'bootstrap_percentile'}.")
        options = check_arguments(kwargs, confidence_level)
        y_true = flatten_column(np.asarray(y_true, dtype=np.float64))
        y_pred = flatten_column(np.asarray(y_pred, dtype=np.float64))
        check_same_length(y_true, y_pred)
        errors = y_pred - y_true
        if not compute_ci:
            return point_estimate(errors, statistic)
        result = continuous_stat_ci(
            errors, statistic, n_resamples=options.get('n_resamples', 9999),
            seed=options.get('random_state'), confidence=confidence_level)
        nan = float('nan')
        return (result.estimate,
                (nan if result.ci_lower is None else result.ci_lower,
                 nan if result.ci_upper is None else result.ci_upper))
    metric.__name__ = metric.__qualname__ = f"{statistic}_of_errors"
    return metric
