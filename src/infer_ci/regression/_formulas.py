"""The statistics shared by the error metrics and ``continuous_stat_ci()``, written once."""

import numpy as np


#: Statistics of :func:`continuous_stat_ci`: name -> (use absolute values, quantile or None for the mean).
STATISTICS = {
    "mean": (False, None),
    "mean_abs": (True, None),
    "median": (False, 0.5),
    "median_abs": (True, 0.5),
    "p95_abs": (True, 0.95),
}


def statistic_value(x: np.ndarray, statistic: str):
    """One statistic of ``STATISTICS`` on an array of numbers.

    This is the one definition of the mean, the median and the 95th percentile
    used by ``mae``, ``mean_bia_dev``, ``med_abs_err``, ``p95_abs_err``,
    ``median_err`` and ``continuous_stat_ci()``. Quantiles use numpy's
    ``"linear"`` method; the median is ``np.median``, which is that quantile at
    0.5 and, unlike ``np.quantile``, gives NaN for an empty array.
    """
    use_abs, q = STATISTICS[statistic]
    if use_abs:
        x = np.abs(x)
    if q is None:
        return x.mean()
    return np.median(x) if q == 0.5 else np.quantile(x, q, method="linear")
