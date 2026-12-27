"""Bootstrap and jackknife intervals.

Two bootstraps live here.

``bootstrap_ci`` resamples rows with SciPy and calls a metric function on every
resample. It offers the BCa, percentile and basic intervals, and is what the
metric functions use when called without ``groups=``. ``jackknife_ci`` is the
leave-one-out interval for the regression metrics.

The rest of the module is the vectorized percentile bootstrap, which draws
resample counts per unit (a row or a whole group) in chunks:

The engine resamples *units* (rows, or groups such as persons) with replacement
and records, for every resample, how many times each unit was drawn. Any
statistic that can be computed from weighted counts (confusion-matrix cells,
error counts, pair counts) is then evaluated for a whole chunk of resamples
with one matrix product instead of one Python call per resample.

Memory
------
Resamples are processed in chunks. Unless ``chunk_size`` is given, a chunk
holds at most ``MAX_CHUNK_ELEMENTS`` draws (resamples x units), so peak memory
stays bounded however large the input is: about 130 MB at 10,000 rows and
about 200 MB at 1,000,000 rows. Binary metrics
aggregate the confusion indicators per unit first, so with ``groups`` they work
on a ``(b, n_groups)`` matrix and never build a ``(b, n_rows)`` one.

Reproducibility
---------------
The seed actually used is always returned. With ``seed=None`` a fresh seed
below 2**32 is drawn, so it survives JSON and JavaScript (which parse numbers
as doubles; seeds above 2**53 do not round-trip there). Draws come from
``numpy.random.default_rng(seed)`` (PCG64) and do not depend on the chunk size.
They are identical for the same seed, input, ``n_resamples`` *and numpy
version*: numpy only guarantees ``Generator`` streams within a version
(NEP 19), so record the numpy version alongside the seed.

Interval
--------
Two-sided percentile interval: the ``alpha/2`` and ``1 - alpha/2`` quantiles of
the valid (finite) bootstrap values, computed with ``numpy.quantile`` using the
``"linear"`` method (type 7 in Hyndman & Fan, numpy's default). A resample where
the statistic is undefined (for example precision when no positive predictions
were drawn) is NaN and is excluded; ``n_valid`` reports how many were kept.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
from scipy.stats import bootstrap
from tqdm import tqdm

from ..ci_warnings import LOW_VALID_RESAMPLES, InferCIWarning
from .._validation import (
    SeedLike, callers_stacklevel, check_confidence, check_counts, check_method, emit_recorded,
    flatten_column, resolve_seed,
)


# --- SciPy bootstrap and jackknife: one call of the metric per resample ------

bootstrap_methods = [
    'bootstrap_bca',
    'bootstrap_percentile',
    'bootstrap_basic']


# Available methods: ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic', 'jackknife']
regression_conf_methods: List[str] = bootstrap_methods + ['jackknife']


class BootstrapParams:
    n_resamples: int
    random_state: Optional[np.random.RandomState]


def bootstrap_ci(y_true: List[int],
                 y_pred: List[int],
                 metric: Callable,
                 confidence_level: float = 0.95,
                 n_resamples: int = 9999,
                 method: str = 'bootstrap_bca',
                 random_state: Optional[np.random.RandomState] = None,
                 return_samples: bool = False,
                 plot: bool = False,
                 show_progress: bool = True,
                 drop_undefined: bool = False,
                 min_valid_ratio: float = 0.9) -> Union[Tuple[float, Tuple[float, float]], Tuple[float, Tuple[float, float], np.ndarray]]:
    """
    Compute bootstrap confidence interval for a metric.
    
    Parameters
    ----------
    y_true : List[int]
        The ground truth labels
    y_pred : List[int] 
        The predicted labels
    metric : Callable
        Function that computes the metric from y_true and y_pred
    confidence_level : float, optional
        Confidence level, by default 0.95
    n_resamples : int, optional
        Number of bootstrap resamples, by default 9999
    method : str, optional
        Bootstrap method, by default 'bootstrap_bca'
    random_state : Optional[np.random.RandomState], optional
        Random state for reproducibility, by default None
    return_samples : bool, optional
        Whether to return bootstrap samples, by default False
    plot : bool, optional
        Whether plotting is intended (automatically sets return_samples=True), by default False
    show_progress : bool, optional
        Whether to show progress bar, by default True
    drop_undefined : bool, optional
        What to do when the metric has a value on the data but is NaN on some
        resamples (for example R² on a resample in which every ``y_true`` is
        the same). By default (False) the interval is what scipy gives, which
        is NaN. With True the undefined resamples are left out and the
        interval is computed from the others; the result is then a
        :class:`ResampledTuple`, which records ``n_resamples`` and
        ``n_valid``. If fewer than ``min_valid_ratio`` of the resamples are
        defined, both bounds are NaN and a ``LOW_VALID_RESAMPLES`` warning is
        emitted.
    min_valid_ratio : float, optional
        The share of resamples that must be defined, by default 0.9. Used
        only with ``drop_undefined=True``.

    Returns
    -------
    Union[Tuple[float, Tuple[float, float]], Tuple[float, Tuple[float, float], np.ndarray]]
        (metric_value, (lower, upper)) or (metric_value, (lower, upper), bootstrap_samples)
    """

    check_method(method, bootstrap_methods)
    check_confidence(confidence_level)

    # Progress bar setup
    # For BCA method, total iterations = n_resamples + len(data) + 1
    # (bootstrap samples + jackknife for acceleration + original)
    # For other methods, total iterations = n_resamples
    if method == 'bootstrap_bca':
        # BCA requires additional jackknife iterations for acceleration constant
        # Total = n_resamples + n_data_points + 1
        n_data_points = len(y_true)
        total_iterations = n_resamples + n_data_points + 1
        bar_format = '{desc} (BCA): {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
    else:
        total_iterations = n_resamples
        bar_format = '{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'

    pbar = tqdm(total=total_iterations, desc="Bootstrap CI", disable=not show_progress,
                bar_format=bar_format)

    call_count = [0]  # Use list to allow modification in nested function

    def statistic(*indices):
        indices = np.array(indices)[0, :]
        result = metric(np.array(y_true)[indices], np.array(y_pred)[indices])

        # Update progress bar
        call_count[0] += 1
        pbar.update(1)

        return result


    # If plot=True, automatically enable return_samples
    if plot:
        return_samples = True

    indices = (np.arange(len(y_true)), )
    def run_scipy():
        return bootstrap(indices,
                         statistic=statistic,
                         n_resamples=n_resamples,
                         confidence_level=confidence_level,
                         method=method.split('bootstrap_')[1],
                         random_state=random_state)

    caught = []
    if drop_undefined:
        # The warnings are recorded: when undefined resamples are dropped below,
        # scipy's describe an interval that is not returned.
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bootstrap_res = run_scipy()
        except Exception:
            _emit_recorded(caught)
            raise
    else:
        bootstrap_res = run_scipy()

    pbar.close()

    result = metric(y_true, y_pred)
    distribution = np.asarray(bootstrap_res.bootstrap_distribution)
    undefined = np.isnan(distribution)
    if drop_undefined and undefined.any() and np.isfinite(result):
        valid = distribution[~undefined]
        if valid.size < min_valid_ratio * distribution.size:
            ci = (np.float64('nan'), np.float64('nan'))
            warnings.warn(InferCIWarning(
                LOW_VALID_RESAMPLES,
                f"The metric was undefined on {distribution.size - valid.size} of "
                f"{distribution.size} resamples, which leaves fewer than "
                f"{min_valid_ratio:.0%} defined, so the confidence interval is not reported."),
                stacklevel=callers_stacklevel())
        else:
            ci = interval_from_resamples(valid, result, method, confidence_level,
                                         lambda: _leave_one_out(y_true, y_pred, metric))
        if return_samples:
            return ResampledTuple((result, ci, valid), distribution.size, valid.size)
        return ResampledTuple((result, ci), distribution.size, valid.size)
    _emit_recorded(caught)
    ci = bootstrap_res.confidence_interval.low, bootstrap_res.confidence_interval.high

    if return_samples:
        # Get bootstrap samples for plotting
        bootstrap_samples = bootstrap_res.bootstrap_distribution
        return result, ci, bootstrap_samples
    else:
        return result, ci


def _emit_recorded(caught) -> None:
    """Emit recorded warnings again, each repeated one once under Python's default filter."""
    registry = {}
    for item in caught:
        emit_recorded(item, registry)


class ResampledTuple(tuple):
    """``(value, (lower, upper))`` from a bootstrap in which resamples were dropped.

    It is the plain tuple, and also records how many resamples were drawn
    (``n_resamples``) and how many gave a defined value (``n_valid``).
    """

    def __new__(cls, items, n_resamples: int, n_valid: int):
        self = tuple.__new__(cls, items)
        self.n_resamples = int(n_resamples)
        self.n_valid = int(n_valid)
        return self

    def __reduce__(self):
        return (ResampledTuple, (tuple(self), self.n_resamples, self.n_valid))


def _leave_one_out(y_true, y_pred, metric: Callable) -> np.ndarray:
    """The metric on the data with each row left out in turn."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.array([metric(np.delete(y_true, i, axis=0), np.delete(y_pred, i, axis=0))
                     for i in range(len(y_true))], dtype=np.float64)


def interval_from_resamples(resampled: np.ndarray, estimate: float, method: str,
                            confidence_level: float,
                            leave_one_out: Callable[[], np.ndarray]) -> Tuple[float, float]:
    """A bootstrap interval from resampled values, with the formulas scipy uses.

    Used when undefined resamples were dropped, which scipy's ``bootstrap``
    cannot do. ``leave_one_out`` returns the metric with each row left out; it
    is called only for ``bootstrap_bca``, and undefined values in it are left
    out of the acceleration. Bounds are NaN when BCa cannot be computed.
    """
    alpha = (1 - confidence_level) / 2
    if method == 'bootstrap_bca':
        below = (resampled < estimate).sum() + (resampled <= estimate).sum()
        z0 = stats.norm.ppf(below / (2 * resampled.size))
        jackknife = leave_one_out()
        jackknife = jackknife[~np.isnan(jackknife)]
        spread = jackknife.mean() - jackknife if jackknife.size else jackknife
        denominator = 6 * np.sum(spread ** 2) ** 1.5
        if not np.isfinite(z0) or jackknife.size < 2 or denominator == 0:
            return np.float64('nan'), np.float64('nan')
        acceleration = np.sum(spread ** 3) / denominator
        z_alpha = stats.norm.ppf(alpha)
        low = stats.norm.cdf(z0 + (z0 + z_alpha) / (1 - acceleration * (z0 + z_alpha)))
        high = stats.norm.cdf(z0 + (z0 - z_alpha) / (1 - acceleration * (z0 - z_alpha)))
        if not (np.isfinite(low) and np.isfinite(high)):
            return np.float64('nan'), np.float64('nan')
    else:
        low, high = alpha, 1 - alpha
    lower, upper = np.percentile(resampled, [low * 100, high * 100])
    if method == 'bootstrap_basic':
        lower, upper = 2 * estimate - upper, 2 * estimate - lower
    return lower, upper


def jackknife_ci(y_true: List[float], 
                 y_pred: List[float], 
                 metric: Callable,
                 confidence_level: float = 0.95) -> Tuple[float, Tuple[float, float]]:
    """
    Compute jackknife confidence interval for a regression metric.
    
    Parameters:
    -----------
    y_true : List[float]
        The ground truth target values
    y_pred : List[float] 
        The predicted target values
    metric : Callable
        Function that computes the metric from y_true and y_pred
    confidence_level : float
        Confidence level (default 0.95)
    
    Returns:
    --------
    Tuple[float, Tuple[float, float]]: (metric_value, (lower_bound, upper_bound))
    """
    check_confidence(confidence_level)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    
    # Compute the original metric
    original_metric = metric(y_true, y_pred)
    
    # Compute jackknife samples (leave-one-out)
    jackknife_metrics = []
    for i in range(n):
        # Remove the i-th element
        y_true_jack = np.delete(y_true, i)
        y_pred_jack = np.delete(y_pred, i)
        jack_metric = metric(y_true_jack, y_pred_jack)
        jackknife_metrics.append(jack_metric)
    
    jackknife_metrics = np.array(jackknife_metrics)
    
    # Compute pseudo-values
    pseudo_values = n * original_metric - (n - 1) * jackknife_metrics
    
    # Compute standard error using pseudo-values
    pseudo_mean = np.mean(pseudo_values)
    pseudo_var = np.var(pseudo_values, ddof=1)
    se = np.sqrt(pseudo_var / n)
    
    # Compute confidence interval using t-distribution
    alpha = 1 - confidence_level
    t_val = stats.t.ppf(1 - alpha/2, df=n-1)
    
    lower = pseudo_mean - t_val * se
    upper = pseudo_mean + t_val * se
    
    return original_metric, (lower, upper)


# --- vectorized percentile bootstrap: rows or whole groups -------------------

QUANTILE_METHOD = "linear"


DEFAULT_CHUNK_SIZE = 500


#: Upper bound on resamples x units held in one chunk when chunk_size is automatic.
MAX_CHUNK_ELEMENTS = 4_000_000


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """Outcome of a bootstrap run for one statistic.

    ``estimate``, ``ci_lower`` and ``ci_upper`` are ``nan`` when undefined: the
    estimate when the statistic is undefined on the original sample, the
    bounds when no resample produced a valid value. Compared by identity,
    because ``distribution`` is an array.
    """

    estimate: float
    ci_lower: float
    ci_upper: float
    distribution: np.ndarray
    n_valid: int
    n_resamples: int
    confidence: float
    seed: int
    method: str = "bootstrap_percentile"
    quantile_method: str = QUANTILE_METHOD
    resampling_unit: Optional[str] = None
    n_groups: Optional[int] = None


def resolve_chunk_size(chunk_size: Optional[int], width: int) -> int:
    """``chunk_size`` if given, else as many resamples as fit in ``MAX_CHUNK_ELEMENTS``.

    ``width`` is the number of columns one resample occupies (units or rows).
    """
    if chunk_size is not None:
        check_counts(1, chunk_size)
        return int(chunk_size)
    return max(1, min(DEFAULT_CHUNK_SIZE, MAX_CHUNK_ELEMENTS // max(width, 1)))


def _has_missing(values: np.ndarray) -> bool:
    if values.dtype.kind in "fc":
        return bool(np.isnan(values).any())
    if values.dtype == object:
        return any(v is None or (isinstance(v, (float, complex, np.inexact)) and np.isnan(v))
                   for v in values)
    return False


def unit_index(n_rows: int, groups: Optional[Sequence]) -> Tuple[np.ndarray, int]:
    """Map each row to a resampling unit; return (row -> unit index, number of units)."""
    if n_rows < 1:
        raise ValueError("need at least one row to resample")
    if groups is None:
        return np.arange(n_rows), n_rows
    if not isinstance(groups, np.ndarray):
        # Preserve missing values in lists with string labels.
        groups = np.asarray(groups, dtype=object)
    groups = flatten_column(groups)
    if groups.ndim != 1 or len(groups) != n_rows:
        raise ValueError("groups must be one-dimensional with one entry per row")
    if _has_missing(groups):
        raise ValueError("groups must not contain missing values (None or NaN)")
    try:
        _, row_unit = np.unique(groups, return_inverse=True)
    except TypeError as err:
        raise ValueError("groups must hold labels of one comparable type "
                         "(for example all strings or all integers)") from err
    return row_unit.ravel(), int(row_unit.max()) + 1


def iter_resample_indices(n_units: int,
                          n_resamples: int,
                          seed: int,
                          chunk_size: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield ``(b, n_units)`` arrays of drawn unit indices, chunk by chunk.

    Each row of a chunk is one resample: ``n_units`` units drawn uniformly with
    replacement. Exposed so a reference implementation can replay the exact
    same draws.
    """
    if n_units < 1:
        raise ValueError("need at least one unit to resample")
    check_counts(n_resamples, chunk_size)
    chunk_size = resolve_chunk_size(chunk_size, n_units)
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_resamples:
        b = min(chunk_size, n_resamples - done)
        # One integer per (resample, draw), consumed in row-major order, so the
        # stream does not depend on how resamples are split into chunks.
        yield rng.integers(0, n_units, size=b * n_units).reshape(b, n_units)
        done += b


def unit_counts(indices: np.ndarray, n_units: int) -> np.ndarray:
    """Convert a ``(b, k)`` array of drawn indices into ``(b, n_units)`` draw counts."""
    b = indices.shape[0]
    offsets = (np.arange(b) * n_units)[:, None]
    return np.bincount((indices + offsets).ravel(),
                       minlength=b * n_units).reshape(b, n_units)


def resample_counts(n_units: int,
                     n_resamples: int,
                     seed: int,
                     chunk_size: int,
                     show_progress: bool) -> Iterator[np.ndarray]:
    """Yield ``(b, n_units)`` draw counts, optionally with a progress bar."""
    chunks = iter_resample_indices(n_units, n_resamples, seed, chunk_size)
    if show_progress:
        from tqdm import tqdm
        chunks = tqdm(chunks, total=-(-n_resamples // chunk_size), desc="Bootstrap")
    for indices in chunks:
        yield unit_counts(indices, n_units)


def iter_resample_weights(n_rows: int,
                          n_resamples: int,
                          seed: int,
                          groups: Optional[Sequence] = None,
                          chunk_size: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield ``(b, n_rows)`` float weight matrices, one row per resample.

    Without ``groups`` a row's weight is how many times that row was drawn.
    With ``groups`` the units are the distinct group labels: as many groups as
    exist are drawn with replacement, and every row gets its group's count.
    """
    check_counts(n_resamples, chunk_size)
    row_unit, n_units = unit_index(n_rows, groups)
    chunk_size = resolve_chunk_size(chunk_size, max(n_rows, n_units))
    for counts in resample_counts(n_units, n_resamples, seed, chunk_size, False):
        weights = counts if groups is None else counts[:, row_unit]
        yield weights.astype(np.float64)


def percentile_interval(values: np.ndarray, confidence: float) -> Tuple[float, float, int]:
    """Percentile interval over the finite entries of ``values``; returns (lo, hi, n_valid)."""
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return float("nan"), float("nan"), 0
    alpha = 1.0 - confidence
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2], method=QUANTILE_METHOD)
    return float(lo), float(hi), int(valid.size)


def bootstrap_weighted(statistic: Callable[[np.ndarray], np.ndarray],
                       n_rows: int,
                       n_resamples: int = 9999,
                       confidence: float = 0.95,
                       seed: SeedLike = None,
                       groups: Optional[Sequence] = None,
                       chunk_size: Optional[int] = None,
                       show_progress: bool = False) -> Tuple[np.ndarray, np.ndarray, int]:
    """Evaluate ``statistic`` on the original sample and on every resample.

    ``statistic`` receives a ``(b, n_rows)`` weight matrix and returns an array
    of shape ``(b,)`` or ``(b, k)`` (NaN where undefined). The original sample
    is evaluated with all weights equal to 1.

    Returns ``(estimate, distribution, seed)`` where ``estimate`` has shape
    ``(k,)`` (or ``()``), ``distribution`` has shape ``(n_resamples, k)`` (or
    ``(n_resamples,)``) and ``seed`` is the seed actually used.
    """
    check_confidence(confidence)
    check_counts(n_resamples, chunk_size)
    used_seed = resolve_seed(seed)
    row_unit, n_units = unit_index(n_rows, groups)
    chunk_size = resolve_chunk_size(chunk_size, max(n_rows, n_units))
    estimate = np.asarray(statistic(np.ones((1, n_rows))), dtype=np.float64)[0]

    parts = []
    for counts in resample_counts(n_units, n_resamples, used_seed, chunk_size,
                                   show_progress):
        weights = counts if groups is None else counts[:, row_unit]
        parts.append(np.asarray(statistic(weights.astype(np.float64)), dtype=np.float64))
    return estimate, np.concatenate(parts, axis=0), used_seed
