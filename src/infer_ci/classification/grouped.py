"""Binary metrics with a row- or group-level percentile bootstrap: ``binary_metric_ci()``."""

from typing import Dict, Optional, Sequence

import numpy as np

from .. import ci_warnings
from ..intervals.bootstrap import (
    BootstrapResult,
    percentile_interval,
    resample_counts,
    resolve_chunk_size,
    unit_index,
)
from ..intervals.proportion import proportion_confint
from ..result import CIResult, ci_result_from_bootstrap, single_class_codes
from .._validation import SeedLike, check_confidence, check_counts, resolve_seed
from ._formulas import BINARY_METRICS, PROPORTIONS, binary_metrics_from_counts, confusion_indicators


def bootstrap_binary_metrics(y_true,
                             y_pred,
                             metrics: Sequence[str] = ("accuracy", "precision", "recall", "f1"),
                             n_resamples: int = 9999,
                             confidence: float = 0.95,
                             seed: SeedLike = None,
                             groups: Optional[Sequence] = None,
                             pos_label=1,
                             chunk_size: Optional[int] = None,
                             show_progress: bool = False) -> Dict[str, BootstrapResult]:
    """Percentile bootstrap CIs for binary metrics, all from the same resamples.

    Metrics are computed directly from confusion counts with ``pos_label`` as
    the positive class: no averaging, and no small constant added to any
    denominator. A metric that is undefined (zero denominator) is NaN.
    Raises ``ValueError`` if two labels are present and neither is ``pos_label``.
    """
    metrics = tuple(metrics)
    check_confidence(confidence)
    check_counts(n_resamples, chunk_size)
    binary_metrics_from_counts(np.zeros((1, 4)), metrics)  # validate names early
    indicators = confusion_indicators(y_true, y_pred, pos_label)
    used_seed = resolve_seed(seed)

    # Aggregate tp/fp/fn/tn per resampling unit, so each resample is just
    # (draw counts per unit) @ (counts per unit).
    row_unit, n_units = unit_index(len(indicators), groups)
    per_unit = np.zeros((n_units, 4))
    np.add.at(per_unit, row_unit, indicators)
    chunk_size = resolve_chunk_size(chunk_size, n_units)

    estimate = binary_metrics_from_counts(per_unit.sum(axis=0, keepdims=True), metrics)[0]
    dist = np.concatenate([
        binary_metrics_from_counts(counts @ per_unit, metrics)
        for counts in resample_counts(n_units, n_resamples, used_seed, chunk_size,
                                       show_progress)])

    results = {}
    for j, name in enumerate(metrics):
        lo, hi, n_valid = percentile_interval(dist[:, j], confidence)
        results[name] = BootstrapResult(
            estimate=float(estimate[j]), ci_lower=lo, ci_upper=hi,
            distribution=dist[:, j], n_valid=n_valid, n_resamples=int(n_resamples),
            confidence=confidence, seed=used_seed,
            resampling_unit="row" if groups is None else "group",
            n_groups=None if groups is None else n_units)
    return results


def bootstrap_binary_metric(y_true, y_pred, metric: str = "f1", **kwargs) -> BootstrapResult:
    """Single-metric convenience wrapper around :func:`bootstrap_binary_metrics`."""
    return bootstrap_binary_metrics(y_true, y_pred, metrics=(metric,), **kwargs)[metric]


#: Interval methods of :func:`binary_metric_ci`.
METHODS = ("wilson", "bootstrap_percentile")


def _class_codes(y_true, metric: str):
    """``SINGLE_CLASS`` when only one class is in ``y_true``, except for Jaccard.

    Jaccard (TP / (TP + FP + FN)) never uses true negatives, so attendance rows
    that are all expected events (``y_true`` all 1) are normal for it.
    """
    return [] if metric == "jaccard" else single_class_codes(y_true)


def binary_metric_ci(y_true, y_pred, metric: str,
                     groups: Optional[Sequence] = None,
                     method: Optional[str] = None, *,
                     n_resamples: int = 9999, seed: Optional[int] = None,
                     confidence: float = 0.95, min_valid_ratio: float = 0.9,
                     pos_label=1, return_distribution: bool = False) -> CIResult:
    """Compute a binary metric with a confidence interval.

    Metrics: accuracy, precision, recall, F1, specificity, NPV, FPR and Jaccard
    (TP / (TP + FP + FN)).

    ``method`` chooses the interval:

    - ``"wilson"``: the Wilson score interval from the event counts. It treats
      every event as independent. It is the default without ``groups``, for
      every metric that is a share of events (all but F1).
    - ``"bootstrap_percentile"``: a percentile bootstrap. It is the default with
      ``groups`` and for F1. With ``groups`` (one group ID per row, for example
      the person), each draw samples whole groups with replacement, so repeated
      events of the same person are kept together.

    ``groups`` with ``method="wilson"`` gives the Wilson interval, ignores the
    groups and adds ``GROUPS_IGNORED``. F1 with ``method="wilson"`` raises
    ``ValueError``. An undefined metric (no events) gives a ``None`` estimate with
    ``ZERO_DENOMINATOR``. With one group, only the estimate is kept, with
    ``SINGLE_PERSON``. The result records the method, the seed and how it was
    resampled.

    ``return_distribution=True`` keeps the bootstrap's resampled values in
    ``result.distribution`` (one per resample, NaN where the metric is undefined),
    for example to draw a histogram. It needs the bootstrap: with Wilson it raises
    ``ValueError``.
    """
    if metric not in BINARY_METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {list(BINARY_METRICS)}")
    if method is None:
        method = "wilson" if groups is None and metric in PROPORTIONS else "bootstrap_percentile"
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    if method == "wilson":
        if return_distribution:
            raise ValueError(
                "the Wilson interval has no resampled values; "
                "use method='bootstrap_percentile' with return_distribution=True.")
        if metric not in PROPORTIONS:
            raise ValueError(
                f"{metric!r} is not a share of events, so it has no Wilson interval; "
                "use method='bootstrap_percentile'.")
        extra_codes = [] if groups is None else [ci_warnings.GROUPS_IGNORED]
        return _wilson_ci(y_true, y_pred, metric, confidence, pos_label, extra_codes)
    boot = bootstrap_binary_metric(
        y_true, y_pred, metric=metric, groups=groups, n_resamples=n_resamples,
        seed=seed, confidence=confidence, pos_label=pos_label,
    )
    return ci_result_from_bootstrap(
        boot, n=len(y_true), min_valid_ratio=min_valid_ratio, metric=metric,
        warnings=_class_codes(y_true, metric), keep_distribution=return_distribution,
    )


def _wilson_ci(y_true, y_pred, metric: str, confidence: float, pos_label,
               extra_codes=()) -> CIResult:
    """Wilson score interval for a metric that is a share of events."""
    check_confidence(confidence)
    tp, fp, fn, tn = (int(c) for c in confusion_indicators(y_true, y_pred, pos_label).sum(axis=0))
    successes, events = PROPORTIONS[metric](tp, fp, fn, tn)
    codes = _class_codes(y_true, metric) + list(extra_codes)
    if events == 0:
        estimate = lower = upper = None
        codes.append(ci_warnings.ZERO_DENOMINATOR)
    else:
        estimate = successes / events
        lower, upper = (float(b) for b in proportion_confint(
            successes, events, alpha=1 - confidence, method="wilson"))
    ci_warnings.emit(codes, stacklevel=4)
    return CIResult(
        estimate=estimate, ci_lower=lower, ci_upper=upper, method="wilson",
        confidence=confidence, n=len(y_true), warnings=codes, metric=metric,
        extra={"successes": successes, "events": events})
