"""Binary metrics with a Wilson or a (person-level) bootstrap interval."""

from typing import Optional, Sequence

from statsmodels.stats.proportion import proportion_confint

from . import ci_warnings
from .bootstrap_engine import (
    BINARY_METRICS, _check_confidence, bootstrap_binary_metric, confusion_indicators)
from .result import CIResult, ci_result_from_bootstrap, single_class_codes

#: Interval methods of :func:`binary_metric_ci`.
METHODS = ("wilson", "bootstrap_percentile")

#: Metrics that are a share of events: metric -> (successes, events) from tp, fp, fn, tn.
PROPORTIONS = {
    "accuracy": lambda tp, fp, fn, tn: (tp + tn, tp + fp + fn + tn),
    "precision": lambda tp, fp, fn, tn: (tp, tp + fp),
    "recall": lambda tp, fp, fn, tn: (tp, tp + fn),
    "specificity": lambda tp, fp, fn, tn: (tn, tn + fp),
    "npv": lambda tp, fp, fn, tn: (tn, tn + fn),
    "fpr": lambda tp, fp, fn, tn: (fp, fp + tn),
    "jaccard": lambda tp, fp, fn, tn: (tp, tp + fp + fn),
}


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
    _check_confidence(confidence)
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
