"""Percentile bootstrap intervals for binary metrics."""

from typing import Optional, Sequence

from .bootstrap_engine import bootstrap_binary_metric
from .result import CIResult, ci_result_from_bootstrap, single_class_codes


def binary_metric_ci(y_true, y_pred, metric: str,
                     groups: Optional[Sequence] = None, *,
                     n_resamples: int = 9999, seed: Optional[int] = None,
                     confidence: float = 0.95, min_valid_ratio: float = 0.9,
                     pos_label=1) -> CIResult:
    """Compute a binary metric with a percentile bootstrap interval.

    Supported metrics are accuracy, precision, recall, F1, specificity, NPV
    and FPR. When ``groups`` is provided, give one group ID per observation.
    Each draw samples entire groups with replacement, applying the group's
    draw count to all its rows. By default, each row is sampled independently.

    The result records the actual seed and resampling unit. With only one
    group, the point estimate is kept and the bounds are ``None`` with the
    ``SINGLE_PERSON`` warning. If fewer than ``min_valid_ratio`` of resamples
    define the metric, the interval is also undefined.
    """
    boot = bootstrap_binary_metric(
        y_true, y_pred, metric=metric, groups=groups, n_resamples=n_resamples,
        seed=seed, confidence=confidence, pos_label=pos_label,
    )
    return ci_result_from_bootstrap(
        boot, n=len(y_true), min_valid_ratio=min_valid_ratio, metric=metric,
        warnings=single_class_codes(y_true),
    )
