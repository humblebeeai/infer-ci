"""Negative predictive value."""

from functools import partial
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from ..intervals.bootstrap import bootstrap_methods
from ..intervals.proportion import proportion_conf_methods, proportion_confint
from .._validation import (
    binarize_labels, check_arguments, check_confidence, check_method, check_zero_one,
)
from ..visualize import bootstrap_with_plot
from ._formulas import binary_value, get_positive_negative_counts
from ._shared import zero_denominator_result


def npv_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci=True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    check_method(method, proportion_conf_methods)
    check_confidence(confidence_level)
    check_zero_one(y_true, y_pred)

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    result = binary_value('npv', TP[1], FP[1], FN[1], TN[1])
    TN, FN = TN[1], FN[1]

    if compute_ci:
        interval = proportion_confint(
            TN, TN + FN, alpha=1 - confidence_level, method=method)
        return result, interval
    else:
        return result


def npv_score_bootstrap(y_true: List[int],
                        y_pred: List[int],
                        confidence_level: float = 0.95,
                        method: str = 'bootstrap_bca',
                        n_resamples: int = 9999,
                        random_state: Optional[np.random.RandomState] = None,
                        plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    npv_score_no_ci = partial(npv_score_binomial_ci, compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=npv_score_no_ci,
        metric_name="npv",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def npv_score(y_true: List[int],
              y_pred: List[int],
              confidence_level: float = 0.95,
              method: str = 'wilson',
              compute_ci: bool = True,
              pos_label: Any = None,
              **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Negative predictive value (NPV) for binary labels.

    When TN + FN is 0, the value is undefined: the result is a ``CIResult`` with
    ``estimate``, ``ci_lower`` and ``ci_upper`` set to ``None`` and the
    ``ZERO_DENOMINATOR`` code, which unpacks as ``(nan, (nan, nan))``; with
    ``compute_ci=False`` it is NaN. A ``ZERO_DENOMINATOR`` warning is emitted.
    Up to 0.3.0 the value was 0.0.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    kwargs = check_arguments(kwargs, confidence_level, strict=method in bootstrap_methods)
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(y_pred == 0) == 0:
        return zero_denominator_result(
            "npv", "npv_score", "TN + FN", len(y_true), method, confidence_level, compute_ci,
            npv_score_bootstrap, kwargs)
    if method in bootstrap_methods:
        return npv_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return npv_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)
