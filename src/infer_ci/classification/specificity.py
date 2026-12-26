"""Specificity (true negative rate)."""

from functools import partial
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from ..intervals.bootstrap import bootstrap_methods
from ..intervals.proportion import proportion_conf_methods, proportion_confint
from .._validation import binarize_labels
from ..visualize import bootstrap_with_plot
from ._formulas import binary_value, get_positive_negative_counts
from ._shared import zero_denominator_result


def tnr_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci: bool = True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'
    assert np.min(y_true) >= 0 and np.max(
        y_true) <= 1, 'This metric is supported only for binary classification'
    assert np.min(y_pred) >= 0 and np.max(
        y_pred) <= 1, 'This metric is supported only for binary classification'

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    result = binary_value('specificity', TP[1], FP[1], FN[1], TN[1])
    TN, FP = TN[1], FP[1]

    if compute_ci:
        interval = proportion_confint(
            TN, TN + FP, alpha=1 - confidence_level, method=method)
        return result, interval
    else:
        return result


def tnr_score_bootstrap(y_true: List[int],
                        y_pred: List[int],
                        confidence_level: float = 0.95,
                        method: str = 'bootstrap_bca',
                        n_resamples: int = 9999,
                        random_state: Optional[np.random.RandomState] = None,
                        plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    tnr_score_no_ci = partial(tnr_score_binomial_ci, compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=tnr_score_no_ci,
        metric_name="specificity",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def tnr_score(y_true: List[int],
              y_pred: List[int],
              confidence_level: float = 0.95,
              method: str = 'wilson',
              compute_ci: bool = True,
              pos_label: Any = None,
              **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Specificity (TNR) for binary labels.

    When TN + FP is 0, the value is undefined: the result is a ``CIResult`` with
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
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(y_true == 0) == 0:
        return zero_denominator_result(
            "specificity", "tnr_score", "TN + FP", len(y_true), method, confidence_level, compute_ci)
    if method in bootstrap_methods:
        return tnr_score_bootstrap(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, **kwargs)
    else:
        return tnr_score_binomial_ci(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, compute_ci=compute_ci)
