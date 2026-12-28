"""Jaccard score."""

import warnings
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from ..intervals.bootstrap import bootstrap_methods
from ..intervals.proportion import proportion_conf_methods, proportion_confint
from .._validation import (
    binarize_labels, callers_stacklevel, check_arguments, check_confidence, check_method,
)
from ..visualize import bootstrap_with_plot
from ._formulas import binary_value, get_positive_negative_counts


def _check_jaccard_inputs(y_true: List[int], y_pred: List[int]) -> None:
    """Raise a ValueError when the Jaccard score of the full data is not defined.

    Checks for empty input, labels other than 0 and 1, and TP + FP + FN = 0.
    Called once on the full data before any method runs, not on each
    bootstrap resample.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Input arrays y_true and y_pred must not be empty.")

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if not set(np.unique(y_true_arr)).issubset({0, 1}) or not set(np.unique(y_pred_arr)).issubset({0, 1}):
        raise ValueError("Inputs y_true and y_pred must contain only binary values (0 or 1).")

    if np.sum((y_true_arr == 1) | (y_pred_arr == 1)) == 0:
        raise ValueError("TP + FP + FN is 0. Cannot compute Jaccard score when there are no positives or positive predictions.")


def jaccard_score_binomial_ci(y_true: List[int],
                             y_pred: List[int],
                             confidence_level: float = 0.95,
                             method: str = 'wilson',
                             compute_ci: bool = True) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the Jaccard score (TP / (TP + FP + FN)) and optionally the confidence interval using binomial proportion methods.

    Given n = TP + FP + FN, TP follows Binomial(n, J), so a binomial
    proportion interval on TP / n is a valid interval for the Jaccard score J.
    """
    _check_jaccard_inputs(y_true, y_pred)

    check_method(method, proportion_conf_methods)
    check_confidence(confidence_level)

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    TP, FP, FN = TP[1], FP[1], FN[1]

    trials = TP + FP + FN

    result = float(binary_value('jaccard', TP, FP, FN, 0))
    if compute_ci:
        interval = proportion_confint(
            TP, trials, alpha=1 - confidence_level, method=method)
        return result, (float(interval[0]), float(interval[1]))
    else:
        return result


def jaccard_score_bootstrap(y_true: List[int],
                            y_pred: List[int],
                            confidence_level: float = 0.95,
                            method: str = 'bootstrap_bca',
                            n_resamples: int = 9999,
                            random_state: Optional[np.random.RandomState] = None,
                            plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    """Compute the Jaccard score confidence interval using the bootstrap method.

    Only the rows that count for Jaccard (TP, FP and FN) are resampled: TN rows
    never change the score, and the Wilson interval likewise treats
    n = TP + FP + FN as fixed. So no resample has TP + FP + FN = 0. (Before,
    such resamples scored 0, which pulled the lower bound to 0 when positives
    were rare.)
    """
    _check_jaccard_inputs(y_true, y_pred)
    yt_all, yp_all = np.asarray(y_true), np.asarray(y_pred)
    counts = (yt_all == 1) | (yp_all == 1)
    if counts.sum() < 2:
        warnings.warn(
            "Only one row is TP, FP or FN, so the Jaccard score has no bootstrap "
            "interval; the interval is NaN. Use method='wilson', or more data.",
            UserWarning, stacklevel=callers_stacklevel())
        return float(np.sum(yt_all[counts] == 1) / counts.sum()), (float("nan"), float("nan"))

    def jaccard_no_ci(yt, yp):
        yt_arr = np.asarray(yt)
        yp_arr = np.asarray(yp)
        tp = np.sum((yt_arr == 1) & (yp_arr == 1))
        # every resampled row is TP, FP or FN, so FP + FN is the rest of the rows
        return float(binary_value('jaccard', tp, len(yt_arr) - tp, 0, 0))

    return bootstrap_with_plot(
        y_true=yt_all[counts],
        y_pred=yp_all[counts],
        metric_func=jaccard_no_ci,
        metric_name="jaccard",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def jaccard_score(y_true: List[int],
                  y_pred: List[int],
                  confidence_level: float = 0.95,
                  method: str = 'wilson',
                  compute_ci: bool = True,
                  pos_label: Any = None,
                  **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the Jaccard score TP / (TP + FP + FN) of the positive class and optionally the confidence interval.

    Parameters
    ----------
    y_true, y_pred : List
        Binary labels: 0 and 1, or any two labels with ``pos_label``.
    confidence_level : float, optional
        The confidence level, by default 0.95.
    method : str, optional
        A proportion method ('wilson', 'normal', 'agresti_coull', 'beta',
        'jeffreys', 'binom_test') or a bootstrap method ('bootstrap_bca',
        'bootstrap_percentile', 'bootstrap_basic'), by default 'wilson'.
    compute_ci : bool, optional
        If False, only the score is returned, by default True.
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.

    Raises
    ------
    ValueError
        For empty input, labels other than 0 and 1 without ``pos_label``,
        more than two labels, an unknown method, or
        TP + FP + FN = 0 (no positive labels and no positive predictions).
    """
    kwargs = check_arguments(kwargs, confidence_level, strict=compute_ci and method in bootstrap_methods)
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if method not in proportion_conf_methods and method not in bootstrap_methods:
        raise ValueError(f"Unknown method {method!r}. Use one of {list(proportion_conf_methods) + list(bootstrap_methods)}.")
    _check_jaccard_inputs(y_true, y_pred)

    if not compute_ci:
        return jaccard_score_binomial_ci(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method='wilson', compute_ci=False)

    if method in bootstrap_methods:
        return jaccard_score_bootstrap(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, **kwargs)
    else:
        return jaccard_score_binomial_ci(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, compute_ci=True)
