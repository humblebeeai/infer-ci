"""Precision: ``ppv_score`` for binary labels, ``precision_score`` with binary, micro or macro averaging."""

from functools import partial
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..intervals import takahashi
from ..intervals.bootstrap import bootstrap_ci, bootstrap_methods
from ..intervals.proportion import proportion_conf_methods, proportion_confint
from .._validation import (
    binarize_labels, check_arguments, check_confidence, check_method, check_zero_one,
)
from ..visualize import bootstrap_with_plot
from ._formulas import (
    binary_value, class_labels, get_positive_negative_counts, macro_rates, micro_value,
)
from ._shared import check_average_method, default_average, warn_empty_classes


def ppv_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci: bool = True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    check_method(method, proportion_conf_methods)
    check_confidence(confidence_level)
    check_zero_one(y_true, y_pred)

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    result = binary_value('precision', TP[1], FP[1], FN[1], TN[1])
    TP, FP = TP[1], FP[1]

    if compute_ci:
        interval = proportion_confint(
            TP, TP + FP, alpha=1 - confidence_level, method=method)
        return result, interval
    else:
        return result


def ppv_score_bootstrap(y_true: List[int],
                        y_pred: List[int],
                        confidence_level: float = 0.95,
                        method: str = 'bootstrap_bca',
                        n_resamples: int = 9999,
                        random_state: Optional[np.random.RandomState] = None,
                        plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    ppv_score_no_ci = partial(ppv_score_binomial_ci, compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=ppv_score_no_ci,
        metric_name="precision",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def ppv_score(y_true: List[int],
              y_pred: List[int],
              confidence_level: float = 0.95,
              method: str = 'wilson',
              compute_ci: bool = True,
              pos_label: Any = None,
              **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Precision (PPV) of the positive class for binary labels.

    Raises a ValueError when there are no positive predictions (TP + FP = 0),
    because precision and its confidence interval are not defined.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    kwargs = check_arguments(kwargs, confidence_level, strict=method in bootstrap_methods)
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(np.asarray(y_pred) == 1) == 0:
        raise ValueError("TP + FP is 0. Cannot compute precision when there are no positive predictions.")
    if method in bootstrap_methods:
        return ppv_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return ppv_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)


def precision_score_takahashi(y_true: List[int],
                              y_pred: List[int],
                              confidence_level: float = 0.95,
                              average: str = 'micro',
                              compute_ci: bool = True,
                              labels: Optional[Sequence] = None) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the precision score according to the takahasi paper.
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/#APP1

    The macro case isn't derived in the paper, so instead we derive it ourselves

    The derivation is based on 3 parts:
    1. Assuming the confusion matrix p distribution is a multinomial distribution,
    2. Use the delta method to compute the variance of
    the precision
    n * variance(f1) = (∂Precision/∂p)T * [diag(p) - ppT] * (∂∂Precision/∂p)
    3. To compute ∂∂Precision/∂p:
    ∂Precision / ∂p_ii = (1 - Precision]) / categories
    ∂Precision / ∂p_ji = -(∂Precision_i) / (#categories * ∑k (p_ki) )

    p_ij are the fraction of the detections from category i that were classified as category j



    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence level, by default 0.95
    average : str, optional
        The avarging method accross multiple categories., by default 'micro'.
        Currently only 'micro' is supported, 'macro' to be implemented.

    compute_ci : bool, optional
        If True, the confidence interval will be computed as well, otherwise only the metric.
        By default True
    labels : optional
        The classes. By default the labels that appear in y_true or y_pred.
        The bootstrap passes the labels of the full data, so that every
        resample is averaged over the same classes.

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric, and (optionally) the confidence interval low, high tuple.
    """
    if average not in ('micro', 'macro'):
        raise ValueError(f"average={average!r} is not supported. Available: binary, micro, macro")
    if labels is None:
        labels = class_labels(y_true, y_pred)

    if average == 'micro':
        FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred, labels)
        precision = micro_value(TP, len(y_pred))
        if compute_ci:
            return precision, takahashi.micro_interval(precision, len(y_pred), confidence_level)
        return precision
    precision_macro, P_i, totals, p = macro_rates(y_true, y_pred, axis=0, labels=labels)
    if compute_ci:
        return precision_macro, takahashi.macro_rate_interval(
            precision_macro, P_i, totals, p, len(y_true), confidence_level, axis=0)
    return precision_macro


def precision_score_bootstrap(y_true: List[int],
                              y_pred: List[int],
                              confidence_level: float = 0.95,
                              average: str = 'micro',
                              method: str = 'bootstrap_bca',
                              n_resamples: int = 9999,
                              random_state: Optional[np.random.RandomState] = None) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """The bootstrap for the precision score.

    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence level, by default 0.95
    average : str, optional
        The avarging method accross multiple categories., by default 'micro'.
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'
    n_resamples : int, optional
        The number of bootstrap resamples, by default 9999
    random_state : Optional[np.random.RandomState], optional
        The random state for reproducability, by default None

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric, and (optionally) the confidence interval low, high tuple.
    """
    precision_score_no_ci = partial(
        precision_score_takahashi,
        average=average,
        compute_ci=False,
        labels=class_labels(y_true, y_pred))
    return bootstrap_ci(y_true=y_true,
                        y_pred=y_pred,
                        metric=precision_score_no_ci,
                        confidence_level=confidence_level,
                        n_resamples=n_resamples,
                        method=method,
                        random_state=random_state)


def precision_score(y_true: List[int],
                    y_pred: List[int],
                    confidence_level: float = 0.95,
                    average: Optional[str] = None,
                    method: str = 'takahashi',
                    compute_ci: bool = True,
                    pos_label: Any = None,
                    **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Return the precision score with binary, micro or macro averaging.

    With average='macro', a class that is never predicted counts as 0 in the
    average, as in scikit-learn, and a EMPTY_CLASS warning is emitted.

    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence level , by default 0.95
    average : str, optional
        The averaging method: 'binary', 'micro' or 'macro'. By default None:
        'binary' (the score of class 1) when y_true and y_pred contain only
        0 and 1, and 'micro' otherwise.
        Labels such as {1, 2} or the strings '0' and '1' use 'micro'.
    method : str, optional
        The method for the confidence interval. If one of the bootstrap methods, bootstrap will be used.
        The values supported are 'takahashi', 'bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic'.
        With average='binary', 'takahashi' falls back to 'wilson', and the
        proportion methods ('wilson', 'normal', 'agresti_coull', 'beta',
        'jeffreys', 'binom_test') are also accepted.
    compute_ci : bool, optional
        If True, the confidence interval will be computed as well, otherwise only the metric.
        By default True
    pos_label : optional
        The positive class of binary labels, for example ``pos_label="yes"`` or
        ``pos_label=0``. The labels are mapped to 0 and 1 first, so the default
        average is then 'binary'. By default (None) only the labels 0 and 1
        are read as binary, with class 1 positive.

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric, and (optionally) the confidence interval low, high tuple.
    """

    if pos_label is not None:
        y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    average = default_average(y_true, y_pred, average)
    if average == 'macro':
        warn_empty_classes(y_true, y_pred, 'precision')

    if average == 'binary':
        # Binary precision/recall is a single proportion. The delta method
        # would give the normal (Wald) interval, which covers badly for small
        # samples and values near 0 or 1 (Brown, Cai & DasGupta, 2001), so
        # use the Wilson interval instead.
        if method == 'takahashi':
            method = 'wilson'
        return ppv_score(y_true, y_pred, confidence_level, method,
                         compute_ci=compute_ci, **kwargs)

    kwargs = check_arguments(kwargs, confidence_level, strict=method in bootstrap_methods)
    check_average_method('precision', average, method)
    if method in bootstrap_methods:
        return precision_score_bootstrap(
            y_true, y_pred, confidence_level, average, method, **kwargs)
    else:
        return precision_score_takahashi(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, average=average, compute_ci=compute_ci)
