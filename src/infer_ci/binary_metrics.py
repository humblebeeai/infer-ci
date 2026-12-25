""" Confidence intervals for common binary metrics."""

from ast import Call
import statsmodels
from statsmodels.stats.proportion import proportion_confint
from typing import Any, List, Callable, Tuple, Union, Optional
from functools import partial
import numpy as np
import os
import warnings
from datetime import datetime
from .utils import get_positive_negative_counts, binarize_labels
from .methods import bootstrap_ci, bootstrap_methods, BootstrapParams
from .visualize import bootstrap_with_plot

proportion_conf_methods: List[str] = [
    'wilson',
    'normal',
    'agresti_coull',
    'beta',
    'jeffreys',
    'binom_test']





def _ratio(numerator, denominator):
    """Return numerator / denominator, or 0.0 when the denominator is 0.

    The division is exact: 25 of 25 is 1.0.

    The zero rule is for bootstrap resamples. A resample can lose every row
    that the denominator counts (for example every positive prediction, for
    precision); it then scores 0.0, as it did up to 0.3.0. A NaN there would
    make SciPy return a NaN interval for data that has a usable one.

    On the full data a zero denominator is handled before this is reached:
    ppv_score and tpr_score raise a ValueError; npv_score, fpr_score and
    tnr_score warn and return 0.0.
    """
    if denominator == 0:
        return np.float64(0.0)
    return numerator / denominator


def _warn_zero_denominator(metric: str, denominator: str) -> None:
    """Warn that a zero denominator returns 0.0 now and None in the next minor release."""
    warnings.warn(
        f"{denominator} is 0, so {metric} returns 0.0 with a NaN interval. This is deprecated: "
        "in the next minor release it will return None with a ZERO_DENOMINATOR warning.",
        FutureWarning, stacklevel=3)


def accuracy_score_binomial_ci(y_true: List[int],
                               y_pred: List[int],
                               confidence_level: float = 0.95,
                               method: str = 'wilson',
                               compute_ci: bool = True
                               ) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the accuracy score and the confidence interval.
        The confidence interval is computed as a binomial proportion,
        for more information see
        https://www.statsmodels.org/devel/generated/statsmodels.stats.proportion.proportion_confint.html

    Parameters
    ----------
    y_true : List[int]
        The grount truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The method for the stats model proportion method, by default 'wilson'
    compute_ci : bool, optional
        If true return the confidence interval as well as the accuract score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The accuracy score and optionally the confidence interval.
    """

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'

    correct = np.sum(np.array(y_pred) == np.array(y_true))
    acc = correct / len(y_pred)
    if compute_ci:
        interval = proportion_confint(
            correct,
            len(y_pred),
            alpha=1 - confidence_level,
            method=method)
        return acc, interval
    else:
        return acc


def accuracy_score_bootstrap(y_true: List[int],
                             y_pred: List[int],
                             confidence_level: float = 0.95,
                             method: str = 'bootstrap_bca',
                             n_resamples: int = 9999,
                             random_state: Optional[np.random.RandomState] = None,
                             plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    """Compute the accuray score confidence interval using the bootstrap method.

    Parameters
    ----------
    y_true : List[int]
        The grount truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence interval level , by default 0.95
    method : str, optional
        The bootstrapping method, by default 'bootstrap_bca'
    n_resamples : int, optional
        The number of bootstrap resamples, by default 9999
    random_state : Optional[np.random.RandomState], optional
        The random state for reproducability, by default None
    plot : bool, optional
        Whether to create histogram plot, by default False

    Returns
    -------
    Tuple[float, Tuple[float, float]]
        The accuracy score and the confidence interval.
    """

    accuracy_score_no_ci = partial(
        accuracy_score_binomial_ci,
        compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=accuracy_score_no_ci,
        metric_name="accuracy",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def accuracy_score(y_true: List[int],
                   y_pred: List[int],
                   confidence_level: float = 0.95,
                   method: str = 'wilson',
                   compute_ci: bool = True,
                   **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
        Compute the accuracy score and optionally the confidence interval.
        Parameters
        ----------
        y_true : List[int]
            The grount truth labels.
        y_pred : List[int]
            The predicted categories.
        confidence_level : float, optional
            The confidence interval level, by default 0.95
        method : str, optional
            The method for the stats model proportion method, by default 'wilson'
        compute_ci : bool, optional
            If true return the confidence interval as well as the accuract score, by default True

        Returns
        -------
        Union[float, Tuple[float, Tuple[float, float]]]
            The accuracy score and optionally the confidence interval.
    """
    if method in bootstrap_methods:
        return accuracy_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return accuracy_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)


def ppv_score_binomial_ci(y_true: List[int],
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
    TP, FP = TP[1], FP[1]

    result = _ratio(TP, TP + FP)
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
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(np.asarray(y_pred) == 1) == 0:
        raise ValueError("TP + FP is 0. Cannot compute precision when there are no positive predictions.")
    if method in bootstrap_methods:
        return ppv_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return ppv_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)


def npv_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci=True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'
    assert np.min(y_true) >= 0 and np.max(
        y_true) <= 1, 'This metric is supported only for binary classification'
    assert np.min(y_pred) >= 0 and np.max(
        y_pred) <= 1, 'This metric is supported only for binary classification'

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    TN, FN = TN[1], FN[1]

    result = _ratio(TN, TN + FN)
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

    When TN + FN is 0, it returns 0.0 with a NaN interval and a FutureWarning:
    in the next minor release it will return None with a ZERO_DENOMINATOR warning.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(y_pred == 0) == 0:
        _warn_zero_denominator("npv_score", "TN + FN")
    if method in bootstrap_methods:
        return npv_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return npv_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)


def tpr_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci=True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'
    assert np.min(y_true) >= 0 and np.max(
        y_true) <= 1, 'This metric is supported only for binary classification'
    assert np.min(y_pred) >= 0 and np.max(
        y_pred) <= 1, 'This metric is supported only for binary classification'

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    TP, FN = TP[1], FN[1]

    result = _ratio(TP, TP + FN)
    if compute_ci:
        interval = proportion_confint(
            TP, TP + FN, alpha=1 - confidence_level, method=method)
        return result, interval
    else:
        return result


def tpr_score_bootstrap(y_true: List[int],
                        y_pred: List[int],
                        confidence_level: float = 0.95,
                        method: str = 'bootstrap_bca',
                        n_resamples: int = 9999,
                        random_state: Optional[np.random.RandomState] = None,
                        plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    tpr_score_no_ci = partial(tpr_score_binomial_ci, compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=tpr_score_no_ci,
        metric_name="recall",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def tpr_score(y_true: List[int],
              y_pred: List[int],
              confidence_level: float = 0.95,
              method: str = 'wilson',
              compute_ci: bool = True,
              pos_label: Any = None,
              **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Recall (TPR) of the positive class for binary labels.

    Raises a ValueError when there are no positive labels (TP + FN = 0),
    because recall and its confidence interval are not defined.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(np.asarray(y_true) == 1) == 0:
        raise ValueError("TP + FN is 0. Cannot compute recall when there are no positive labels.")
    if method in bootstrap_methods:
        return tpr_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return tpr_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci=compute_ci)


def fpr_score_binomial_ci(y_true: List[int],
                          y_pred: List[int],
                          confidence_level: float = 0.95,
                          method: str = 'wilson',
                          compute_ci=True) -> Union[float, Tuple[float, Tuple[float, float]]]:

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'
    assert np.min(y_true) >= 0 and np.max(
        y_true) <= 1, 'This metric is supported only for binary classification'
    assert np.min(y_pred) >= 0 and np.max(
        y_pred) <= 1, 'This metric is supported only for binary classification'

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    FP, TN = FP[1], TN[1]

    result = _ratio(FP, FP + TN)
    if compute_ci:
        interval = proportion_confint(
            FP, FP + TN, alpha=1 - confidence_level, method=method)
        return result, interval
    else:
        return result


def fpr_score_bootstrap(y_true: List[int],
                        y_pred: List[int],
                        confidence_level: float = 0.95,
                        method: str = 'bootstrap_bca',
                        n_resamples: int = 9999,
                        random_state: Optional[np.random.RandomState] = None,
                        plot: bool = False) -> Tuple[float, Tuple[float, float]]:
    fpr_score_no_ci = partial(fpr_score_binomial_ci, compute_ci=False)
    
    return bootstrap_with_plot(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=fpr_score_no_ci,
        metric_name="fpr",
        confidence_level=confidence_level,
        method=method,
        n_resamples=n_resamples,
        random_state=random_state,
        plot=plot
    )


def fpr_score(y_true: List[int],
              y_pred: List[int],
              confidence_level: float = 0.95,
              method: str = 'wilson',
              compute_ci: bool = True,
              pos_label: Any = None,
              **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """False positive rate (FPR) for binary labels.

    When FP + TN is 0, it returns 0.0 with a NaN interval and a FutureWarning:
    in the next minor release it will return None with a ZERO_DENOMINATOR warning.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(y_true == 0) == 0:
        _warn_zero_denominator("fpr_score", "FP + TN")
    if method in bootstrap_methods:
        return fpr_score_bootstrap(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, **kwargs)
    else:
        return fpr_score_binomial_ci(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, compute_ci=compute_ci)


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
    TN, FP = TN[1], FP[1]

    result = _ratio(TN, TN + FP)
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

    When TN + FP is 0, it returns 0.0 with a NaN interval and a FutureWarning:
    in the next minor release it will return None with a ZERO_DENOMINATOR warning.

    Parameters
    ----------
    pos_label : optional
        The positive class. By default (None) the labels must be 0 and 1 and
        class 1 is positive. Pass it for other labels, for example
        ``pos_label="yes"`` or ``pos_label=0``.
    """
    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    if np.sum(y_true == 0) == 0:
        _warn_zero_denominator("tnr_score", "TN + FP")
    if method in bootstrap_methods:
        return tnr_score_bootstrap(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, **kwargs)
    else:
        return tnr_score_binomial_ci(
            y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, method=method, compute_ci=compute_ci)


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

    assert method in proportion_conf_methods, f'Proportion CI method {method} not in {proportion_conf_methods}'
    assert 0 <= confidence_level <= 1, f'confidence_level has to be between 0 and 1 but is {confidence_level}'

    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred)
    TP, FP, FN = TP[1], FP[1], FN[1]

    trials = TP + FP + FN

    result = float(TP / trials)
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
            UserWarning, stacklevel=3)
        return float(np.sum(yt_all[counts] == 1) / counts.sum()), (float("nan"), float("nan"))

    def jaccard_no_ci(yt, yp):
        yt_arr = np.asarray(yt)
        yp_arr = np.asarray(yp)
        tp = np.sum((yt_arr == 1) & (yp_arr == 1))
        return float(tp / len(yt_arr))  # every resampled row is TP, FP or FN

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
