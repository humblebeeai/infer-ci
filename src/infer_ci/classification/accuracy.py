"""Accuracy."""

from functools import partial
from typing import List, Optional, Tuple, Union

import numpy as np

from ..intervals.bootstrap import bootstrap_methods
from ..intervals.proportion import proportion_conf_methods, proportion_confint
from ..visualize import bootstrap_with_plot
from .._validation import (
    check_arguments, check_confidence, check_method, check_same_length, one_dimensional,
)
from ._formulas import BINARY_FORMULAS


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

    check_method(method, proportion_conf_methods)
    check_confidence(confidence_level)

    # Accuracy is defined for any labels: the correct rows over all rows. In
    # the formula table the correct rows are tp + tn and the wrong ones fp + fn.
    # A column of shape (n, 1) is read as n labels; compared with a flat array
    # as it is, numpy would compare every row with every row.
    y_true = one_dimensional(y_true, "y_true")
    y_pred = one_dimensional(y_pred, "y_pred")
    check_same_length(y_true, y_pred)
    correct = np.sum(y_pred == y_true)
    numerator, denominator = BINARY_FORMULAS['accuracy'](correct, len(y_pred) - correct, 0, 0)
    acc = numerator / denominator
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

    y_true = one_dimensional(y_true, "y_true")
    y_pred = one_dimensional(y_pred, "y_pred")
    check_same_length(y_true, y_pred)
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
    kwargs = check_arguments(kwargs, confidence_level, strict=method in bootstrap_methods)
    if method in bootstrap_methods:
        return accuracy_score_bootstrap(
            y_true, y_pred, confidence_level, method, **kwargs)
    else:
        return accuracy_score_binomial_ci(
            y_true, y_pred, confidence_level, method, compute_ci)
