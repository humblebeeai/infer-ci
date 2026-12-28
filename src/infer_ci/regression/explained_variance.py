"""Explained variance score: ``exp_var_score``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import check_not_constant, compute_metric_with_optional_ci, is_constant


def exp_var_score(y_true: List[float],
                  y_pred: List[float],
                  confidence_level: float = 0.95,
                  method: str = 'bootstrap_bca',
                  compute_ci: bool = True,
                  **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Explained Variance Score and optionally the confidence interval.

    Parameters
    ----------
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'
    compute_ci : bool, optional
        If true return the confidence interval as well as the Explained Variance Score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The Explained Variance Score and optionally the confidence interval.
    """
    check_not_constant(y_true, "The explained variance score")

    def exp_var_metric(y_true, y_pred):
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        if is_constant(y_true_arr) or not y_true_arr.size:
            return np.float64('nan')      # a resample in which every y_true is the same
        numerator = np.var(y_true_arr - y_pred_arr)
        denominator = np.var(y_true_arr)
        return 1 - (numerator / denominator)

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=exp_var_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'exp_var_score', **kwargs}
    )
