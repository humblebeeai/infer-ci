"""Symmetric mean absolute percentage error: ``sym_mean_abs_per_error``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def sym_mean_abs_per_error(
        y_true: List[float],
        y_pred: List[float],
        confidence_level: float = 0.95,
        method: str = 'bootstrap_bca',
        compute_ci: bool = True,
        **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Symmetric Mean Absolute Percentage Error (SMAPE) and optionally the confidence interval

    Parameters:
    ----------
    y_true: List[float]
        The ground truth target values.
    y_pred: List[float]
        The predicted target values.
    confidence_level: float, optional
        The confidence interval level, by default 0.95
    method: str, optional
        The bootstrap method, by default 'bootstrap_bca'
    compute_ci: bool, optional
        If true return the confidence interval as well as SMAPE score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The SMAPE score and optionally the confidence interval.
    """
    def smape_metric(y_true, y_pred):
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        return np.mean(2 * np.abs(y_pred_arr - y_true_arr) / (np.abs(y_true_arr) + np.abs(y_pred_arr) + 1e-15)) * 100

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=smape_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **kwargs
    )
