"""Coefficient of determination (R²): ``r2_score``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import check_not_constant, compute_metric_with_optional_ci, is_constant


def r2_score(y_true: List[float],
             y_pred: List[float],
             confidence_level: float = 0.95,
             method: str = 'bootstrap_bca',
             compute_ci: bool = True,
             plot: bool = False,
             **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Coefficient of Determination (R²) and optionally the confidence interval.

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
        If true return the confidence interval as well as the R² score, by default True
    plot : bool, optional
        If true create histogram plot for bootstrap methods, by default False

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The R² score and optionally the confidence interval.
    """
    check_not_constant(y_true, "R²")

    def r2_metric(y_true, y_pred):
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        if is_constant(y_true_arr):
            return np.float64('nan')      # a resample in which every y_true is the same
        ss_res = np.sum(np.square(y_true_arr - y_pred_arr))
        ss_tot = np.sum(np.square(y_true_arr - np.mean(y_true_arr)))
        return 1 - (ss_res / ss_tot) if y_true_arr.size else np.float64('nan')

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=r2_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        plot=plot,
        metric_name="r2",
        **kwargs
    )
