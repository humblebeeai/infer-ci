"""Mean absolute percentage error: ``mape``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def mape(y_true: List[float],
         y_pred: List[float],
         confidence_level: float = 0.95,
         method: str = 'bootstrap_bca',
         compute_ci: bool = True,
         plot: bool = False,
         **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Mean Absolute Percentage Error and optionally the confidence interval.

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
        If true return the confidence interval as well as the MAPE score, by default True
    plot : bool, optional
        If true create histogram plot for bootstrap methods, by default False

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The MAPE score and optionally the confidence interval.
    """
    zeros = int(np.sum(np.asarray(y_true) == 0))
    if zeros:
        raise ValueError(
            f"MAPE is undefined when y_true contains 0 ({zeros} of {np.asarray(y_true).size} "
            "values are 0): each error is divided by its y_true. Use sym_mean_abs_per_error or "
            "mae for data with zeros.")

    def mape_metric(y_true, y_pred):
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        return np.mean(np.abs((y_true_arr - y_pred_arr) / y_true_arr)) * 100

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=mape_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        plot=plot,
        metric_name="mape",
        **kwargs
    )
