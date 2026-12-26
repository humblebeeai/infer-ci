"""Root mean squared error: ``rmse``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def rmse(y_true: List[float],
         y_pred: List[float],
         confidence_level: float = 0.95,
         method: str = 'bootstrap_bca',
         compute_ci: bool = True,
         plot: bool = False,
         **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Root Mean Squared Error and optionally the confidence interval.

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
        If true return the confidence interval as well as the RMSE score, by default True
    plot : bool, optional
        If true create histogram plot for bootstrap methods, by default False

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The RMSE score and optionally the confidence interval.
    """
    def rmse_metric(y_true, y_pred):
        return np.sqrt(np.mean(np.square(np.array(y_true) - np.array(y_pred))))

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=rmse_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        plot=plot,
        metric_name="rmse",
        **kwargs
    )
