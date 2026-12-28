"""Mean squared error: ``mse``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def mse(y_true: List[float],
        y_pred: List[float],
        confidence_level: float = 0.95,
        method: str = 'bootstrap_bca',
        compute_ci: bool = True,
        plot: bool = False,
        **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Mean Squared Error and optionally the confidence interval.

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
        If true return the confidence interval as well as the MSE score, by default True
    plot : bool, optional
        If true create histogram plot for bootstrap methods, by default False

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The MSE score and optionally the confidence interval.
    """
    def mse_metric(y_true, y_pred):
        return np.mean(np.square(np.array(y_true) - np.array(y_pred)))

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=mse_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        plot=plot,
        metric_name="mse",
        **kwargs
    )
