"""Root mean squared log error: ``rmse_log``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def rmse_log(y_true: List[float],
             y_pred: List[float],
             confidence_level: float = 0.95,
             method: str = 'bootstrap_bca',
             compute_ci: bool = True,
             **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Root Mean Squared Logarithmic Error (RMSLE) and optionally the confidence interval.

    Parameters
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
        If true return the confidence interval as well as RMSLE score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The RMSLE score and optionally the confidence interval.
    """
    def rmse_log_metric(y_true, y_pred):
        return np.sqrt(np.mean(np.square(np.log1p(np.array(y_true)) - np.log1p(np.array(y_pred)))))

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=rmse_log_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'rmse_log', **kwargs}
    )
