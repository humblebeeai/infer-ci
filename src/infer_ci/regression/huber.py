"""Huber loss: ``huber_loss``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import compute_metric_with_optional_ci


def huber_loss(y_true: List[float],
               y_pred: List[float],
               delta: float = 1.0,
               confidence_level: float = 0.95,
               method: str = 'bootstrap_bca',
               compute_ci: bool = True,
               **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Huber Loss and optionally the confidence interval.

    Parameters
    ----------
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    delta : float, optional
        The point where the loss function changes from quadratic to linear, by default 1.0
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'
    compute_ci : bool, optional
        If true return the confidence interval as well as the Huber Loss score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The Huber Loss score and optionally the confidence interval.
    """
    def huber_loss_metric(y_true, y_pred):
        error = np.array(y_true) - np.array(y_pred)
        is_small_error = np.abs(error) <= delta
        squared_loss = 0.5 * np.square(error)
        linear_loss = delta * (np.abs(error) - 0.5 * delta)
        return np.mean(np.where(is_small_error, squared_loss, linear_loss))

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=huber_loss_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'huber_loss', **kwargs}
    )
