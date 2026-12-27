"""Mean bias deviation: ``mean_bia_dev``."""

from typing import List, Tuple, Union

import numpy as np

from ._formulas import statistic_value
from ._shared import compute_metric_with_optional_ci


def mean_bia_dev(y_true: List[float],
                 y_pred: List[float],
                 confidence_level: float = 0.95,
                 method: str = 'bootstrap_bca',
                 compute_ci: bool = True,
                 **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Mean Bias Deviation and optionally the confidence interval.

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
        If true return the confidence interval as well as the Mean Bias Deviation score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The Mean Bias Deviation score and optionally the confidence interval.
    """
    def mean_bia_dev_metric(y_true, y_pred):
        return statistic_value(np.array(y_pred) - np.array(y_true), 'mean')

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=mean_bia_dev_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'mean_bia_dev', **kwargs}
    )
