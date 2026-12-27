"""Median absolute error: ``med_abs_err``."""

import warnings
from typing import List, Tuple, Union

import numpy as np

from .._validation import callers_stacklevel
from ..ci_warnings import JACKKNIFE_MEDIAN, InferCIWarning
from ._formulas import statistic_value
from ._shared import compute_metric_with_optional_ci


def med_abs_err(y_true: List[float],
                y_pred: List[float],
                confidence_level: float = 0.95,
                method: str = 'bootstrap_bca',
                compute_ci: bool = True,
                **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Median Absolute Error and optionally the confidence interval.

    Parameters
    ----------
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'. 'jackknife' emits a
        JACKKNIFE_MEDIAN warning: its interval is not reliable for a median.
    compute_ci : bool, optional
        If true return the confidence interval as well as the Median Absolute Error score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The Median Absolute Error score and optionally the confidence interval.
    """
    def med_abs_err_metric(y_true, y_pred):
        return statistic_value(np.array(y_true) - np.array(y_pred), 'median_abs')

    result = compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=med_abs_err_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'med_abs_err', **kwargs}
    )
    if compute_ci and method == 'jackknife':
        warnings.warn(InferCIWarning(JACKKNIFE_MEDIAN), stacklevel=callers_stacklevel())
    return result
