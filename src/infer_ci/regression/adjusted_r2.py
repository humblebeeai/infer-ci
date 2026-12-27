"""Adjusted R²: ``adjusted_r2_score``."""

from typing import List, Tuple, Union

import numpy as np

from ._shared import check_not_constant, compute_metric_with_optional_ci, is_constant


def adjusted_r2_score(num_features: int,
                      y_true: List[float],
                      y_pred: List[float],
                      confidence_level: float = 0.95,
                      method: str = 'bootstrap_bca',
                      compute_ci: bool = True,
                      **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Compute the Adjusted Coefficient of Determination (R²) and optionally confidence interval.

    Parameters
    ----------
    num_features : int
        The number of features used in the model.
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    confidence_level: float, optional
        The confidence interval level, by default 0.95
    method: str, optional
        The bootstrap method, by default 'bootstrap_bca'
    compute_ci: bool, optional
        If true return the confidence interval as well as Adjusted R² score, by default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The Adjusted R² score and optionally the confidence interval.

    Raises
    ------
    ValueError
        If num_features is not a non-negative integer, or if there are not
        more than num_features + 1 samples (the formula divides by
        n - num_features - 1).
    """
    if isinstance(num_features, bool) or not isinstance(num_features, (int, np.integer)) or num_features < 0:
        raise ValueError(f"num_features must be a non-negative integer, got {num_features!r}")
    n_samples = len(y_true)
    if n_samples <= num_features + 1:
        raise ValueError(
            f"Adjusted R² needs more than num_features + 1 samples: got {n_samples} samples "
            f"and num_features={num_features}")

    check_not_constant(y_true, "Adjusted R²")

    def adjusted_r2_metric(y_true, y_pred):
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        n = len(y_true)
        if is_constant(y_true_arr) or n <= num_features + 1:
            # a resample in which every y_true is the same, or leave-one-out
            # data with too few rows for the formula
            return np.float64('nan')
        ss_nominator = np.sum(np.square(y_true_arr - y_pred_arr))
        ss_denominator = np.sum(np.square(y_true_arr - np.mean(y_true_arr)))
        r2_val = 1 - (ss_nominator / ss_denominator)
        return 1 - (1 - r2_val) * (n - 1) / (n - num_features - 1)

    return compute_metric_with_optional_ci(
        y_true=y_true,
        y_pred=y_pred,
        metric_func=adjusted_r2_metric,
        confidence_level=confidence_level,
        method=method,
        compute_ci=compute_ci,
        **{'metric_name': 'adjusted_r2_score', **kwargs}
    )
