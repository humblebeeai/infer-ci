"""The interval and plot handling that every regression metric function uses."""

from typing import Callable, List, Tuple, Union

import numpy as np

from .._validation import check_arguments, check_same_length, flatten_column
from ..intervals.bootstrap import (
    ResampledTuple,
    bootstrap_ci,
    bootstrap_methods,
    jackknife_ci,
    regression_conf_methods,
)


def regression_arrays(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    """``y_true`` and ``y_pred`` as arrays that the metric formulas can subtract.

    - A single column of shape (n, 1) is flattened: subtracted from a flat
      array as it is, numpy would pair every row with every row.
    - Integers become float64: small integer types wrap around on subtraction
      and squaring (``uint8`` 10 - 20 is 246).

    Other inputs are returned as arrays without change. Inputs of different
    length raise ``ValueError``.
    """
    arrays = []
    for values in (y_true, y_pred):
        values = flatten_column(values)
        if values.dtype.kind in 'iu':
            values = values.astype(np.float64)
        arrays.append(values)
    check_same_length(*arrays)
    return arrays[0], arrays[1]


def is_constant(values) -> bool:
    """True when ``values`` is not empty and all its values are equal.

    Compared value by value: the variance of equal values such as 0.1 is not
    always exactly 0 in floating point.
    """
    values = np.asarray(values)
    return values.size > 0 and bool(np.all(values == values.flat[0]))


def check_not_constant(y_true, name: str) -> None:
    """Raise ``ValueError`` when every value of ``y_true`` is the same."""
    if is_constant(y_true):
        raise ValueError(
            f"{name} is undefined when every value in y_true is the same "
            f"({np.asarray(y_true).ravel().tolist()[0]!r}): it divides by the variation of y_true, "
            "which is 0.")


def compute_confidence_interval(y_true: List[float],
                                 y_pred: List[float],
                                 metric_func: Callable,
                                 confidence_level: float = 0.95,
                                 method: str = 'bootstrap_bca',
                                 return_samples: bool = False,
                                 **kwargs) -> Union[Tuple[float, Tuple[float, float]], Tuple[float, Tuple[float, float], np.ndarray]]:
    """
    Generic helper function to compute confidence intervals for any metric.

    Parameters
    ----------
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    metric_func : Callable
        Function that computes the metric from y_true and y_pred.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The method to use ('jackknife' or bootstrap methods), by default 'bootstrap_bca'
    return_samples : bool, optional
        Whether to return bootstrap samples for plotting, by default False
    **kwargs
        Additional arguments passed to bootstrap_ci

    Returns
    -------
    Union[Tuple[float, Tuple[float, float]], Tuple[float, Tuple[float, float], np.ndarray]]
        The metric value and confidence interval (lower, upper), optionally with bootstrap samples
    """
    if method == 'jackknife':
        return jackknife_ci(y_true, y_pred, metric_func, confidence_level)
    elif method in bootstrap_methods:
        return bootstrap_ci(y_true=y_true,
                            y_pred=y_pred,
                            metric=metric_func,
                            confidence_level=confidence_level,
                            n_resamples=kwargs.get('n_resamples', 9999),
                            method=method,
                            random_state=kwargs.get('random_state', None),
                            return_samples=return_samples,
                            drop_undefined=True)
    else:
        raise ValueError(f"Unknown method: {method}. Available methods: {regression_conf_methods}")


def compute_metric_with_optional_ci(y_true: List[float],
                                     y_pred: List[float],
                                     metric_func: Callable,
                                     confidence_level: float = 0.95,
                                     method: str = 'bootstrap_bca',
                                     compute_ci: bool = True,
                                     plot: bool = False,
                                     metric_name: str = "metric",
                                     **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """
    Generic function to compute a metric with optional confidence interval.

    Parameters
    ----------
    y_true : List[float]
        The ground truth target values.
    y_pred : List[float]
        The predicted target values.
    metric_func : Callable
        Function that computes the metric from y_true and y_pred.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    method : str, optional
        The method to use, by default 'bootstrap_bca'
    compute_ci : bool, optional
        Whether to compute confidence interval, by default True
    plot : bool, optional
        Whether to create histogram plot (only for bootstrap methods), by default False
    metric_name : str, optional
        Name of the metric for plot labeling, by default "metric"
    **kwargs
        Additional arguments passed to bootstrap_ci

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric value or (metric_value, (lower, upper)) if compute_ci=True
    """
    kwargs = check_arguments(kwargs, confidence_level)
    y_true, y_pred = regression_arrays(y_true, y_pred)
    if compute_ci:
        # Check if plotting is requested and method is bootstrap
        if plot and method.startswith('bootstrap'):
            # Use the new bootstrap_with_plot helper
            from ..visualize import create_bootstrap_histogram_plot

            # Get bootstrap samples for plotting
            result_with_samples = compute_confidence_interval(
                y_true, y_pred, metric_func, confidence_level, method,
                return_samples=True, **kwargs
            )
            metric_value, ci, bootstrap_samples = result_with_samples

            # Create and save the histogram plot using the new visualization system
            plot_path = create_bootstrap_histogram_plot(
                bootstrap_samples, metric_value, ci, metric_name, method, confidence_level, "regression"
            )
            print(f"Histogram plot saved to: {plot_path}")

            # Return metric_value, ci, and filepath when plot=True
            if isinstance(result_with_samples, ResampledTuple):
                return ResampledTuple((metric_value, ci, plot_path),
                                      result_with_samples.n_resamples, result_with_samples.n_valid)
            return metric_value, ci, plot_path
        else:
            return compute_confidence_interval(y_true, y_pred, metric_func, confidence_level, method, **kwargs)
    else:
        return metric_func(y_true, y_pred)
