"""Helpers shared by several classification metrics."""

import inspect
import warnings
from typing import Callable, Optional

import numpy as np

from ..ci_warnings import EMPTY_CLASS, ZERO_DENOMINATOR, InferCIWarning
from .._validation import callers_stacklevel, check_method
from ..intervals.bootstrap import bootstrap_methods
from ..intervals.proportion import proportion_conf_methods
from ..result import CIResult
from ._formulas import class_labels


def zero_denominator_result(metric: str, function: str, denominator: str, n: int,
                            method: str, confidence_level: float, compute_ci: bool,
                            bootstrap: Callable, options: dict):
    """What a binary rate returns when its denominator is zero on the full data.

    The value is undefined, not 0: a :class:`CIResult` with ``estimate``,
    ``ci_lower`` and ``ci_upper`` set to ``None`` and the ``ZERO_DENOMINATOR``
    code, which unpacks as ``(nan, (nan, nan))``. Where the function returns a
    plain number (``compute_ci=False`` with a method that is not a bootstrap),
    the number is NaN. A ``ZERO_DENOMINATOR`` warning is emitted in both cases.

    Nothing is computed, so the arguments are checked here as the computation
    would: ``method``, and for a bootstrap method the ``options`` that
    ``bootstrap``, the function that would be called, accepts.
    """
    check_method(method, list(proportion_conf_methods) + list(bootstrap_methods))
    if method in bootstrap_methods:
        inspect.signature(bootstrap).bind(None, None, confidence_level, method, **options)
    warnings.warn(InferCIWarning(
        ZERO_DENOMINATOR,
        f"{denominator} is 0, so {function} is undefined on this data; it is reported as "
        "no value (None in the result, NaN in the tuple), not 0."), stacklevel=callers_stacklevel())
    if not compute_ci and method not in bootstrap_methods:
        return float('nan')
    return CIResult(estimate=None, ci_lower=None, ci_upper=None, method=method,
                    confidence=confidence_level, n=n, warnings=[ZERO_DENOMINATOR],
                    metric=metric)


def default_average(y_true, y_pred, average: Optional[str]) -> str:
    """Return the averaging mode to use when ``average`` is not given.

    Labels that contain only 0 and 1 (or False and True) are treated as binary
    data and use ``'binary'`` (the score of class 1). All other labels use
    ``'micro'``, including labels such as {1, 2} and the strings '0' and '1'.
    An explicit ``average`` is returned unchanged.
    """
    if average is not None:
        return average
    labels = np.union1d(np.unique(np.asarray(y_true)), np.unique(np.asarray(y_pred)))
    return 'binary' if set(labels.tolist()) <= {0, 1} else 'micro'


def interval_method(metric: str, average: str, method: str) -> str:
    """The method that gives the interval of F1, precision or recall for this average.

    Without a bootstrap there is one method for micro and macro averages and for
    binary F1: 'takahashi', the delta method. Binary precision and recall are
    proportions; 'takahashi' means 'wilson' there.
    """
    if method in bootstrap_methods:
        return method
    if average != 'binary' or metric == 'f1':
        return 'takahashi'
    return 'wilson' if method == 'takahashi' else method


def check_average_method(metric: str, average: str, method: str) -> None:
    """Raise for an unknown ``method``; warn for one that this average does not use."""
    check_method(method, ['takahashi'] + list(proportion_conf_methods) + list(bootstrap_methods)
                 + ['delong', 'jackknife'])
    used = interval_method(metric, average, method)
    if method == used or method == 'takahashi':
        return
    name = 'binary F1' if average == 'binary' else f"{average} {'F1' if metric == 'f1' else metric}"
    warnings.warn(
        f"method='{method}' is ignored for {name}: the confidence interval uses the delta "
        "method ('takahashi'). Choose a bootstrap method (for example 'bootstrap_bca') to use "
        "bootstrap instead.", UserWarning, stacklevel=callers_stacklevel())


def warn_empty_classes(y_true, y_pred, metric: str) -> None:
    """Warn when a class has a zero denominator in macro precision or recall.

    For precision that is a class that is never predicted; for recall a class
    that is not in ``y_true``. The class counts as 0 in the average.
    """
    counted = y_pred if metric == 'precision' else y_true
    present = set(np.unique(np.asarray(counted)).tolist())
    empty = [label for label in class_labels(y_true, y_pred).tolist() if label not in present]
    if not empty:
        return
    reason = "never predicted" if metric == 'precision' else "not in y_true"
    warnings.warn(InferCIWarning(
        EMPTY_CLASS,
        f"The {metric} of class(es) {empty} has a zero denominator ({reason}), so it counts as 0 "
        "in the macro average, as in scikit-learn; the interval does not cover the uncertainty "
        "of these classes."), stacklevel=callers_stacklevel())
