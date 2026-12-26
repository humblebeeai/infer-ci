"""Helpers shared by several classification metrics."""

import warnings
from typing import Optional

import numpy as np

from ..ci_warnings import EMPTY_CLASS, ZERO_DENOMINATOR, InferCIWarning
from ..intervals.bootstrap import bootstrap_methods
from ..result import CIResult
from ._formulas import class_labels


def zero_denominator_result(metric: str, function: str, denominator: str, n: int,
                            method: str, confidence_level: float, compute_ci: bool,
                            stacklevel: int = 3):
    """What a binary rate returns when its denominator is zero on the full data.

    The value is undefined, not 0: a :class:`CIResult` with ``estimate``,
    ``ci_lower`` and ``ci_upper`` set to ``None`` and the ``ZERO_DENOMINATOR``
    code, which unpacks as ``(nan, (nan, nan))``. Where the function returns a
    plain number (``compute_ci=False`` with a method that is not a bootstrap),
    the number is NaN. A ``ZERO_DENOMINATOR`` warning is emitted in both cases.
    """
    warnings.warn(InferCIWarning(
        ZERO_DENOMINATOR,
        f"{denominator} is 0, so {function} is undefined on this data; it is reported as "
        "no value (None in the result, NaN in the tuple), not 0."), stacklevel=stacklevel)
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


def warn_empty_classes(y_true, y_pred, metric: str, stacklevel: int = 3) -> None:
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
        "of these classes."), stacklevel=stacklevel)
