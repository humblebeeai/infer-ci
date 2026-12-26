"""Helpers shared by several classification metrics."""

import warnings
from typing import Optional

import numpy as np

from ..ci_warnings import EMPTY_CLASS, InferCIWarning
from ._formulas import class_labels


def warn_zero_denominator(metric: str, denominator: str) -> None:
    """Warn that a zero denominator returns 0.0 now and None in the next minor release."""
    warnings.warn(
        f"{denominator} is 0, so {metric} returns 0.0 with a NaN interval. This is deprecated: "
        "in the next minor release it will return None with a ZERO_DENOMINATOR warning.",
        FutureWarning, stacklevel=3)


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
