"""Helpers shared by several classification metrics."""

import warnings
from typing import Optional

import numpy as np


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
