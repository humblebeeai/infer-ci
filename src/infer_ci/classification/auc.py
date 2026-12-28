"""ROC AUC."""

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn.metrics
from scipy.stats import norm

from ..intervals.clipping import clip_unit_interval
from ..intervals.bootstrap import bootstrap_ci, bootstrap_methods
from ..intervals.delong import delong_roc_variance
from .._validation import binarize_labels, check_arguments, check_method, check_same_length, flatten_column


def roc_auc_score_bootstrap(y_true: List,
                            y_pred: List,
                            confidence_level: float = 0.95,
                            method: str = 'bootstrap_bca',
                            n_resamples: int = 9999,
                            random_state: Callable = None,
                            average: str = 'macro',
                            multi_class: str = 'raise',
                            labels: Optional[List] = None) -> Tuple[float, float]:
    # With two classes, a resample can hold only one of them, and AUC is undefined
    # there. Such resamples are left out; one of them would make the interval NaN.
    two_classes = np.ndim(y_pred) == 1 and len(np.unique(y_true)) == 2

    def auc_metric(y_true, y_pred):
        if two_classes and len(np.unique(y_true)) < 2:
            return np.float64('nan')
        return sklearn.metrics.roc_auc_score(
            y_true, y_pred, average=average, multi_class=multi_class, labels=labels)

    return bootstrap_ci(y_true=y_true,
                        y_pred=y_pred,
                        metric=auc_metric,
                        confidence_level=confidence_level,
                        n_resamples=n_resamples,
                        method=method,
                        random_state=random_state,
                        drop_undefined=two_classes)


def roc_auc_score(y_true: List,
                  y_pred: List,
                  confidence_level: float = 0.95,
                  method: str = 'delong',
                  *args, pos_label: Any = None, **kwargs) -> Tuple[float, float]:
    """ROC AUC and its confidence interval.

    A bootstrap resample that holds only one class has no AUC and is left out.
    If fewer than 90% of the resamples have one, there is no interval and a
    ``LOW_VALID_RESAMPLES`` warning is emitted; 'delong' does not resample.
    Raises a ValueError when a score in y_pred is missing.

    Parameters
    ----------
    pos_label : optional
        The positive class of binary labels in y_true, for example
        ``pos_label="yes"`` or ``pos_label=0``. The scores in y_pred are read
        as scores of this class. By default (None) the labels are used as they
        are: 0 and 1 for 'delong'.
    """
    kwargs = check_arguments(kwargs, confidence_level, strict=method in bootstrap_methods)
    # A column of shape (n, 1) is read as n labels or n scores. Scores with
    # one column per class (multi-class, bootstrap methods) stay as they are.
    y_true = flatten_column(y_true)
    y_pred = flatten_column(y_pred)
    check_same_length(y_true, y_pred)
    # A missing score has no rank, and the DeLong ranking would never end on it.
    missing = int(np.sum(pd.isnull(y_pred)))
    if missing:
        raise ValueError(
            f"y_pred must not contain missing values: {missing} of {y_pred.size} scores are missing.")
    if pos_label is not None:
        y_true = binarize_labels(y_true, y_true, pos_label)[0]
    check_method(method, ['delong'] + bootstrap_methods)

    if method == 'delong':
        auc, variance = delong_roc_variance(np.array(y_true), np.array(y_pred))
        alpha = 1 - confidence_level
        z = norm.ppf(1 - alpha / 2)
        ci = auc - z * np.sqrt(variance), auc + z * np.sqrt(variance)
        return auc, clip_unit_interval(ci)
    elif method in bootstrap_methods:
        return roc_auc_score_bootstrap(
            y_true, y_pred, confidence_level, method, *args, **kwargs)
