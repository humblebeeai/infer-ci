"""ROC AUC."""

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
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
    return bootstrap_ci(y_true=y_true,
                        y_pred=y_pred,
                        metric=lambda y1, y2: sklearn.metrics.roc_auc_score(y1, y2, 
                        average=average, multi_class=multi_class, labels=labels),
                        confidence_level=confidence_level,
                        n_resamples=n_resamples,
                        method=method,
                        random_state=random_state)


def roc_auc_score(y_true: List,
                  y_pred: List,
                  confidence_level: float = 0.95,
                  method: str = 'delong',
                  *args, pos_label: Any = None, **kwargs) -> Tuple[float, float]:
    """ROC AUC and its confidence interval.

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
