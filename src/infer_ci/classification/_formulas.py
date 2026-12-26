"""The classification formulas, written once.

Every classification value in the library comes from this module: the metric
functions, the report table, ``binary_metric_ci()``, ``groups=`` in
``evaluate()`` and ``compare_models()``.
"""

from typing import Callable, Dict, List, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix

from .._validation import check_binary


#: Binary metrics from the four confusion counts: name -> (numerator, denominator).
#: This table is the one definition of these metrics in the library.
BINARY_FORMULAS: Dict[str, Callable] = {
    "accuracy": lambda tp, fp, fn, tn: (tp + tn, tp + fp + fn + tn),
    "precision": lambda tp, fp, fn, tn: (tp, tp + fp),
    "recall": lambda tp, fp, fn, tn: (tp, tp + fn),
    "f1": lambda tp, fp, fn, tn: (2 * tp, 2 * tp + fp + fn),
    "specificity": lambda tp, fp, fn, tn: (tn, tn + fp),
    "npv": lambda tp, fp, fn, tn: (tn, tn + fn),
    "fpr": lambda tp, fp, fn, tn: (fp, fp + tn),
    "jaccard": lambda tp, fp, fn, tn: (tp, tp + fp + fn),
}


#: Binary metrics computable from confusion counts (tp, fp, fn, tn).
BINARY_METRICS = ("accuracy", "precision", "recall", "f1",
                  "specificity", "npv", "fpr", "jaccard")


assert BINARY_METRICS == tuple(BINARY_FORMULAS)


#: Metrics that are a share of events (successes out of events), so that a
#: proportion interval such as Wilson applies. F1 is not one.
PROPORTIONS = {name: formula for name, formula in BINARY_FORMULAS.items() if name != "f1"}


def get_positive_negative_counts(y_true: List,
                                 y_pred: List):
    """ Return the False positives, false negatives, true positives, true negatives.
        Taken from
        https://stackoverflow.com/questions/31324218/scikit-learn-how-to-obtain-true-positive-true-negative-false-positive-and-fal
        answered by lucidv01d
    """

    max_category = max(np.max(y_true), np.max(y_pred))
    # There are always at least two categories:
    if max_category == 0:
        max_category = 1

    cm = np.array(confusion_matrix(y_true, y_pred,
                  labels=np.arange(0, 1 + max_category)))
    FP = cm.sum(axis=0) - np.diag(cm)
    FN = cm.sum(axis=1) - np.diag(cm)
    TP = np.diag(cm)
    TN = cm.sum() - (FP + FN + TP)
    return FP, FN, TP, TN, cm


def confusion_indicators(y_true, y_pred, pos_label=1) -> np.ndarray:
    """``(n, 4)`` float indicator matrix with columns tp, fp, fn, tn."""
    t, p = check_binary(y_true, y_pred, pos_label)
    return np.column_stack([t & p, ~t & p, t & ~p, ~t & ~p]).astype(np.float64)


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def binary_metrics_from_counts(counts: np.ndarray, metrics: Sequence[str]) -> np.ndarray:
    """Binary metrics from ``(b, 4)`` weighted counts (tp, fp, fn, tn); NaN where undefined."""
    tp, fp, fn, tn = (counts[:, i] for i in range(4))
    unknown = [m for m in metrics if m not in BINARY_FORMULAS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; choose from {list(BINARY_METRICS)}")
    return np.column_stack([_ratio(*BINARY_FORMULAS[m](tp, fp, fn, tn)) for m in metrics])


def binary_value(metric: str, tp, fp, fn, tn):
    """One binary metric from four counts, with 0.0 when its denominator is 0.

    The division is exact: 25 of 25 is 1.0.

    The zero rule is for bootstrap resamples of the metric functions. A
    resample can lose every row that the denominator counts (for example every
    positive prediction, for precision); it then scores 0.0, as it did up to
    0.3.0. A NaN there would make SciPy return a NaN interval for data that has
    a usable one.

    On the full data a zero denominator is handled before this is reached:
    ppv_score, tpr_score, f1_score and jaccard_score raise a ValueError;
    npv_score, fpr_score and tnr_score warn and return 0.0.
    """
    numerator, denominator = BINARY_FORMULAS[metric](tp, fp, fn, tn)
    if denominator == 0:
        return np.float64(0.0)
    return numerator / denominator


def micro_value(TP, n_rows):
    """Micro precision, recall and F1 of single-label data: the correct rows over all rows."""
    return TP.sum() / n_rows


def macro_rates(y_true, y_pred, axis: int):
    """Macro precision (``axis=0``) or macro recall (``axis=1``).

    Returns the macro value, the per-class rates, the column or row sums of
    the confusion matrix as proportions, and that matrix.
    """
    p = confusion_matrix(y_true, y_pred)
    p = p / p.sum()
    totals = p.sum(axis=axis)
    per_class = np.diag(p / totals)
    return per_class.sum() / len(p), per_class, totals, p


def macro_f1(FP, FN, TP):
    """Macro F1 and the per-class F1 values it averages."""
    f1i = 2 * TP / (TP + FP + TP + FN + 1e-7)
    return f1i.mean(), f1i
