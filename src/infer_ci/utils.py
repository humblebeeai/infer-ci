import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Any, List, Callable, Tuple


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


def binarize_labels(y_true: List, y_pred: List, pos_label: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """Map binary labels to 0/1, with ``pos_label`` as 1.

    With ``pos_label=None`` (the default), the labels must be 0 and 1 and class 1
    is positive, as before. Other labels, such as strings or ``{1, 2}``, need an
    explicit ``pos_label``, so that two labels are never treated as binary by
    accident.

    With an explicit ``pos_label``, labels can be numbers, strings or booleans.
    At most two distinct labels may appear across ``y_true`` and ``y_pred``. When
    two labels appear, ``pos_label`` must be one of them; when only one label
    appears, it is positive if it equals ``pos_label`` and negative otherwise.

    Raises
    ------
    ValueError
        If ``pos_label`` is None and a label is not 0 or 1, if more than two
        labels appear, or if two labels appear and neither is ``pos_label``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = set(y_true.tolist()) | set(y_pred.tolist())
    if pos_label is None:
        if len(labels) > 2:
            raise ValueError(
                f"Labels must be binary values, but there are {len(labels)} classes: "
                f"{_sorted_labels(labels)}.")
        if not labels <= {0, 1}:
            raise ValueError(
                "Labels must be binary values (0 or 1), or pass pos_label to choose the positive "
                f"class; the labels are {_sorted_labels(labels)}.")
        return y_true.astype(int), y_pred.astype(int)
    if len(labels) > 2:
        raise ValueError(
            f"This metric is supported only for binary classification, but the labels are {_sorted_labels(labels)}.")
    if len(labels) == 2 and pos_label not in labels:
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels {_sorted_labels(labels)}.")
    if y_true.size == 0 or y_pred.size == 0:
        return y_true.astype(int), y_pred.astype(int)
    to_binary = np.vectorize(lambda label: int(label == pos_label), otypes=[int])
    return to_binary(y_true), to_binary(y_pred)


def _sorted_labels(labels) -> list:
    """Labels in a stable order for error messages (mixed types sort by repr)."""
    try:
        return sorted(labels)
    except TypeError:
        return sorted(labels, key=repr)


def _clip_unit_interval(ci):
    """Clip a confidence interval to [0, 1].

    Normal-approximation (Wald / delta-method) intervals are symmetric around the
    estimate, so for metrics bounded in [0, 1] (precision, recall, F1, AUC) they can
    cross the boundary when the estimate is close to 0 or 1 and the sample is small.
    """
    lower, upper = ci
    return np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)
