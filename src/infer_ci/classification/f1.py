"""F1 score with binary, micro or macro averaging."""

import warnings
from functools import partial
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import confusion_matrix

from ..intervals import takahashi
from ..intervals.bootstrap import bootstrap_ci, bootstrap_methods
from .._validation import binarize_labels, check_arguments
from ._formulas import binary_value, class_labels, get_positive_negative_counts, macro_f1
from ._shared import default_average
from .precision import precision_score_bootstrap, precision_score_takahashi


_BINARY_F1_UNDEFINED = ("TP + FP + FN is 0. Cannot compute the binary F1 score "
                        "when there are no positive labels or positive predictions.")


def _check_binary_f1_defined(cm) -> None:
    """Raise a ValueError when TP + FP + FN is 0 in a 2x2 confusion matrix."""
    if cm[0][1] + cm[1][0] + cm[1][1] == 0:
        raise ValueError(_BINARY_F1_UNDEFINED)


def _binary_f1_resample(y_true, y_pred) -> float:
    """Binary F1 of one bootstrap resample.

    With few positives, some resamples contain no positive labels and no
    positive predictions. F1 is not defined there, but one such resample must
    not stop the whole bootstrap, and scipy cannot skip NaN resamples. Score
    them 0.0, the scikit-learn default (zero_division=0) and the value the
    precision and recall resamples already give. The full data is checked
    before bootstrapping, so this only affects resamples.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return binary_value('f1', tp, fp, fn, 0)


def binary_f1_score_takahashi(y_true: List[int],
                              y_pred: List[int],
                              confidence_level: float = 0.95,
                              compute_ci=True) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the binary f1 and it's confidence interval in the spirit of the takahashi paper.
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/#APP1
    The paper covers macro/micro F1, however does not cover the binary case.
    The paper uses this technique for deriving the variances of different metrics:
    1. Assuming the confusion matrix p distribution is a multinomial distribution,
    2. Use the delta method to compute the variance of
    the F1 score for the binary case :
    n * variance(f1) = derivative(p)T * [diag(p) - ppT] * derivative(p)

    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    compute_ci : bool, optional
        If tue, the confidence level will be computed as well, otherwise only the metric.
        By default True

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric, and (optionally) the confidence interval low, high tuple.
    """
    # labels=[0, 1] keeps a 2x2 matrix when only one class is present (#69).
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _check_binary_f1_defined(cm)
    f1 = binary_value('f1', cm[1][1], cm[0][1], cm[1][0], cm[0][0])
    if compute_ci:
        return f1, takahashi.binary_f1_interval(f1, cm / cm.sum(), len(y_true), confidence_level)
    return f1


def macro_f1_score_takahashi(y_true: List[int],
                             y_pred: List[int],
                             confidence_level: float = 0.95,
                             compute_ci=True,
                             labels: Optional[Sequence] = None) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the Macro F1 score using the Takahashi method:
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/#APP1

    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence interval level, by default 0.95
    compute_ci : bool, optional
        If tue, the confidence level will be computed as well, otherwise only the metric.
        By default True
    labels : optional
        The classes. By default the labels that appear in y_true or y_pred.
        The bootstrap passes the labels of the full data, so that every
        resample is averaged over the same classes.

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The metric, and (optionally) the confidence interval low, high tuple.
    """
    if labels is None:
        labels = class_labels(y_true, y_pred)
    FP, FN, TP, TN, CM = get_positive_negative_counts(y_true, y_pred, labels)
    f1, f1i = macro_f1(FP, FN, TP)
    if compute_ci:
        return f1, takahashi.macro_f1_interval(
            f1, f1i, FP, FN, TP, CM, len(y_true), confidence_level)
    return f1


def binary_f1_score_bootstrap(y_true: List[int],
                              y_pred: List[int],
                              confidence_level: float = 0.95,
                              method: str = 'bootstrap_bca',
                              n_resamples: int = 9999,
                              random_state: Optional[np.random.RandomState] = None) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the binary f1 score with bootstrapping.
    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence level, by default 0.95
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'
    n_resamples : int, optional
        The number of bootstrap resamples, by default 9999
    random_state : Optional[np.random.RandomState], optional
        The random state for reproducability, by default None

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The binary F1 score, and (optionally) the confidence interval low, high tuple.
    """

    # Check the full data once; single resamples use _binary_f1_resample.
    _check_binary_f1_defined(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    return bootstrap_ci(y_true=y_true,
                        y_pred=y_pred,
                        metric=_binary_f1_resample,
                        confidence_level=confidence_level,
                        n_resamples=n_resamples,
                        method=method,
                        random_state=random_state)


def macro_f1_score_bootstrap(y_true: List[int],
                             y_pred: List[int],
                             confidence_level: float = 0.95,
                             method: str = 'bootstrap_bca',
                             n_resamples: int = 9999,
                             random_state: Optional[np.random.RandomState] = None) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the macro f1 score with bootstrapping.
    Parameters
    ----------
    y_true : List[int]
        The ground truth labels.
    y_pred : List[int]
        The predicted categories.
    confidence_level : float, optional
        The confidence level, by default 0.95
    method : str, optional
        The bootstrap method, by default 'bootstrap_bca'
    n_resamples : int, optional
        The number of bootstrap resamples, by default 9999
    random_state : Optional[np.random.RandomState], optional
        The random state for reproducability, by default None

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The F1 macro score, and (optionally) the confidence interval low, high tuple.
    """

    f1_score_no_ci = partial(macro_f1_score_takahashi, compute_ci=False,
                             labels=class_labels(y_true, y_pred))
    return bootstrap_ci(y_true=y_true,
                        y_pred=y_pred,
                        metric=f1_score_no_ci,
                        confidence_level=confidence_level,
                        n_resamples=n_resamples,
                        method=method,
                        random_state=random_state)


def f1_score(y_true: List[int],
             y_pred: List[int],
             confidence_level: float = 0.95,
             average: Optional[str] = None,
             method: str = 'takahashi',
             compute_ci: bool = True,
             pos_label: Any = None,
             **kwargs) -> Union[float, Tuple[float, Tuple[float, float]]]:
    """Compute the F1 score and optionally the confidence interval.
    For non bootstrapping methods, the micro and macro F1 averaging modes, this following the method described in the paper:
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/
    For the binary F1 averaging mode, the confidence interval is computed using a derivation made by us in the spirit of the paper above,
    using the delta method and the derivatives of F1 score with respect to the 2x2 confusion matrix parameters.

    Parameters
    ----------
    y_true : List[int]
        _description_
    y_pred : List[int]
        _description_
    confidence_level : float, optional
        _description_, by default 0.95
    average : str, optional
        The averaging method: 'binary', 'micro' or 'macro'. By default None:
        'binary' (the F1 of class 1) when y_true and y_pred contain only 0 and 1,
        and 'micro' otherwise. For 0/1 labels, micro F1 equals accuracy.
        Labels such as {1, 2} or the strings '0' and '1' use 'micro'.
        With average='binary', a ValueError is raised when TP + FP + FN is 0
        (no positive labels and no positive predictions).
        With average='binary', labels other than 0 and 1 raise a ValueError
        unless pos_label is given.
    method : str, optional
        The method for the confidence interval, by default 'takahashi'.
        A bootstrap method ('bootstrap_bca', 'bootstrap_percentile',
        'bootstrap_basic') uses bootstrap. With average='binary', any other
        method uses the delta method, and a method other than 'takahashi'
        is ignored with a warning.
    compute_ci : bool, optional
        _description_, by default True
    pos_label : optional
        The positive class of binary labels, for example ``pos_label="yes"`` or
        ``pos_label=0``. The labels are mapped to 0 and 1 first, so the default
        average is then 'binary'. By default (None) only the labels 0 and 1
        are read as binary, with class 1 positive.

    Returns
    -------
    Union[float, Tuple[float, Tuple[float, float]]]
        The F1 score, and (optionally) the confidence interval low, high tuple.
    """

    kwargs = check_arguments(kwargs, confidence_level)
    if pos_label is not None:
        y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
    average = default_average(y_true, y_pred, average)
    if average not in ('micro', 'macro', 'binary'):
        raise ValueError(f"average={average!r} is not supported. Available: binary, micro, macro")
    if average == 'binary' and pos_label is None:
        # Labels other than 0 and 1 need pos_label, as for precision and recall.
        y_true, y_pred = binarize_labels(y_true, y_pred)

    if method in bootstrap_methods:
        # Filter out parameters that bootstrap functions don't accept
        bootstrap_kwargs = {k: v for k, v in kwargs.items() if k in ['n_resamples', 'random_state']}
        
        if average == 'binary':
            return binary_f1_score_bootstrap(
                y_true=y_true,
                y_pred=y_pred,
                confidence_level=confidence_level,
                method=method,
                **bootstrap_kwargs)
        elif average == 'macro':
            return macro_f1_score_bootstrap(
                y_true=y_true,
                y_pred=y_pred,
                confidence_level=confidence_level,
                method=method,
                **bootstrap_kwargs)
        elif average == 'micro':
            # micro precision, recall and f1 are all the same
            return precision_score_bootstrap(
                y_true=y_true, y_pred=y_pred, confidence_level=confidence_level, average=average, method=method, **bootstrap_kwargs)
        else:
            raise NotImplementedError(
                f'average method {average} not supported')
    else:
        if average == 'binary':
            if method != 'takahashi':
                warnings.warn(
                    f"method='{method}' is ignored for binary F1: the confidence "
                    "interval uses the delta method. Choose a bootstrap method "
                    "(for example 'bootstrap_bca') to use bootstrap instead.",
                    UserWarning, stacklevel=2)
            return binary_f1_score_takahashi(y_true=y_true,
                                             y_pred=y_pred,
                                             confidence_level=confidence_level,
                                             compute_ci=compute_ci)
        elif average == 'macro':
            return macro_f1_score_takahashi(
                y_true=y_true,
                y_pred=y_pred,
                confidence_level=confidence_level,
                compute_ci=compute_ci)
        elif average == 'micro':
            # micro precision, recall and f1 are all the same
            return precision_score_takahashi(
                y_true=y_true,
                y_pred=y_pred,
                confidence_level=confidence_level,
                average=average,
                compute_ci=compute_ci)
        else:
            raise NotImplementedError(
                f'average method {average} not supported')
