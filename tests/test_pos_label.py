"""Tests for pos_label in the binary metrics and the zero-denominator deprecation."""

import numpy as np
import pytest

from infer_ci.utils import binarize_labels


# --- binarize_labels -------------------------------------------------------

def test_binarize_string_labels():
    y_true, y_pred = binarize_labels(["yes", "no", "yes"], ["yes", "yes", "no"], pos_label="yes")
    assert y_true.tolist() == [1, 0, 1]
    assert y_pred.tolist() == [1, 1, 0]


def test_binarize_pos_label_zero_flips_the_classes():
    y_true, y_pred = binarize_labels([0, 1, 1], [1, 0, 1], pos_label=0)
    assert y_true.tolist() == [1, 0, 0]
    assert y_pred.tolist() == [0, 1, 0]


def test_binarize_default_keeps_0_1_labels():
    y_true, y_pred = binarize_labels([0, 1, 1, 0], [0, 1, 0, 0])
    assert y_true.tolist() == [0, 1, 1, 0]
    assert y_pred.tolist() == [0, 1, 0, 0]
    assert binarize_labels([True, False], [True, True])[0].tolist() == [1, 0]


@pytest.mark.parametrize("labels", [[1, 2, 2], ["yes", "no", "yes"]])
def test_binarize_default_rejects_other_labels(labels):
    # Without pos_label, two labels such as {1, 2} are not treated as binary by accident.
    with pytest.raises(ValueError, match="binary values"):
        binarize_labels(labels, labels)


def test_binarize_explicit_pos_label_accepts_1_2():
    assert binarize_labels([1, 2, 2], [1, 1, 2], pos_label=2)[0].tolist() == [0, 1, 1]


def test_binarize_single_label():
    assert binarize_labels([0, 0], [0, 0])[0].tolist() == [0, 0]
    assert binarize_labels([2, 2], [2, 2], pos_label=1)[0].tolist() == [0, 0]
    assert binarize_labels(["a", "a"], ["a", "a"], pos_label="a")[1].tolist() == [1, 1]


def test_binarize_rejects_more_than_two_labels():
    with pytest.raises(ValueError, match="only for binary classification"):
        binarize_labels([0, 1, 2], [0, 1, 2], pos_label=1)


def test_binarize_rejects_pos_label_not_in_two_labels():
    with pytest.raises(ValueError, match=r"pos_label='c' is not one of the labels \['a', 'b'\]"):
        binarize_labels(["a", "b"], ["a", "b"], pos_label="c")


# --- pos_label in the binary metric functions -------------------------------

from infer_ci import ppv_score, npv_score, tpr_score, fpr_score, tnr_score  # noqa: E402
from infer_ci.binary_metrics import jaccard_score  # noqa: E402

BINARY_FUNCS = [ppv_score, npv_score, tpr_score, fpr_score, tnr_score, jaccard_score]
Y_TRUE = [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]
Y_PRED = [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1]
NAMES = {0: "no", 1: "yes"}


def _as_strings(labels):
    return [NAMES[label] for label in labels]


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_string_labels_match_0_1_labels(func):
    expected = func(Y_TRUE, Y_PRED)
    got = func(_as_strings(Y_TRUE), _as_strings(Y_PRED), pos_label="yes")
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_pos_label_zero_matches_flipped_labels(func):
    flip = lambda labels: [1 - label for label in labels]  # noqa: E731
    expected = func(flip(Y_TRUE), flip(Y_PRED))
    got = func(Y_TRUE, Y_PRED, pos_label=0)
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_explicit_pos_label_1_is_the_default(func):
    assert func(Y_TRUE, Y_PRED, pos_label=1) == func(Y_TRUE, Y_PRED)


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_string_labels_with_bootstrap(func):
    kwargs = {"method": "bootstrap_percentile", "n_resamples": 200, "random_state": 0}
    expected = func(Y_TRUE, Y_PRED, **kwargs)
    got = func(_as_strings(Y_TRUE), _as_strings(Y_PRED), pos_label="yes", **kwargs)
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_string_labels_without_pos_label_raise(func):
    # Before pos_label, ppv_score gave a misleading "TP + FP is 0" error here.
    with pytest.raises(ValueError, match="pass pos_label"):
        func(_as_strings(Y_TRUE), _as_strings(Y_PRED))


@pytest.mark.parametrize("func", BINARY_FUNCS, ids=lambda f: f.__name__)
def test_pos_label_not_in_labels_raises(func):
    with pytest.raises(ValueError, match="is not one of the labels"):
        func(_as_strings(Y_TRUE), _as_strings(Y_PRED), pos_label="maybe")


# --- pos_label in MetricEvaluator.evaluate() ---------------------------------

from infer_ci import MetricEvaluator  # noqa: E402

EVALUATOR = MetricEvaluator()


@pytest.mark.parametrize("metric", ["precision", "recall", "specificity", "npv", "fpr", "jaccard",
                                    "f1", "precision_takahashi", "recall_takahashi", "accuracy"])
def test_evaluate_string_labels_match_0_1_labels(metric):
    expected = EVALUATOR.evaluate(y_true=Y_TRUE, y_pred=Y_PRED, task="classification",
                                  metric=metric, method="wilson")
    got = EVALUATOR.evaluate(y_true=_as_strings(Y_TRUE), y_pred=_as_strings(Y_PRED),
                             task="classification", metric=metric, method="wilson", pos_label="yes")
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])


@pytest.mark.parametrize("metric", ["precision", "recall", "f1"])
def test_evaluate_pos_label_zero(metric):
    flip = lambda labels: [1 - label for label in labels]  # noqa: E731
    expected = EVALUATOR.evaluate(y_true=flip(Y_TRUE), y_pred=flip(Y_PRED), task="classification",
                                  metric=metric, method="bootstrap_percentile", n_resamples=200, random_state=0)
    got = EVALUATOR.evaluate(y_true=Y_TRUE, y_pred=Y_PRED, task="classification", metric=metric,
                             method="bootstrap_percentile", n_resamples=200, random_state=0, pos_label=0)
    assert got[0] == pytest.approx(expected[0])
    assert got[1] == pytest.approx(expected[1])


def test_evaluate_without_pos_label_is_unchanged_for_multiclass_f1():
    y = [0, 1, 2, 2, 1, 0]
    p = [0, 2, 2, 1, 1, 0]
    assert EVALUATOR.evaluate(y_true=y, y_pred=p, task="classification", metric="f1",
                              method="wilson")[0] == pytest.approx(4 / 6)


def test_evaluate_pos_label_errors():
    with pytest.raises((ValueError, RuntimeError), match="is not one of the labels"):
        EVALUATOR.evaluate(y_true=_as_strings(Y_TRUE), y_pred=_as_strings(Y_PRED),
                           task="classification", metric="precision", method="wilson", pos_label="maybe")
    with pytest.raises(ValueError, match="not supported for metric 'auc'"):
        EVALUATOR.evaluate(y_true=Y_TRUE, y_pred=Y_PRED, task="classification", metric="auc", pos_label=1)
    with pytest.raises(ValueError, match="only used for classification"):
        EVALUATOR.evaluate(y_true=[1.0, 2.0], y_pred=[1.5, 2.5], task="regression", metric="mae",
                           method="jackknife", pos_label=1)


# --- zero denominators: deprecated 0.0 return -------------------------------

import math  # noqa: E402
import warnings  # noqa: E402

ZERO_DENOMINATOR_CASES = [
    # (function, metric name for evaluate, y_true, y_pred): the denominator is 0
    (npv_score, "npv", [0, 1, 1], [1, 1, 1]),          # TN + FN = 0: no negative predictions
    (fpr_score, "fpr", [1, 1, 1], [1, 0, 1]),          # FP + TN = 0: no negative labels
    (tnr_score, "specificity", [1, 1, 1], [1, 0, 1]),  # TN + FP = 0: no negative labels
]


@pytest.mark.parametrize("func,metric,y_true,y_pred", ZERO_DENOMINATOR_CASES,
                         ids=[case[0].__name__ for case in ZERO_DENOMINATOR_CASES])
def test_zero_denominator_warns_and_still_returns_zero(func, metric, y_true, y_pred):
    with pytest.warns(DeprecationWarning, match="ZERO_DENOMINATOR"):
        value, (lower, upper) = func(y_true, y_pred)
    assert value == 0.0
    assert math.isnan(lower) and math.isnan(upper)


@pytest.mark.parametrize("func,metric,y_true,y_pred", ZERO_DENOMINATOR_CASES,
                         ids=[case[0].__name__ for case in ZERO_DENOMINATOR_CASES])
def test_zero_denominator_warns_through_evaluate(func, metric, y_true, y_pred):
    with pytest.warns(DeprecationWarning, match="next minor release"):
        EVALUATOR.evaluate(y_true=y_true, y_pred=y_pred, task="classification", metric=metric, method="wilson")


def test_zero_denominator_warns_with_string_labels():
    with pytest.warns(DeprecationWarning, match="TN \\+ FN is 0"):
        npv_score(["yes", "no"], ["yes", "yes"], pos_label="yes")


@pytest.mark.parametrize("func", [npv_score, fpr_score, tnr_score], ids=lambda f: f.__name__)
def test_no_deprecation_warning_when_denominator_is_not_zero(func):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        func(Y_TRUE, Y_PRED)
