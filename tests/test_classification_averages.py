"""Micro and macro averages on any labels, empty classes and pos_label (INF-107)."""

import math
import warnings

import numpy as np
import pytest
import sklearn.metrics as sk

import infer_ci
from infer_ci import InferCIWarning, MetricEvaluator

EV = MetricEvaluator()
RNG = np.random.RandomState(0)

# three classes, about 79% right
BASE_TRUE = RNG.randint(0, 3, 200)
BASE_PRED = np.where(RNG.rand(200) < 0.7, BASE_TRUE, RNG.randint(0, 3, 200))

LABEL_SETS = {
    "0..2": np.array([0, 1, 2]),
    "1..3": np.array([1, 2, 3]),
    "negative": np.array([-1, 0, 1]),
    "gaps": np.array([5, 10, 20]),
    "text": np.array(["bird", "cat", "dog"]),
}
FUNCTIONS = [
    (infer_ci.f1_score, sk.f1_score),
    (infer_ci.precision_score, sk.precision_score),
    (infer_ci.recall_score, sk.recall_score),
]
FUNCTION_IDS = ["f1", "precision", "recall"]


def _labelled(name):
    labels = LABEL_SETS[name]
    return labels[BASE_TRUE], labels[BASE_PRED]


# --- any labels ---------------------------------------------------------------

@pytest.mark.parametrize("labels", LABEL_SETS)
@pytest.mark.parametrize("average", ["micro", "macro"])
@pytest.mark.parametrize("func,reference", FUNCTIONS, ids=FUNCTION_IDS)
def test_the_value_equals_scikit_learn_for_any_labels(func, reference, average, labels):
    y_true, y_pred = _labelled(labels)
    expected = reference(y_true, y_pred, average=average)
    assert func(y_true, y_pred, average=average, compute_ci=False) == pytest.approx(expected, rel=1e-12)
    value, (lower, upper) = func(y_true, y_pred, average=average)
    assert value == pytest.approx(expected, rel=1e-12)
    assert lower < value < upper


@pytest.mark.parametrize("labels", [name for name in LABEL_SETS if name != "0..2"])
@pytest.mark.parametrize("average", ["micro", "macro"])
@pytest.mark.parametrize("func,_reference", FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize("method", ["takahashi", "bootstrap_percentile"])
def test_renaming_the_labels_does_not_change_the_result(func, _reference, average, labels, method):
    options = {"n_resamples": 200, "random_state": 3} if method.startswith("bootstrap") else {}
    plain = func(BASE_TRUE, BASE_PRED, average=average, method=method, **options)
    renamed = func(*_labelled(labels), average=average, method=method, **options)
    assert renamed[0] == pytest.approx(plain[0], rel=1e-12)
    assert tuple(renamed[1]) == pytest.approx(tuple(plain[1]), rel=1e-12)


@pytest.mark.parametrize("metric", ["f1", "precision_takahashi", "recall_takahashi"])
def test_evaluate_gives_the_same_value_for_renamed_labels(metric):
    plain = EV.evaluate(BASE_TRUE, BASE_PRED, task="classification", metric=metric,
                        method="takahashi", average="macro")
    renamed = EV.evaluate(*_labelled("gaps"), task="classification", metric=metric,
                          method="takahashi", average="macro")
    assert renamed.estimate == pytest.approx(plain.estimate, rel=1e-12)
    assert renamed.ci_lower == pytest.approx(plain.ci_lower, rel=1e-12)


def test_macro_f1_has_no_small_number_in_the_denominator():
    y = np.array([0, 1, 2] * 5)
    assert infer_ci.f1_score(y, y, average="macro", compute_ci=False) == 1.0


def test_values_for_labels_from_zero_are_as_in_0_3_0():
    # computed with infer-ci 0.3.0; macro F1 differs after the 8th digit (the 1e-7)
    assert infer_ci.f1_score(BASE_TRUE, BASE_PRED, average="micro", compute_ci=False) == 0.79
    assert infer_ci.precision_score(BASE_TRUE, BASE_PRED, average="macro",
                                    compute_ci=False) == 0.7904411764705882
    assert infer_ci.recall_score(BASE_TRUE, BASE_PRED, average="macro",
                                 compute_ci=False) == 0.7950541267073525
    assert infer_ci.f1_score(BASE_TRUE, BASE_PRED, average="macro",
                             compute_ci=False) == pytest.approx(0.7906016682687641, rel=1e-8)
    _, interval = infer_ci.precision_score(BASE_TRUE, BASE_PRED, average="macro")
    assert tuple(interval) == pytest.approx((0.7341, 0.8468), abs=5e-5)


# --- a class with a zero denominator ------------------------------------------

def _never_predicted():
    y_pred = BASE_PRED.copy()
    y_pred[y_pred == 2] = 0
    return BASE_TRUE, y_pred


def test_macro_precision_counts_a_never_predicted_class_as_zero():
    y_true, y_pred = _never_predicted()
    expected = sk.precision_score(y_true, y_pred, average="macro", zero_division=0)
    with pytest.warns(InferCIWarning, match=r"EMPTY_CLASS: The precision of class\(es\) \[2\]"):
        value, (lower, upper) = infer_ci.precision_score(y_true, y_pred, average="macro")
    assert value == pytest.approx(expected, rel=1e-12)
    assert 0 < lower < value < upper < 1


def test_macro_recall_counts_a_class_missing_from_y_true_as_zero():
    y_pred, y_true = _never_predicted()          # swapped: class 2 is predicted, never true
    expected = sk.recall_score(y_true, y_pred, average="macro", zero_division=0)
    with pytest.warns(InferCIWarning, match=r"EMPTY_CLASS: The recall of class\(es\) \[2\]"):
        value, (lower, upper) = infer_ci.recall_score(y_true, y_pred, average="macro")
    assert value == pytest.approx(expected, rel=1e-12)
    assert 0 < lower < value < upper < 1


@pytest.mark.parametrize("method", ["bootstrap_percentile", "bootstrap_bca"])
def test_the_bootstrap_interval_is_a_number_with_an_empty_class(method):
    y_true, y_pred = _never_predicted()
    with pytest.warns(InferCIWarning, match="EMPTY_CLASS") as caught:
        value, (lower, upper) = infer_ci.precision_score(
            y_true, y_pred, average="macro", method=method, n_resamples=300, random_state=1)
    assert lower < value < upper
    # one warning for the call, none from the resamples
    assert len([w for w in caught if "EMPTY_CLASS" in str(w.message)]) == 1


def test_evaluate_records_the_empty_class_code():
    y_true, y_pred = _never_predicted()
    with pytest.warns(InferCIWarning, match="EMPTY_CLASS"):
        result = EV.evaluate(y_true, y_pred, task="classification", metric="precision_takahashi",
                             method="takahashi", average="macro")
    assert result.warnings == ["EMPTY_CLASS"]
    assert result.estimate == pytest.approx(
        sk.precision_score(y_true, y_pred, average="macro", zero_division=0))
    assert result.ci_lower is not None


def test_no_warning_when_every_class_is_predicted():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        infer_ci.precision_score(BASE_TRUE, BASE_PRED, average="macro")
        infer_ci.recall_score(BASE_TRUE, BASE_PRED, average="macro")
        infer_ci.precision_score(*_never_predicted(), average="micro")


def test_a_resample_that_misses_a_class_keeps_the_classes_of_the_full_data():
    # class 2 has two rows in 40: many resamples miss it
    y_true = np.array([0] * 19 + [1] * 19 + [2] * 2)
    y_pred = y_true.copy()
    y_pred[[0, 19]] = [1, 0]
    for func in (infer_ci.f1_score, infer_ci.precision_score, infer_ci.recall_score):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value, (lower, upper) = func(y_true, y_pred, average="macro",
                                         method="bootstrap_percentile", n_resamples=300,
                                         random_state=2)
        assert not math.isnan(lower) and not math.isnan(upper)
        # a resample without class 2 scores it 0: the lower bound is near 2/3
        assert lower < 0.7 < value <= upper


# --- pos_label ----------------------------------------------------------------

Y_BIN = RNG.randint(0, 2, 100)
P_BIN = np.where(RNG.rand(100) < 0.8, Y_BIN, 1 - Y_BIN)
Y_TEXT = np.array(["no", "yes"])[Y_BIN]
P_TEXT = np.array(["no", "yes"])[P_BIN]
SCORES = np.where(Y_BIN == 1, RNG.rand(100) * 0.8 + 0.2, RNG.rand(100) * 0.8)


@pytest.mark.parametrize("func,reference", FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize("y_true,y_pred,pos_label", [
    (Y_BIN, P_BIN, 0), (Y_BIN, P_BIN, 1), (Y_TEXT, P_TEXT, "yes"), (Y_TEXT, P_TEXT, "no"),
], ids=["0", "1", "yes", "no"])
def test_pos_label_chooses_the_positive_class(func, reference, y_true, y_pred, pos_label):
    expected = reference(y_true, y_pred, pos_label=pos_label)
    assert func(y_true, y_pred, pos_label=pos_label, compute_ci=False) == pytest.approx(expected)
    value, (lower, upper) = func(y_true, y_pred, pos_label=pos_label)
    assert value == pytest.approx(expected) and lower < value < upper
    value, (lower, upper) = func(y_true, y_pred, pos_label=pos_label,
                                 method="bootstrap_percentile", n_resamples=200, random_state=1)
    assert value == pytest.approx(expected) and lower < value < upper


@pytest.mark.parametrize("func,_reference", FUNCTIONS, ids=FUNCTION_IDS)
def test_pos_label_must_be_one_of_the_labels(func, _reference):
    with pytest.raises(ValueError, match="is not one of the labels"):
        func(Y_TEXT, P_TEXT, pos_label="maybe")
    with pytest.raises(ValueError, match="only for binary classification"):
        func(BASE_TRUE, BASE_PRED, pos_label=1)


def test_auc_pos_label():
    plain = sk.roc_auc_score(Y_BIN, SCORES)
    assert infer_ci.roc_auc_score(Y_BIN, SCORES)[0] == pytest.approx(plain, rel=1e-6)
    assert infer_ci.roc_auc_score(Y_BIN, SCORES, pos_label=1)[0] == pytest.approx(plain, rel=1e-6)
    assert infer_ci.roc_auc_score(Y_BIN, SCORES, pos_label=0)[0] == pytest.approx(1 - plain, rel=1e-6)
    value, (lower, upper) = infer_ci.roc_auc_score(Y_TEXT, SCORES, pos_label="yes")
    assert value == pytest.approx(plain, rel=1e-6) and lower < value < upper
    value, (lower, upper) = infer_ci.roc_auc_score(
        Y_TEXT, SCORES, pos_label="yes", method="bootstrap_percentile", n_resamples=200,
        random_state=1)
    assert value == pytest.approx(plain) and lower < value < upper
    with pytest.raises(ValueError, match="is not one of the labels"):
        infer_ci.roc_auc_score(Y_TEXT, SCORES, pos_label="maybe")


@pytest.mark.parametrize("compute_ci", [True, False])
@pytest.mark.parametrize("method", ["delong", "bootstrap_percentile"])
def test_evaluate_auc_takes_pos_label(method, compute_ci):
    plain = sk.roc_auc_score(Y_BIN, SCORES)
    options = dict(task="classification", metric="auc", method=method, compute_ci=compute_ci,
                   n_resamples=200, seed=1)
    assert EV.evaluate(Y_TEXT, SCORES, pos_label="yes", **options).estimate == pytest.approx(plain, rel=1e-6)
    assert EV.evaluate(Y_BIN, SCORES, pos_label=0, **options).estimate == pytest.approx(1 - plain, rel=1e-6)


def test_a_warning_turned_into_an_error_is_raised_as_before():
    y = np.array([1] * 25 + [0] * 25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="Error computing accuracy with method bootstrap_bca"):
            EV.evaluate(y, y, task="classification", metric="accuracy", n_resamples=200, seed=1)


# --- binary F1 needs 0/1 labels or pos_label (INF-107) --------------------------

ISSUE_TRUE = np.array([1, 1, 1, -1, -1, -1, 1, -1] * 5)
ISSUE_PRED = np.array([1, 1, -1, -1, -1, 1, 1, -1] * 5)


@pytest.mark.parametrize("y_true,y_pred", [
    (ISSUE_TRUE, ISSUE_PRED),
    (ISSUE_TRUE + 2, ISSUE_PRED + 2),                                   # labels 1 and 3
    (np.where(ISSUE_TRUE > 0, "b", "a"), np.where(ISSUE_PRED > 0, "b", "a")),
], ids=["-1/1", "1/3", "text"])
@pytest.mark.parametrize("method", ["takahashi", "bootstrap_percentile"])
def test_binary_f1_without_pos_label_raises_for_labels_other_than_0_and_1(y_true, y_pred, method):
    with pytest.raises(ValueError, match="or pass pos_label"):
        infer_ci.f1_score(y_true, y_pred, average="binary", method=method, n_resamples=50)
    with pytest.raises((ValueError, RuntimeError), match="or pass pos_label"):
        EV.evaluate(y_true, y_pred, task="classification", metric="f1", average="binary",
                    method=method, n_resamples=50)


def test_the_case_of_inf_107():
    for options in ({}, {"average": "micro"}, {"average": "macro"}, {"pos_label": 1},
                    {"average": "binary", "pos_label": 1}):
        assert infer_ci.f1_score(ISSUE_TRUE, ISSUE_PRED, compute_ci=False, **options) == pytest.approx(0.75)
        assert EV.evaluate(ISSUE_TRUE, ISSUE_PRED, task="classification", metric="f1",
                           method="takahashi", **options).estimate == pytest.approx(0.75)


def test_binary_f1_with_0_1_labels_is_unchanged():
    assert infer_ci.f1_score(Y_BIN, P_BIN, average="binary", compute_ci=False) == pytest.approx(
        sk.f1_score(Y_BIN, P_BIN))
    assert infer_ci.f1_score(Y_BIN == 1, P_BIN == 1, compute_ci=False) == pytest.approx(
        sk.f1_score(Y_BIN, P_BIN))
