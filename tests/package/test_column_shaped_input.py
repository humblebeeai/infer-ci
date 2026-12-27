"""Labels given as one column, shape (n, 1), are read as n labels."""

import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import MetricEvaluator
from infer_ci._validation import binarize_labels, flatten_column, one_dimensional

EV = MetricEvaluator()

RNG = np.random.default_rng(0)
Y = RNG.integers(0, 2, 60)
P = np.where(RNG.random(60) < 0.8, Y, 1 - Y)
SCORES = np.clip(Y * 0.4 + RNG.random(60) * 0.6, 0, 1)

BINARY = ["accuracy_score", "f1_score", "precision_score", "recall_score", "ppv_score",
          "tpr_score", "npv_score", "fpr_score", "tnr_score", "jaccard_score"]
EVALUATE = ["accuracy", "f1", "precision", "recall", "specificity", "npv", "fpr", "jaccard"]


def column(values):
    return np.asarray(values).reshape(-1, 1)


def as_tuple(result):
    value, (lower, upper) = result
    return float(value), float(lower), float(upper)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


# --- the shared check ---------------------------------------------------------

def test_a_column_is_flattened():
    assert flatten_column([[1], [0], [1]]).tolist() == [1, 0, 1]
    assert one_dimensional([[1], [0], [1]], "y_true").tolist() == [1, 0, 1]
    assert one_dimensional([1, 0, 1], "y_true").tolist() == [1, 0, 1]
    assert flatten_column(np.zeros((0, 1))).shape == (0,)


def test_other_shapes_are_left_alone_by_flatten_column():
    assert flatten_column(np.zeros((4, 2))).shape == (4, 2)
    assert flatten_column(np.zeros((1, 4))).shape == (1, 4)       # one row is not a column


@pytest.mark.parametrize("shape", [(6, 2), (1, 6), (6, 1, 1)])
def test_more_than_one_column_raises_a_clear_error(shape):
    with pytest.raises(ValueError, match="y_true must be one-dimensional or a single column, "
                                         "got shape"):
        one_dimensional(np.zeros(shape, dtype=int), "y_true")


def test_binarize_labels_returns_flat_arrays():
    y_true, y_pred = binarize_labels(column(Y), column(P))
    assert y_true.shape == y_pred.shape == (60,)
    y_true, y_pred = binarize_labels(column(["yes", "no"]), ["no", "no"], pos_label="yes")
    assert y_true.tolist() == [1, 0] and y_pred.tolist() == [0, 0]


# --- every binary metric ------------------------------------------------------

@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("true_is_column,pred_is_column",
                         [(True, True), (True, False), (False, True)])
def test_a_column_gives_the_same_result_as_a_flat_array(name, true_is_column, pred_is_column):
    func = getattr(infer_ci, name)
    y_true = column(Y) if true_is_column else Y
    y_pred = column(P) if pred_is_column else P
    assert as_tuple(func(y_true, y_pred)) == as_tuple(func(Y, P))
    assert func(y_true, y_pred, compute_ci=False) == func(Y, P, compute_ci=False)


@pytest.mark.parametrize("name", BINARY)
def test_a_column_gives_the_same_bootstrap_interval(name):
    func = getattr(infer_ci, name)
    options = dict(method="bootstrap_percentile", n_resamples=100, random_state=1)
    assert as_tuple(func(column(Y), column(P), **options)) == as_tuple(func(Y, P, **options))


@pytest.mark.parametrize("name", ["f1_score", "precision_score", "recall_score"])
@pytest.mark.parametrize("average", ["macro", "micro"])
def test_a_column_gives_the_same_average(name, average):
    func = getattr(infer_ci, name)
    assert as_tuple(func(column(Y), column(P), average=average)) == as_tuple(
        func(Y, P, average=average))


@pytest.mark.parametrize("name", ["f1_score", "precision_score", "recall_score"])
def test_a_column_works_with_pos_label(name):
    func = getattr(infer_ci, name)
    assert as_tuple(func(column(Y), column(P), pos_label=0)) == as_tuple(func(Y, P, pos_label=0))


@pytest.mark.parametrize("metric", EVALUATE)
@pytest.mark.parametrize("method", ["wilson", "bootstrap_percentile"])
def test_evaluate_gives_the_same_result_for_a_column(metric, method):
    options = dict(task="classification", metric=metric, method=method, n_resamples=100, seed=1)
    assert tuple(EV.evaluate(column(Y), column(P), **options)) == tuple(
        EV.evaluate(Y, P, **options))
    assert EV.evaluate(column(Y), column(P), task="classification", metric=metric,
                       compute_ci=False).estimate == EV.evaluate(
        Y, P, task="classification", metric=metric, compute_ci=False).estimate


def test_binary_f1_on_a_column_is_the_0_3_0_value():
    # Binary F1 accepted a column in 0.3.0; the label check must not break it.
    value, _ = infer_ci.f1_score(column(Y), column(P))
    assert value == pytest.approx(0.8405797101449276, rel=1e-12)


def test_the_grouped_function_accepts_a_column():
    assert tuple(infer_ci.binary_metric_ci(column(Y), column(P), "recall")) == tuple(
        infer_ci.binary_metric_ci(Y, P, "recall"))


# --- accuracy -----------------------------------------------------------------

def test_accuracy_of_a_column_and_a_flat_array_is_not_broadcast():
    # Up to 0.3.0 numpy compared every row with every row here: 30.67, no interval.
    value, (lower, upper) = infer_ci.accuracy_score(column(Y), P)
    assert value == np.mean(Y == P)
    assert 0 <= lower <= value <= upper <= 1


def test_accuracy_with_more_than_one_column_raises():
    two = np.column_stack([Y, Y])
    with pytest.raises(ValueError, match="single column"):
        infer_ci.accuracy_score(two, two)


def test_accuracy_keeps_any_labels_in_a_column():
    labels = np.array(["a", "b", "c", "a"])
    assert infer_ci.accuracy_score(column(labels), labels, compute_ci=False) == 1.0


# --- ROC AUC ------------------------------------------------------------------

@pytest.mark.parametrize("true_is_column,pred_is_column",
                         [(True, True), (True, False), (False, True)])
def test_auc_accepts_a_column(true_is_column, pred_is_column):
    y_true = column(Y) if true_is_column else Y
    scores = column(SCORES) if pred_is_column else SCORES
    assert as_tuple(infer_ci.roc_auc_score(y_true, scores)) == as_tuple(
        infer_ci.roc_auc_score(Y, SCORES))
    assert tuple(EV.evaluate(y_true, scores, task="classification", metric="auc",
                             method="delong")) == tuple(
        EV.evaluate(Y, SCORES, task="classification", metric="auc", method="delong"))


def test_auc_keeps_multi_class_scores_with_one_column_per_class():
    rng = np.random.default_rng(1)
    y_true = np.arange(90) % 3
    scores = rng.random((90, 3)) + np.eye(3)[y_true]
    scores = scores / scores.sum(axis=1, keepdims=True)
    value, (lower, upper) = infer_ci.roc_auc_score(
        column(y_true), scores, method="bootstrap_percentile", n_resamples=50,
        random_state=1, multi_class="ovr")
    assert lower <= value <= upper
