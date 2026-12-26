"""groups= in evaluate(): person-level intervals through the one entry point (INF-114)."""

import json
import math
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import (
    CIResult, InferCIWarning, MetricEvaluator, binary_metric_ci, continuous_stat_ci,
    evaluate_metric)
from infer_ci.evaluator import GROUPS_CLASSIFICATION_METRICS, GROUPS_REGRESSION_STATISTICS

RNG = np.random.default_rng(23)
N, PEOPLE = 240, 24
GROUPS = RNG.integers(0, PEOPLE, N)
Y_BIN = RNG.integers(0, 2, N)
P_BIN = np.where(RNG.random(N) < 0.8, Y_BIN, 1 - Y_BIN)
Y_REG = RNG.normal(10, 2, N)
P_REG = Y_REG + RNG.normal(0.3, 1, N)
N_GROUPS = len(np.unique(GROUPS))

EV = MetricEvaluator()
BOOT = dict(n_resamples=300, seed=5)
NOT_WITH_GROUPS_CLASSIFICATION = sorted(set(EV.classification_metrics) - set(GROUPS_CLASSIFICATION_METRICS))
NOT_WITH_GROUPS_REGRESSION = sorted(set(EV.regression_metrics) - set(GROUPS_REGRESSION_STATISTICS))


def _classification(metric, **kwargs):
    return EV.evaluate(Y_BIN, P_BIN, task="classification", metric=metric, groups=GROUPS, **kwargs)


def _regression(metric, **kwargs):
    return EV.evaluate(Y_REG, P_REG, task="regression", metric=metric, groups=GROUPS, **kwargs)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


# --- the same result as the direct call ---------------------------------------

def test_the_supported_metrics_are_the_agreed_ones():
    assert set(GROUPS_CLASSIFICATION_METRICS) == {
        "accuracy", "precision", "recall", "specificity", "npv", "fpr", "f1", "jaccard"}
    assert GROUPS_REGRESSION_STATISTICS == {
        "mae": "mean_abs", "mean_bia_dev": "mean", "med_abs_err": "median_abs",
        "p95_abs_err": "p95_abs", "median_err": "median"}


@pytest.mark.parametrize("metric", GROUPS_CLASSIFICATION_METRICS)
def test_classification_equals_binary_metric_ci(metric):
    result = _classification(metric, **BOOT)
    direct = binary_metric_ci(Y_BIN, P_BIN, metric, groups=GROUPS, **BOOT)
    assert isinstance(result, CIResult)
    assert result == direct

    assert result.metric == metric
    assert result.method == "bootstrap_percentile"
    assert (result.resampling_unit, result.n_groups) == ("group", N_GROUPS)
    assert (result.n, result.n_resamples, result.seed) == (N, 300, 5)
    assert result.warnings == []

    value, (lower, upper) = result              # reads like every other evaluate() result
    assert lower <= value <= upper
    data = json.loads(result.to_json())
    assert (data["resampling_unit"], data["n_groups"]) == ("group", N_GROUPS)


@pytest.mark.parametrize("metric,statistic", sorted(GROUPS_REGRESSION_STATISTICS.items()))
def test_regression_equals_continuous_stat_ci(metric, statistic):
    result = _regression(metric, **BOOT)
    direct = continuous_stat_ci(P_REG - Y_REG, statistic, groups=GROUPS, **BOOT)
    assert tuple(result) == tuple(direct)
    assert result.metric == metric              # the evaluate() name, not the statistic
    assert result.extra["statistic"] == statistic
    assert result.method == "bootstrap_percentile"
    assert (result.resampling_unit, result.n_groups) == ("group", N_GROUPS)
    assert (result.n, result.n_resamples, result.seed) == (N, 300, 5)


@pytest.mark.parametrize("task,metric", [("classification", m) for m in GROUPS_CLASSIFICATION_METRICS]
                         + [("regression", m) for m in GROUPS_REGRESSION_STATISTICS])
def test_the_value_is_the_value_without_groups(task, metric):
    y, p = (Y_BIN, P_BIN) if task == "classification" else (Y_REG, P_REG)
    with_groups = EV.evaluate(y, p, task=task, metric=metric, groups=GROUPS, **BOOT)
    without = EV.evaluate(y, p, task=task, metric=metric, compute_ci=False)
    assert with_groups.estimate == pytest.approx(without.estimate, rel=1e-12)


def test_groups_make_the_interval_wider_when_people_repeat():
    # 30 people, 20 rows each; a person is either always right or always wrong.
    person = np.repeat(np.arange(30), 20)
    right = np.repeat(np.arange(30) % 3 != 0, 20)
    y = np.tile([0, 1], 300)
    p = np.where(right, y, 1 - y)
    rows = EV.evaluate(y, p, task="classification", metric="accuracy",
                       method="bootstrap_percentile", n_resamples=500, seed=1)
    people = EV.evaluate(y, p, task="classification", metric="accuracy", groups=person,
                         n_resamples=500, seed=1)
    assert people.estimate == pytest.approx(rows.estimate)
    assert (people.ci_upper - people.ci_lower) > 3 * (rows.ci_upper - rows.ci_lower)


# --- the method ----------------------------------------------------------------

def test_the_default_method_without_groups_is_still_bootstrap_bca():
    default = EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", n_resamples=300, seed=5)
    named = EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", method="bootstrap_bca",
                        n_resamples=300, seed=5)
    assert default.method == "bootstrap_bca" and default == named
    assert default.resampling_unit is None and default.n_groups is None


def test_bootstrap_percentile_can_be_named():
    assert _classification("f1", method="bootstrap_percentile", **BOOT) == _classification("f1", **BOOT)


@pytest.mark.parametrize("metric", [m for m in GROUPS_CLASSIFICATION_METRICS if m != "f1"])
def test_wilson_is_accepted_and_says_that_it_ignores_the_groups(metric):
    with pytest.warns(InferCIWarning, match="GROUPS_IGNORED"):
        result = _classification(metric, method="wilson")
    assert result.method == "wilson" and "GROUPS_IGNORED" in result.warnings
    assert (result.seed, result.n_resamples) == (None, None)
    without = EV.evaluate(Y_BIN, P_BIN, task="classification", metric=metric, method="wilson")
    assert result.estimate == pytest.approx(without.estimate, rel=1e-12)
    assert (result.ci_lower, result.ci_upper) == pytest.approx(
        (without.ci_lower, without.ci_upper), rel=1e-6)


@pytest.mark.parametrize("task,metric,method", [
    ("classification", "accuracy", "bootstrap_bca"),
    ("classification", "accuracy", "bootstrap_basic"),
    ("classification", "accuracy", "agresti_coull"),
    ("classification", "f1", "wilson"),
    ("classification", "f1", "takahashi"),
    ("regression", "mae", "bootstrap_bca"),
    ("regression", "mae", "jackknife"),
    ("regression", "mae", "wilson"),
    ("regression", "mae", "no_such_method"),
])
def test_any_other_method_is_an_error_that_lists_the_accepted_ones(task, metric, method):
    y, p = (Y_BIN, P_BIN) if task == "classification" else (Y_REG, P_REG)
    with pytest.raises(ValueError, match="bootstrap_percentile") as error:
        EV.evaluate(y, p, task=task, metric=metric, groups=GROUPS, method=method)
    assert method in str(error.value) and "groups=" in str(error.value)


# --- metrics that cannot use groups ---------------------------------------------

@pytest.mark.parametrize("task,metric", [("classification", m) for m in NOT_WITH_GROUPS_CLASSIFICATION]
                         + [("regression", m) for m in NOT_WITH_GROUPS_REGRESSION])
def test_a_metric_without_a_group_interval_is_an_error_never_a_silent_interval(task, metric):
    y, p = (Y_BIN, P_BIN) if task == "classification" else (Y_REG, P_REG)
    for compute_ci in (True, False):
        with pytest.raises(ValueError, match="groups= is not supported") as error:
            EV.evaluate(y, p, task=task, metric=metric, groups=GROUPS, compute_ci=compute_ci)
        message = str(error.value)
        assert repr(metric) in message
        assert "accuracy" in message and "mae" in message      # lists where groups= works


def test_the_lists_of_unsupported_metrics_are_what_we_expect():
    assert NOT_WITH_GROUPS_CLASSIFICATION == ["auc", "precision_takahashi", "recall_takahashi"]
    assert len(NOT_WITH_GROUPS_REGRESSION) == 10


def test_detection_with_groups_is_an_error():
    with pytest.raises(ValueError, match="not supported for detection"):
        EV.evaluate("dataset", [], task="detection", metric="map", groups=[1, 2])


def test_an_unknown_metric_keeps_its_usual_error():
    with pytest.raises(ValueError, match="Unknown classification metric: nope"):
        _classification("nope")


# --- options ---------------------------------------------------------------------

def test_plot_with_groups_is_an_error():
    with pytest.raises(ValueError, match="plot=True is not supported with groups="):
        _classification("accuracy", plot=True)


def test_other_arguments_are_named_in_the_error():
    with pytest.raises(ValueError, match=r"not supported with groups=: \['tolerance'\]"):
        _regression("mae", tolerance=1.0)


def test_f1_average_other_than_binary_is_an_error():
    assert _classification("f1", average="binary", **BOOT) == _classification("f1", **BOOT)
    with pytest.raises(ValueError, match="average='micro' is not supported with groups="):
        _classification("f1", average="micro")


def test_pos_label_is_passed_on():
    y = np.where(Y_BIN == 1, "yes", "no")
    p = np.where(P_BIN == 1, "yes", "no")
    yes = EV.evaluate(y, p, task="classification", metric="precision", groups=GROUPS,
                      pos_label="yes", **BOOT)
    assert tuple(yes) == tuple(_classification("precision", **BOOT))
    no = EV.evaluate(y, p, task="classification", metric="precision", groups=GROUPS,
                     pos_label="no", **BOOT)
    assert tuple(no) == tuple(_classification("npv", **BOOT))


def test_labels_follow_the_same_rules_as_without_groups():
    with pytest.raises(ValueError, match="pass pos_label"):
        EV.evaluate(Y_BIN + 1, P_BIN + 1, task="classification", metric="accuracy", groups=GROUPS)
    with pytest.raises(ValueError, match="only for binary classification"):
        EV.evaluate(RNG.integers(0, 3, N), RNG.integers(0, 3, N), task="classification",
                    metric="accuracy", groups=GROUPS, pos_label=1)
    with pytest.raises(ValueError, match="pos_label is only used for classification"):
        _regression("mae", pos_label=1)


# --- seed ------------------------------------------------------------------------

def test_the_seed_repeats_the_result_and_is_recorded_when_not_given():
    assert _regression("mae", n_resamples=300, seed=8) == _regression("mae", n_resamples=300, seed=8)
    assert tuple(_regression("mae", n_resamples=300, seed=8)) != tuple(_regression("mae", n_resamples=300, seed=9))
    drawn = _regression("mae", n_resamples=300)
    assert isinstance(drawn.seed, int)
    assert _regression("mae", n_resamples=300, seed=drawn.seed) == drawn


def test_an_integer_random_state_works_like_seed():
    assert _classification("recall", n_resamples=300, random_state=4) == _classification(
        "recall", n_resamples=300, seed=4)
    with pytest.raises(ValueError, match="seed= or random_state=, not both"):
        _classification("recall", seed=1, random_state=1)
    with pytest.raises(ValueError, match="must be an integer"):
        _classification("recall", random_state=np.random.RandomState(0))


# --- without an interval ----------------------------------------------------------

@pytest.mark.parametrize("task,metric", [("classification", m) for m in GROUPS_CLASSIFICATION_METRICS]
                         + [("regression", m) for m in GROUPS_REGRESSION_STATISTICS])
def test_compute_ci_false_gives_the_value_and_no_interval(task, metric):
    y, p = (Y_BIN, P_BIN) if task == "classification" else (Y_REG, P_REG)
    result = EV.evaluate(y, p, task=task, metric=metric, groups=GROUPS, compute_ci=False)
    with_ci = EV.evaluate(y, p, task=task, metric=metric, groups=GROUPS, **BOOT)
    assert result.estimate == pytest.approx(with_ci.estimate, rel=1e-12)
    assert (result.ci_lower, result.ci_upper, result.method) == (None, None, None)
    assert (result.n_resamples, result.seed, result.resampling_unit) == (None, None, None)
    assert (result.metric, result.n, result.n_groups, result.warnings) == (metric, N, N_GROUPS, [])
    assert float(result) == result.estimate


def test_compute_ci_false_still_checks_the_groups():
    with pytest.raises(ValueError, match="one entry per row"):
        EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy",
                    groups=GROUPS[:-1], compute_ci=False)


# --- data that needs a warning ------------------------------------------------------

def test_groups_of_the_wrong_length_are_an_error():
    with pytest.raises(ValueError, match="one entry per row"):
        _ = EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", groups=GROUPS[:-1])
    with pytest.raises(ValueError, match="equal length"):
        EV.evaluate(Y_REG, P_REG[:-1], task="regression", metric="mae", groups=GROUPS)


def test_one_group_keeps_the_value_and_says_single_person():
    with pytest.warns(InferCIWarning, match="SINGLE_PERSON"):
        result = EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy",
                             groups=np.zeros(N, dtype=int), **BOOT)
    assert result.warnings == ["SINGLE_PERSON"] and result.n_groups == 1
    value, (lower, upper) = result
    assert value == result.estimate and math.isnan(lower) and math.isnan(upper)


def test_an_undefined_value_is_missing_with_its_code():
    y = np.array([0, 0, 1, 1] * 5)
    no_positive_predictions = np.zeros(20, dtype=int)
    groups = np.repeat(np.arange(10), 2)
    for compute_ci in (True, False):
        with pytest.warns(InferCIWarning, match="ZERO_DENOMINATOR"):
            result = EV.evaluate(y, no_positive_predictions, task="classification",
                                 metric="precision", groups=groups, compute_ci=compute_ci,
                                 n_resamples=100, seed=1)
        assert result.estimate is None and "ZERO_DENOMINATOR" in result.warnings
        assert math.isnan(result[0])


def test_a_warning_points_at_the_line_that_called_evaluate():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy",
                    groups=np.zeros(N, dtype=int), **BOOT)
    ours = [w for w in caught if issubclass(w.category, InferCIWarning)]
    assert len(ours) == 1 and ours[0].filename == __file__


# --- the other two entry points ------------------------------------------------------

def test_evaluate_multiple_with_groups():
    results = EV.evaluate_multiple(Y_BIN, P_BIN, task="classification",
                                   metrics=["accuracy", "f1", "recall"], groups=GROUPS, **BOOT)
    assert list(results) == ["accuracy", "f1", "recall"]
    for metric, result in results.items():
        assert result == _classification(metric, **BOOT)
    for name, (value, ci) in results.items():       # the documented loop
        assert ci[0] <= value <= ci[1]


def test_evaluate_multiple_checks_every_metric_before_it_computes_anything(monkeypatch):
    calls = []
    monkeypatch.setattr(EV, "evaluate", lambda **kwargs: calls.append(kwargs))
    with pytest.raises(ValueError, match="groups= is not supported for the regression metric 'rmse'"):
        EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "rmse"], groups=GROUPS)
    assert calls == []


def test_evaluate_multiple_without_groups_is_unchanged():
    results = EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "rmse"],
                                   n_resamples=300, seed=5)
    assert all(r.method == "bootstrap_bca" and r.n_groups is None for r in results.values())


def test_evaluate_metric_with_groups():
    result = evaluate_metric(Y_REG, P_REG, task="regression", metric="med_abs_err",
                             groups=GROUPS, **BOOT)
    assert result == _regression("med_abs_err", **BOOT)
    assert infer_ci.evaluate_metric(Y_REG, P_REG, task="regression", metric="mae",
                                    n_resamples=300, seed=5).method == "bootstrap_bca"
