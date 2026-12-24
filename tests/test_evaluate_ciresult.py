"""evaluate() returns a CIResult that still reads like the 0.3.0 tuple (INF-113)."""

import json
import math
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import CIResult, InferCIWarning, MetricEvaluator, binary_metric_ci, evaluate_metric

RNG = np.random.default_rng(11)
N = 80
Y_BIN = RNG.integers(0, 2, N)
P_BIN = np.where(RNG.random(N) < 0.8, Y_BIN, 1 - Y_BIN)
SCORE = np.clip(Y_BIN * 0.5 + RNG.random(N) * 0.6, 0, 1)
Y_REG = np.abs(RNG.normal(10, 2, N))
P_REG = np.abs(Y_REG + RNG.normal(0, 1, N))

EV = MetricEvaluator()
CLASSIFICATION = sorted(EV.classification_metrics)
REGRESSION = sorted(EV.regression_metrics)
BOOT = dict(method="bootstrap_percentile", n_resamples=200)


def _call(task, metric, **kwargs):
    if task == "classification":
        y, p = (Y_BIN, SCORE) if metric == "auc" else (Y_BIN, P_BIN)
    else:
        y, p = Y_REG, P_REG
        if metric == "adjusted_r2_score":
            kwargs.setdefault("num_features", 3)
    return EV.evaluate(y, p, task=task, metric=metric, **kwargs)


ALL_METRICS = ([("classification", m) for m in CLASSIFICATION]
               + [("regression", m) for m in REGRESSION])


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


# --- the result type ---------------------------------------------------------

@pytest.mark.parametrize("task,metric", ALL_METRICS)
def test_every_metric_returns_a_ciresult_that_unpacks_like_the_tuple(task, metric):
    result = _call(task, metric, seed=3, **BOOT)
    assert isinstance(result, CIResult)

    # 0.3.0-style code, unchanged
    value, (lower, upper) = result
    value2, ci = result
    assert (value, lower, upper) == (result.estimate, result.ci_lower, result.ci_upper)
    assert (value2, ci) == (value, (lower, upper))
    assert result[0] == value and result[1] == (lower, upper) and result[1][0] == lower
    assert len(result) == 2
    assert lower <= value <= upper

    # the run record
    assert result.metric == metric
    assert result.method == "bootstrap_percentile"
    assert result.confidence == 0.95
    assert result.n == N
    assert result.n_resamples == 200
    assert result.seed == 3
    assert result.warnings == []
    json.loads(result.to_json())


@pytest.mark.parametrize("task,metric,func", [
    ("classification", "accuracy", infer_ci.accuracy_score),
    ("classification", "precision", infer_ci.ppv_score),
    ("classification", "f1", infer_ci.f1_score),
    ("regression", "mae", infer_ci.mae),
    ("regression", "rmse", infer_ci.rmse),
])
def test_numbers_equal_the_direct_function(task, metric, func):
    y, p = (Y_BIN, P_BIN) if task == "classification" else (Y_REG, P_REG)
    result = _call(task, metric, seed=5, **BOOT)
    value, (lower, upper) = func(y, p, random_state=5, **BOOT)
    assert tuple(result) == (pytest.approx(value), (pytest.approx(lower), pytest.approx(upper)))


def test_a_method_without_resampling_has_no_seed_and_no_resamples():
    result = _call("classification", "accuracy", method="wilson", seed=1)
    assert result.method == "wilson"
    assert result.seed is None and result.n_resamples is None
    value, (lower, upper) = result
    assert lower < value < upper


def test_evaluate_multiple_returns_results_that_the_old_loop_can_read():
    results = EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "rmse"],
                                   seed=2, **BOOT)
    assert set(results) == {"mae", "rmse"}
    for name, (value, ci) in results.items():      # the documented 0.3.0 loop
        assert ci[0] <= value <= ci[1]
        assert f"{name}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
    assert all(isinstance(r, CIResult) and r.seed == 2 for r in results.values())


def test_evaluate_metric_returns_a_ciresult():
    result = evaluate_metric(Y_BIN, P_BIN, task="classification", metric="f1", seed=4, **BOOT)
    assert isinstance(result, CIResult) and result.metric == "f1" and result.seed == 4
    assert tuple(result) == tuple(_call("classification", "f1", seed=4, **BOOT))


def test_results_of_the_other_functions_unpack_too():
    result = binary_metric_ci(Y_BIN, P_BIN, "accuracy")
    value, (lower, upper) = result
    assert (value, lower, upper) == (result.estimate, result.ci_lower, result.ci_upper)


def test_a_result_equals_the_tuple_it_reads_as():
    result = _call("classification", "accuracy", method="wilson")
    as_tuple = (result.estimate, (result.ci_lower, result.ci_upper))
    assert result == as_tuple and as_tuple == result
    assert not (result != as_tuple)
    assert result == infer_ci.accuracy_score(Y_BIN, P_BIN, method="wilson")   # 0.3.0-style check
    assert result != (result.estimate, (0.0, 1.0))
    assert result != (result.estimate,)
    assert result != "accuracy" and result != result.estimate


def test_results_still_compare_field_by_field():
    first = _call("regression", "mae", seed=1, **BOOT)
    same = _call("regression", "mae", seed=1, **BOOT)
    other_seed = _call("regression", "mae", seed=2, **BOOT)
    assert first == same and first != other_seed
    with pytest.raises(TypeError):
        hash(first)


def test_an_undefined_value_never_equals_as_with_tuples():
    y = [1] * 30
    with pytest.warns(InferCIWarning):
        result = EV.evaluate(y, y, task="classification", metric="accuracy",
                             method="bootstrap_bca", n_resamples=200, seed=1)
    assert result != (1.0, (float("nan"), float("nan")))


def test_what_does_not_carry_over_from_the_tuple():
    result = _call("classification", "accuracy", method="wilson")
    assert not isinstance(result, tuple)    # use tuple(result) where a real tuple is needed
    assert isinstance(tuple(result), tuple)


# --- seed --------------------------------------------------------------------

@pytest.mark.parametrize("method", ["bootstrap_bca", "bootstrap_percentile", "bootstrap_basic"])
def test_the_same_seed_gives_the_same_interval(method):
    first = _call("regression", "mae", method=method, n_resamples=200, seed=9)
    second = _call("regression", "mae", method=method, n_resamples=200, seed=9)
    other = _call("regression", "mae", method=method, n_resamples=200, seed=10)
    assert tuple(first) == tuple(second)
    assert tuple(first) != tuple(other)


def test_a_seed_is_drawn_and_recorded_when_none_is_given():
    first = _call("classification", "accuracy", **BOOT)
    assert isinstance(first.seed, int) and 0 <= first.seed < 2 ** 32
    again = _call("classification", "accuracy", seed=first.seed, **BOOT)
    assert tuple(again) == tuple(first)


def test_random_state_still_works_and_is_recorded():
    old = _call("classification", "accuracy", random_state=6, **BOOT)
    new = _call("classification", "accuracy", seed=6, **BOOT)
    assert old.seed == 6 and tuple(old) == tuple(new)


def test_a_generator_as_random_state_is_used_but_not_recorded():
    result = _call("regression", "mae", random_state=np.random.RandomState(0), **BOOT)
    assert result.seed is None and result.ci_lower is not None


def test_seed_and_random_state_together_is_an_error():
    with pytest.raises(ValueError, match="seed= or random_state=, not both"):
        _call("classification", "accuracy", seed=1, random_state=1, **BOOT)


@pytest.mark.parametrize("bad", [-1, 1.5, "7", True])
def test_a_bad_seed_is_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        _call("classification", "accuracy", seed=bad, **BOOT)


# --- without an interval ------------------------------------------------------

@pytest.mark.parametrize("task,metric", ALL_METRICS)
def test_compute_ci_false_returns_a_result_without_an_interval(task, metric):
    result = _call(task, metric, compute_ci=False)
    with_ci = _call(task, metric, method="bootstrap_percentile", n_resamples=50, seed=1)
    assert isinstance(result, CIResult)
    assert result.estimate == pytest.approx(with_ci.estimate)
    assert (result.ci_lower, result.ci_upper, result.method) == (None, None, None)
    assert (result.n_resamples, result.seed) == (None, None)
    assert (result.metric, result.n, result.warnings) == (metric, N, [])
    assert float(result) == result.estimate
    value, (lower, upper) = result
    assert value == result.estimate and math.isnan(lower) and math.isnan(upper)
    assert json.loads(result.to_json())["ci_lower"] is None


def test_evaluate_multiple_without_an_interval():
    results = EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "mse"],
                                   compute_ci=False)
    assert results["mae"].estimate == pytest.approx(infer_ci.mae(Y_REG, P_REG, compute_ci=False))
    assert results["mse"].ci_lower is None


# --- plot --------------------------------------------------------------------

def test_plot_true_unpacks_into_three_items(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    result = _call("regression", "mae", plot=True, seed=1, **BOOT)
    value, (lower, upper), plot_path = result
    assert len(result) == 3 and result[2] == plot_path
    assert result.extra["plot_path"] == plot_path
    assert (tmp_path / plot_path).exists()
    assert (value, lower, upper) == (result.estimate, result.ci_lower, result.ci_upper)
    assert json.loads(result.to_json())["plot_path"] == plot_path


# --- a missing interval is never silent --------------------------------------

def test_a_missing_interval_carries_interval_undefined():
    y = [1] * 30                                   # every row equal: BCa has no interval
    with pytest.warns(InferCIWarning, match="INTERVAL_UNDEFINED"):
        result = EV.evaluate(y, y, task="classification", metric="accuracy",
                             method="bootstrap_bca", n_resamples=200, seed=1)
    assert result.estimate == 1.0
    assert (result.ci_lower, result.ci_upper) == (None, None)
    assert result.warnings == ["INTERVAL_UNDEFINED"]

    value, (lower, upper) = result                 # 0.3.0 code still gets numbers
    assert value == 1.0 and math.isnan(lower) and math.isnan(upper)
    assert f"{lower:.3f}" == "nan"

    data = json.loads(result.to_json())            # and JSON gets null, with the reason
    assert data["ci_lower"] is None and data["ci_upper"] is None
    assert data["warnings"][0]["code"] == "INTERVAL_UNDEFINED"


def test_a_defined_interval_has_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferCIWarning)
        result = _call("classification", "accuracy", seed=1, **BOOT)
    assert result.warnings == []


def test_interval_undefined_is_a_documented_code():
    assert "INTERVAL_UNDEFINED" in infer_ci.WARNING_CODES
    assert "bootstrap_percentile" in infer_ci.WARNING_MESSAGES["INTERVAL_UNDEFINED"]
