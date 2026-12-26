"""The regression metrics "p95_abs_err" and "median_err" in evaluate() (INF-117)."""

import json
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import CIResult, InferCIWarning, MetricEvaluator, continuous_stat_ci, evaluate_metric
from infer_ci.regression._formulas import STATISTICS
from infer_ci.evaluator import CONTINUOUS_ONLY_METRICS, GROUPS_REGRESSION_STATISTICS

RNG = np.random.default_rng(31)
N = 240
GROUPS = RNG.integers(0, 24, N)
N_GROUPS = len(np.unique(GROUPS))
Y = RNG.normal(10, 2, N)
P = Y + RNG.normal(0.4, 1.2, N)
ERR = P - Y

EV = MetricEvaluator()
BOOT = dict(n_resamples=300, seed=5)
NEW = [("p95_abs_err", "p95_abs"), ("median_err", "median")]


def _evaluate(metric, **kwargs):
    return EV.evaluate(Y, P, task="regression", metric=metric, **kwargs)


# --- what they are ---------------------------------------------------------------

def test_the_names_and_their_statistics():
    assert CONTINUOUS_ONLY_METRICS == ("p95_abs_err", "median_err")
    assert [(m, GROUPS_REGRESSION_STATISTICS[m]) for m in CONTINUOUS_ONLY_METRICS] == NEW
    assert all(statistic in STATISTICS for _, statistic in NEW)


def test_the_values_are_what_the_names_say():
    assert _evaluate("p95_abs_err", compute_ci=False).estimate == pytest.approx(
        np.quantile(np.abs(P - Y), 0.95))
    assert _evaluate("median_err", compute_ci=False).estimate == pytest.approx(np.median(P - Y))
    # the sign: predictions that are too high give a positive median error
    assert EV.evaluate([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], task="regression", metric="median_err",
                       compute_ci=False).estimate == 1.0


def test_they_are_in_the_lists_of_regression_metrics(capsys):
    for metric, _ in NEW:
        assert metric in EV.get_available_metrics("regression")
        assert metric in EV.info()["regression"]["metrics"]
    assert len(EV.get_available_metrics("regression")) == 15
    EV.print_info()
    printed = capsys.readouterr().out
    assert "- p95_abs_err" in printed and "- median_err" in printed


def test_no_new_direct_function_is_exported():
    for name in ("p95_abs_err", "median_err"):
        assert name not in infer_ci.__all__ and not hasattr(infer_ci, name)


# --- the same result as continuous_stat_ci ------------------------------------------

@pytest.mark.parametrize("metric,statistic", NEW)
def test_without_groups_equals_continuous_stat_ci(metric, statistic):
    result = _evaluate(metric, **BOOT)
    direct = continuous_stat_ci(ERR, statistic, **BOOT)
    assert isinstance(result, CIResult)
    assert tuple(result) == tuple(direct)
    assert result.metric == metric and result.extra["statistic"] == statistic
    assert result.method == "bootstrap_percentile"
    assert (result.resampling_unit, result.n_groups) == ("row", None)
    assert (result.n, result.n_resamples, result.seed, result.warnings) == (N, 300, 5, [])

    value, (lower, upper) = result
    assert lower <= value <= upper
    assert json.loads(result.to_json())["metric"] == metric


@pytest.mark.parametrize("metric,statistic", NEW)
def test_with_groups_equals_continuous_stat_ci(metric, statistic):
    result = _evaluate(metric, groups=GROUPS, **BOOT)
    direct = continuous_stat_ci(ERR, statistic, groups=GROUPS, **BOOT)
    assert tuple(result) == tuple(direct)
    assert (result.resampling_unit, result.n_groups) == ("group", N_GROUPS)
    assert result.estimate == _evaluate(metric, **BOOT).estimate     # groups change the interval only


@pytest.mark.parametrize("metric,statistic", NEW)
def test_continuous_stat_ci_is_unchanged(metric, statistic):
    result = continuous_stat_ci(ERR, statistic, groups=GROUPS, **BOOT)
    assert result.metric == statistic and result.extra == {}


# --- the method --------------------------------------------------------------------

@pytest.mark.parametrize("metric", CONTINUOUS_ONLY_METRICS)
def test_the_method_is_bootstrap_percentile_by_default_and_by_name(metric):
    assert _evaluate(metric, **BOOT) == _evaluate(metric, method="bootstrap_percentile", **BOOT)


@pytest.mark.parametrize("metric", CONTINUOUS_ONLY_METRICS)
@pytest.mark.parametrize("method", ["bootstrap_bca", "bootstrap_basic", "jackknife", "wilson"])
@pytest.mark.parametrize("groups", [None, GROUPS], ids=["rows", "groups"])
def test_any_other_method_is_an_error(metric, method, groups):
    with pytest.raises(ValueError, match="Available: bootstrap_percentile") as error:
        _evaluate(metric, method=method, groups=groups)
    assert method in str(error.value) and metric in str(error.value)


def test_the_other_regression_metrics_keep_bootstrap_bca():
    assert _evaluate("mae", n_resamples=300, seed=5).method == "bootstrap_bca"


# --- options -----------------------------------------------------------------------

@pytest.mark.parametrize("metric", CONTINUOUS_ONLY_METRICS)
def test_without_an_interval(metric):
    result = _evaluate(metric, compute_ci=False)
    assert result.estimate == _evaluate(metric, **BOOT).estimate
    assert (result.ci_lower, result.ci_upper, result.method) == (None, None, None)
    assert (result.n_resamples, result.seed, result.n_groups, result.resampling_unit) == (
        None, None, None, None)
    assert (result.metric, result.n, result.warnings) == (metric, N, [])
    assert _evaluate(metric, groups=GROUPS, compute_ci=False).n_groups == N_GROUPS


def test_the_seed_repeats_the_result_and_is_recorded_when_not_given():
    assert _evaluate("p95_abs_err", **BOOT) == _evaluate("p95_abs_err", **BOOT)
    assert tuple(_evaluate("p95_abs_err", n_resamples=300, seed=6)) != tuple(_evaluate("p95_abs_err", **BOOT))
    drawn = _evaluate("median_err", n_resamples=300)
    assert isinstance(drawn.seed, int)
    assert _evaluate("median_err", n_resamples=300, seed=drawn.seed) == drawn
    assert _evaluate("median_err", n_resamples=300, random_state=5) == _evaluate("median_err", **BOOT)


@pytest.mark.parametrize("kwargs,message", [
    (dict(plot=True), "plot=True is not supported for the metric 'median_err'"),
    (dict(tolerance=1.0), r"not supported for the metric 'median_err': \['tolerance'\]"),
    (dict(average="micro"), r"not supported for the metric 'median_err': \['average'\]"),
    (dict(random_state=np.random.RandomState(0)), "random_state must be an integer"),
    (dict(seed=1, random_state=1), "seed= or random_state=, not both"),
    (dict(pos_label=1), "pos_label is only used for classification"),
])
def test_what_is_not_supported_is_an_error_that_says_so(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _evaluate("median_err", **kwargs)


def test_bad_input_is_an_error():
    with pytest.raises(ValueError, match="equal length"):
        EV.evaluate(Y, P[:-1], task="regression", metric="p95_abs_err")
    with pytest.raises(ValueError, match="missing or infinite"):
        EV.evaluate([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0], task="regression", metric="median_err")


def test_no_warning_on_ordinary_data():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferCIWarning)
        for metric in CONTINUOUS_ONLY_METRICS:
            assert _evaluate(metric, **BOOT).warnings == []


# --- the other entry points -----------------------------------------------------------

def test_evaluate_multiple_mixes_old_and_new_metrics():
    results = EV.evaluate_multiple(Y, P, task="regression",
                                   metrics=["mae", "p95_abs_err", "median_err"], n_resamples=300, seed=5)
    assert [r.method for r in results.values()] == [
        "bootstrap_bca", "bootstrap_percentile", "bootstrap_percentile"]
    assert results["p95_abs_err"] == _evaluate("p95_abs_err", **BOOT)
    for name, (value, ci) in results.items():       # the documented loop
        assert ci[0] <= value <= ci[1]

    grouped = EV.evaluate_multiple(Y, P, task="regression", metrics=["mae", "p95_abs_err"],
                                   groups=GROUPS, **BOOT)
    assert all(r.n_groups == N_GROUPS for r in grouped.values())


def test_evaluate_metric():
    assert evaluate_metric(Y, P, task="regression", metric="p95_abs_err", **BOOT) == _evaluate(
        "p95_abs_err", **BOOT)


# --- the registry entry ------------------------------------------------------------------

@pytest.mark.parametrize("metric,statistic", NEW)
def test_the_registry_entry_is_callable_like_the_other_regression_metrics(metric, statistic):
    function = EV.regression_metrics[metric]
    assert function(Y, P, compute_ci=False) == _evaluate(metric, compute_ci=False).estimate
    value, (lower, upper) = function(Y, P, confidence_level=0.95, method="bootstrap_percentile",
                                     n_resamples=300, random_state=5)
    assert (value, (lower, upper)) == tuple(_evaluate(metric, **BOOT))
    with pytest.raises(ValueError, match="Available: bootstrap_percentile"):
        function(Y, P, method="bootstrap_bca")
