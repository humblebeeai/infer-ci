"""Code written for infer-ci 0.3.0 keeps working (INF-120).

Each test is a use of ``evaluate()`` or of a result that worked in 0.3.0 and
was found broken on the way to 0.4.0.
"""

import collections.abc
import copy
import dataclasses
import json
import pickle
import sys
import time
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import CIResult, InferCIWarning, MetricEvaluator, binary_metric_ci, evaluate_metric

RNG = np.random.default_rng(7)
N = 80
Y_BIN = RNG.integers(0, 2, N)
P_BIN = np.where(RNG.random(N) < 0.8, Y_BIN, 1 - Y_BIN)
SCORE = np.clip(Y_BIN * 0.5 + RNG.random(N) * 0.6, 0, 1)
Y_MULTI = RNG.integers(0, 3, N)
P_MULTI = np.where(RNG.random(N) < 0.7, Y_MULTI, (Y_MULTI + 1) % 3)
Y_REG = np.abs(RNG.normal(10, 2, N))
P_REG = np.abs(Y_REG + RNG.normal(0, 1, N))
GROUPS = np.repeat(np.arange(20), 4)

EV = MetricEvaluator()
BOOT = dict(method="bootstrap_percentile", n_resamples=200)


def _wilson(metric="accuracy"):
    return EV.evaluate(Y_BIN, P_BIN, task="classification", metric=metric, method="wilson")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


# --- 1. compute_ci=False ------------------------------------------------------

@pytest.mark.parametrize("metric", sorted(EV.classification_metrics))
def test_compute_ci_false_does_not_resample(metric, monkeypatch):
    """The default method is a bootstrap; without an interval it must not run."""
    def no_bootstrap(*args, **kwargs):
        raise AssertionError("the bootstrap ran although compute_ci=False")
    import scipy.stats
    monkeypatch.setattr(scipy.stats, "bootstrap", no_bootstrap)
    for name, module in list(sys.modules.items()):       # every module that holds the function
        if name.startswith("infer_ci") and hasattr(module, "bootstrap_ci"):
            monkeypatch.setattr(module, "bootstrap_ci", no_bootstrap)
    y_pred = SCORE if metric == "auc" else P_BIN
    result = EV.evaluate(Y_BIN, y_pred, task="classification", metric=metric, compute_ci=False)
    assert (result.ci_lower, result.ci_upper, result.method, result.seed) == (None, None, None, None)
    assert result.estimate is not None and result.warnings == []


@pytest.mark.parametrize("metric,kwargs,y_true,y_pred", [
    *[(m, {}, Y_BIN, P_BIN) for m in sorted(EV.classification_metrics) if m != "auc"],
    ("auc", {}, Y_BIN, SCORE),
    ("f1", {"average": "macro"}, Y_MULTI, P_MULTI),
    ("f1", {"average": "micro"}, Y_MULTI, P_MULTI),
    ("precision_takahashi", {"average": "macro"}, Y_MULTI, P_MULTI),
    ("recall_takahashi", {"average": "micro"}, Y_MULTI, P_MULTI),
    ("precision", {"pos_label": 0}, Y_BIN, P_BIN),
    ("f1", {"pos_label": "yes"}, np.where(Y_BIN == 1, "yes", "no"), np.where(P_BIN == 1, "yes", "no")),
])
def test_compute_ci_false_gives_the_value_of_the_bootstrap_run(metric, kwargs, y_true, y_pred):
    value = EV.evaluate(y_true, y_pred, task="classification", metric=metric,
                        compute_ci=False, **kwargs)
    with_ci = EV.evaluate(y_true, y_pred, task="classification", metric=metric,
                          seed=1, **BOOT, **kwargs)
    assert value.estimate == pytest.approx(with_ci.estimate, abs=1e-7)


def test_compute_ci_false_is_fast_on_many_rows():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200_000)
    p = np.where(rng.random(200_000) < 0.8, y, 1 - y)
    start = time.perf_counter()
    for metric in ("accuracy", "precision", "recall", "f1"):
        EV.evaluate(y, p, task="classification", metric=metric, compute_ci=False)
    assert time.perf_counter() - start < 5        # the bootstrap would take minutes


def test_plot_with_compute_ci_false_draws_nothing_and_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="compute_ci=False nothing is resampled"):
        result = EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy",
                             compute_ci=False, plot=True)
    assert len(result) == 2 and "plot_path" not in result.extra
    assert list(tmp_path.iterdir()) == []


# --- 2. np.random.seed --------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda: EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy", n_resamples=200),
    lambda: EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", n_resamples=200),
    lambda: EV.evaluate(Y_REG, P_REG, task="regression", metric="p95_abs_err", n_resamples=200),
    lambda: EV.evaluate(Y_BIN, P_BIN, task="classification", metric="recall", groups=GROUPS,
                        n_resamples=200),
    lambda: evaluate_metric(Y_REG, P_REG, task="regression", metric="rmse", n_resamples=200),
    lambda: tuple(EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "mse"],
                                       n_resamples=200).values()),
], ids=["classification", "regression", "p95_abs_err", "groups", "evaluate_metric",
        "evaluate_multiple"])
def test_the_global_numpy_seed_makes_an_unseeded_call_repeatable(call):
    np.random.seed(7)
    first = call()
    np.random.seed(7)
    second = call()
    np.random.seed(8)
    other = call()
    assert first == second
    assert first != other


def test_the_seed_drawn_from_the_global_generator_is_recorded_and_repeats():
    np.random.seed(3)
    first = EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy", **BOOT)
    again = EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy",
                        seed=first.seed, **BOOT)
    assert isinstance(first.seed, int) and tuple(again) == tuple(first)


def test_an_explicit_seed_does_not_touch_the_global_generator():
    np.random.seed(5)
    expected = np.random.RandomState(5).rand()
    EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy", seed=1, **BOOT)
    assert np.random.rand() == expected


# --- 3. numpy numbers in the tuple --------------------------------------------

def test_the_tuple_holds_numpy_floats():
    result = _wilson()
    value, (lower, upper) = result
    assert all(isinstance(x, np.floating) for x in (value, lower, upper, result[0], result[1][0]))
    assert result[0].round(3) == round(result.estimate, 3)
    assert (upper - lower).round(3) > 0
    assert result[0].item() == result.estimate and result[0].dtype == np.float64
    assert type(result.estimate) is float                # the named field stays a plain float


# --- 4. and 6. a result is a tuple --------------------------------------------

def test_a_result_is_the_tuple_it_was():
    result = _wilson()
    plain = (result.estimate, (result.ci_lower, result.ci_upper))
    assert isinstance(result, tuple) and isinstance(result, collections.abc.Sequence)
    assert result == plain and tuple(result) == plain
    assert json.loads(json.dumps(result)) == [plain[0], list(plain[1])]
    assert json.loads(json.dumps({"accuracy": result})) == {"accuracy": [plain[0], list(plain[1])]}
    assert result + (1,) == plain + (1,)
    assert result.index(result[0]) == 0
    assert "%.3f %s" % result == "%.3f %s" % plain or "%.3f" % result[0] == "%.3f" % plain[0]
    match result:
        case (value, (lower, upper)):
            assert (value, lower, upper) == (plain[0], *plain[1])
        case _:
            pytest.fail("a result did not match the tuple pattern")


def test_json_dumps_of_evaluate_multiple():
    results = EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=["mae", "rmse"],
                                   seed=1, **BOOT)
    data = json.loads(json.dumps(results))
    assert data["mae"] == [results["mae"].estimate, [results["mae"].ci_lower, results["mae"].ci_upper]]


def test_results_sort_hash_and_compare_like_tuples():
    low, high = _wilson("fpr"), _wilson("accuracy")
    assert low.estimate < high.estimate
    assert sorted([high, low]) == [low, high] and max(low, high) is high and low < high
    assert len({low, high, _wilson("fpr")}) == 2
    results = {"fpr": low, "accuracy": high}
    assert max(results, key=results.get) == "accuracy"


def test_the_fields_and_the_tuple_cannot_disagree():
    result = _wilson()
    for name in ("estimate", "ci_lower", "ci_upper", "extra"):
        with pytest.raises(AttributeError, match="dataclasses.replace"):
            setattr(result, name, 0.5)
    changed = dataclasses.replace(result, estimate=0.5)
    assert changed.estimate == 0.5 and changed[0] == 0.5 and changed[1] == result[1]
    assert result[0] == result.estimate                  # the original is untouched
    result.metric = "renamed"                            # other fields can still be set
    assert result.metric == "renamed"


@pytest.mark.parametrize("make", [
    lambda: _wilson(),
    lambda: EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", seed=1, **BOOT),
    lambda: binary_metric_ci(Y_BIN, P_BIN, "recall", groups=GROUPS, n_resamples=100, seed=1),
    lambda: CIResult(None, None, None, None, 0.95, 5, warnings=["ZERO_DENOMINATOR"]),
    lambda: CIResult(0.5, 0.4, 0.6, "wilson", 0.95, 5, extra={"plot_path": "results/x.png"}),
], ids=["wilson", "bootstrap", "groups", "undefined", "plot"])
def test_copies_keep_the_fields_and_the_tuple(make):
    result = make()
    for other in (pickle.loads(pickle.dumps(result)), copy.copy(result), copy.deepcopy(result),
                  dataclasses.replace(result), CIResult.from_dict(result.to_dict())):
        assert type(other) is CIResult
        assert other.to_dict() == result.to_dict()
        assert len(other) == len(result) and str(tuple(other)) == str(tuple(result))


def test_positional_and_keyword_construction_give_the_same_tuple():
    a = CIResult(0.5, 0.4, 0.6, "wilson", 0.95, 10)
    b = CIResult(estimate=0.5, ci_lower=0.4, ci_upper=0.6, method="wilson", confidence=0.95, n=10)
    assert tuple(a) == tuple(b) == (0.5, (0.4, 0.6)) and a == b


def test_an_undefined_interval_in_both_forms():
    y = [1] * 30
    with pytest.warns(InferCIWarning, match="INTERVAL_UNDEFINED"):
        result = EV.evaluate(y, y, task="classification", metric="accuracy",
                             method="bootstrap_bca", n_resamples=200, seed=1)
    assert json.loads(result.to_json())["ci_lower"] is None        # null in to_json()
    assert json.dumps(result) == "[1.0, [NaN, NaN]]"               # NaN in the tuple, as in 0.3.0


def test_a_result_acts_as_its_estimate_where_a_number_was_used():
    """Up to 0.3.0, compute_ci=False returned a plain number for these calls."""
    result = EV.evaluate(Y_REG, P_REG, task="regression", metric="mae", compute_ci=False)
    value = result.estimate
    assert f"{result:.3f}" == f"{value:.3f}" and "{:.2%}".format(result) == "{:.2%}".format(value)
    assert round(result, 3) == round(value, 3) and round(result) == round(value)
    assert float(result) == value
    assert (result > 0) and (result >= value) and not (result < value) and (result <= value + 1)
    assert max(result, 0.0) is result and min(result, 1e9) is result
    assert format(result) == str(result)                  # no format specification: the full text


def test_results_still_sort_among_themselves_after_number_comparison():
    low, high = _wilson("fpr"), _wilson("accuracy")
    assert low < high and high > low and low <= high and sorted([high, low])[0] is low
    with pytest.raises(TypeError):
        low < "text"


# --- 5. one loop over every regression metric ---------------------------------

def test_num_features_and_delta_do_not_stop_a_call_over_every_regression_metric():
    metrics = EV.get_available_metrics("regression")
    results = EV.evaluate_multiple(Y_REG, P_REG, task="regression", metrics=metrics,
                                   num_features=2, delta=1.5, seed=1, n_resamples=100)
    assert set(results) == set(metrics)
    assert all(r.ci_lower is not None for r in results.values())


@pytest.mark.parametrize("kwargs,message", [
    (dict(method="jackknife"), "method='jackknife' is not supported for the metric 'p95_abs_err'"),
    (dict(method="bootstrap_bca"), "method='bootstrap_bca' is not supported for the metric 'p95_abs_err'"),
    (dict(plot=True), "plot=True is not supported for the metric 'p95_abs_err'"),
])
def test_what_the_new_metrics_do_not_take_is_still_an_error(kwargs, message):
    with pytest.raises(ValueError, match=message):
        EV.evaluate(Y_REG, P_REG, task="regression", metric="p95_abs_err", **kwargs)


# --- 8. a value that could not be computed -------------------------------------

@pytest.mark.parametrize("y_true,y_pred,kwargs", [
    ([1.0, 2.0, float("nan"), 4.0], [1.0, 2.5, 3.0, 4.0], dict(compute_ci=False)),
    ([1.0, 2.0, float("nan"), 4.0], [1.0, 2.5, 3.0, 4.0], dict(method="jackknife")),
    ([1.0, 2.0, float("inf"), 4.0], [1.0, 2.5, 3.0, 4.0], dict(compute_ci=False)),
    ([], [], dict(compute_ci=False)),
], ids=["nan", "nan-jackknife", "inf", "empty"])
def test_a_value_that_could_not_be_computed_is_not_called_a_zero_denominator(y_true, y_pred, kwargs):
    with pytest.warns(InferCIWarning, match="VALUE_UNDEFINED") as caught:
        result = EV.evaluate(y_true, y_pred, task="regression", metric="mae", **kwargs)
    assert result.estimate is None and result.warnings == ["VALUE_UNDEFINED"]
    assert np.isnan(result[0])
    assert not any("ZERO_DENOMINATOR" in str(w.message) for w in caught)
    assert "VALUE_UNDEFINED" in infer_ci.WARNING_CODES


# --- the smaller inconsistencies ----------------------------------------------

def test_an_unknown_task_is_named_as_such_with_groups():
    with pytest.raises(ValueError, match="Unknown task type: bogus"):
        EV.evaluate_multiple(Y_BIN, P_BIN, "bogus", ["accuracy"], groups=GROUPS)
    with pytest.raises(ValueError, match="Unknown task type: bogus"):
        EV.evaluate(Y_BIN, P_BIN, "bogus", "accuracy", groups=GROUPS)


@pytest.mark.parametrize("extra", [{}, {"groups": GROUPS}], ids=["rows", "groups"])
@pytest.mark.parametrize("seed,error", [(2 ** 40, ValueError), (-4, ValueError), (1.5, TypeError)])
@pytest.mark.parametrize("compute_ci", [True, False])
def test_a_bad_seed_is_rejected_the_same_way_everywhere(extra, seed, error, compute_ci):
    with pytest.raises(error, match="seed"):
        EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy", seed=seed,
                    compute_ci=compute_ci, n_resamples=100, **extra)


def _warning_files(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w.filename for w in caught if issubclass(w.category, InferCIWarning)]


@pytest.mark.parametrize("call", [
    lambda y: EV.evaluate(y, y, task="classification", metric="accuracy", n_resamples=100),
    lambda y: evaluate_metric(y, y, task="classification", metric="accuracy", n_resamples=100),
    lambda y: EV.evaluate_multiple(y, y, task="classification", metrics=["accuracy"], n_resamples=100),
    lambda y: evaluate_metric(y, y, task="classification", metric="accuracy", method="wilson",
                              groups=np.arange(len(y))),
    lambda y: EV.evaluate_multiple(y, y, task="classification", metrics=["accuracy"],
                                   groups=np.arange(len(y)), n_resamples=100),
], ids=["evaluate", "evaluate_metric", "evaluate_multiple", "evaluate_metric-groups",
        "evaluate_multiple-groups"])
def test_warnings_point_at_the_callers_line(call):
    files = _warning_files(lambda: call([1] * 25))
    assert files and all(name == __file__ for name in files)


@pytest.mark.parametrize("y_true,y_pred", [
    (["1", "2"], ["1", "4"]),
    ([True, False], [True, True]),
])
@pytest.mark.parametrize("extra", [{"groups": [1, 2]}, {"metric": "median_err"}], ids=["groups", "new-metric"])
def test_text_and_booleans_are_not_numbers_for_the_error_metrics(y_true, y_pred, extra):
    kwargs = {"metric": "mae", **extra}
    with pytest.raises(ValueError, match="must be numbers, not booleans or text"):
        EV.evaluate(y_true, y_pred, task="regression", n_resamples=100, **kwargs)


def test_missing_values_are_an_error_with_and_without_an_interval_for_groups():
    for compute_ci in (True, False):
        with pytest.raises(ValueError, match="missing or infinite"):
            EV.evaluate([1.0, float("nan"), 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], task="regression",
                        metric="mae", groups=[1, 1, 2, 2], compute_ci=compute_ci, n_resamples=100)


@pytest.mark.parametrize("kwargs", [dict(method="wilson"), dict(compute_ci=False), dict(n_resamples=100)])
def test_groups_of_the_wrong_length_are_always_an_error(kwargs):
    with pytest.raises(ValueError, match="one entry per row"):
        EV.evaluate(Y_BIN, P_BIN, task="classification", metric="accuracy", groups=[1] * 3, **kwargs)


def test_single_class_is_reported_without_an_interval_too():
    ones = np.ones(N, dtype=int)
    with pytest.warns(InferCIWarning, match="SINGLE_CLASS"):
        result = EV.evaluate(ones, P_BIN, task="classification", metric="accuracy",
                             groups=GROUPS, compute_ci=False)
    assert result.warnings == ["SINGLE_CLASS"]


def test_three_classes_are_not_told_to_pass_pos_label():
    with pytest.raises(ValueError, match="binary values, but there are 3 classes") as error:
        EV.evaluate(Y_MULTI, P_MULTI, task="classification", metric="accuracy", groups=GROUPS)
    assert "pos_label" not in str(error.value)
    with pytest.raises(ValueError, match="or pass pos_label"):
        EV.evaluate(np.where(Y_BIN == 1, "yes", "no"), np.where(P_BIN == 1, "yes", "no"),
                    task="classification", metric="recall", groups=GROUPS)
