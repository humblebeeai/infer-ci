"""ppv, npv, tpr, fpr and tnr divide by the exact denominator (INF-109)."""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

import infer_ci
from infer_ci import InferCIWarning, MetricEvaluator
from infer_ci.classification.fpr import fpr_score_binomial_ci
from infer_ci.classification.npv import npv_score_binomial_ci
from infer_ci.classification.precision import ppv_score_binomial_ci
from infer_ci.classification.recall import tpr_score_binomial_ci
from infer_ci.classification.specificity import tnr_score_binomial_ci
from infer_ci.classification._formulas import binary_value

EV = MetricEvaluator()

# function, evaluate() name, internal function that a bootstrap resample is scored with
METRICS = [
    (infer_ci.ppv_score, "precision", ppv_score_binomial_ci),
    (infer_ci.npv_score, "npv", npv_score_binomial_ci),
    (infer_ci.tpr_score, "recall", tpr_score_binomial_ci),
    (infer_ci.fpr_score, "fpr", fpr_score_binomial_ci),
    (infer_ci.tnr_score, "specificity", tnr_score_binomial_ci),
]
IDS = [name for _, name, _ in METRICS]

# 25 positives and 25 negatives, every prediction right
Y_PERFECT = np.array([1] * 25 + [0] * 25)
PERFECT = {"precision": 1.0, "npv": 1.0, "recall": 1.0, "fpr": 0.0, "specificity": 1.0}

# TP=2, FN=1, FP=1, TN=11
Y_SMALL = np.array([1] * 3 + [0] * 12)
P_SMALL = np.array([1, 1, 0] + [0] * 11 + [1])
SMALL = {"precision": Fraction(2, 3), "npv": Fraction(11, 12), "recall": Fraction(2, 3),
         "fpr": Fraction(1, 12), "specificity": Fraction(11, 12)}


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        yield


# --- exact values ------------------------------------------------------------

@pytest.mark.parametrize("func,name,_inner", METRICS, ids=IDS)
def test_a_perfect_score_is_exactly_one_or_zero(func, name, _inner):
    assert func(Y_PERFECT, Y_PERFECT, compute_ci=False) == PERFECT[name]
    value, _ = func(Y_PERFECT, Y_PERFECT)                           # wilson, the default
    assert value == PERFECT[name]
    assert EV.evaluate(Y_PERFECT, Y_PERFECT, task="classification", metric=name,
                       method="wilson").estimate == PERFECT[name]


@pytest.mark.parametrize("func,name,_inner", METRICS, ids=IDS)
def test_a_fraction_is_the_exact_division(func, name, _inner):
    expected = float(SMALL[name])                                    # for example 2 / 3
    assert func(Y_SMALL, P_SMALL, compute_ci=False) == expected
    assert EV.evaluate(Y_SMALL, P_SMALL, task="classification", metric=name,
                       compute_ci=False).estimate == expected
    value, _ = func(Y_SMALL, P_SMALL, method="bootstrap_percentile", n_resamples=100,
                    random_state=1)
    assert value == expected


@pytest.mark.parametrize("func,name,_inner", METRICS, ids=IDS)
def test_the_value_equals_the_grouped_function(func, name, _inner):
    grouped = infer_ci.binary_metric_ci(Y_SMALL, P_SMALL, name)
    assert func(Y_SMALL, P_SMALL, compute_ci=False) == grouped.estimate


@pytest.mark.parametrize("func,name,_inner", METRICS, ids=IDS)
def test_the_wilson_interval_is_unchanged(func, name, _inner):
    # values computed with infer-ci 0.3.0
    expected = {
        "precision": (0.2076596008020477, 0.9385080552796037),
        "npv": (0.646120088858883, 0.9851349055950829),
        "recall": (0.2076596008020477, 0.9385080552796037),
        "fpr": (0.014865094404917095, 0.35387991114111694),
        "specificity": (0.646120088858883, 0.9851349055950829),
    }[name]
    _, interval = func(Y_SMALL, P_SMALL)
    assert tuple(interval) == pytest.approx(expected, rel=1e-12)


# --- a zero denominator ------------------------------------------------------

def test_a_value_is_exact_and_zero_for_a_zero_denominator():
    zero = np.int64(0)
    assert binary_value("precision", np.int64(25), zero, zero, zero) == 1.0     # 25 of 25
    assert binary_value("precision", np.int64(2), np.int64(1), zero, zero) == 2 / 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")                               # no divide-by-zero warning
        assert binary_value("precision", zero, zero, np.int64(3), zero) == 0.0


@pytest.mark.parametrize("inner,y_true,y_pred", [
    (ppv_score_binomial_ci, [1, 0, 1], [0, 0, 0]),    # no positive predictions
    (npv_score_binomial_ci, [1, 0, 1], [1, 1, 1]),    # no negative predictions
    (tpr_score_binomial_ci, [0, 0, 0], [1, 0, 1]),    # no positive labels
    (fpr_score_binomial_ci, [1, 1, 1], [1, 0, 1]),    # no negative labels
    (tnr_score_binomial_ci, [1, 1, 1], [1, 0, 1]),
], ids=IDS)
def test_a_resample_with_a_zero_denominator_scores_zero(inner, y_true, y_pred):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = inner(np.array(y_true), np.array(y_pred), compute_ci=False)
    assert value == 0.0 and not math.isnan(value)


@pytest.mark.parametrize("func,name,_inner", METRICS, ids=IDS)
@pytest.mark.parametrize("method", ["bootstrap_bca", "bootstrap_percentile", "bootstrap_basic"])
def test_the_bootstrap_interval_is_a_number_when_resamples_hit_a_zero_denominator(
        func, name, _inner, method):
    # 3 positives in 15 rows: about 3% of the resamples have no positive label
    value, (lower, upper) = func(Y_SMALL, P_SMALL, method=method, n_resamples=500,
                                 random_state=1)
    assert not math.isnan(lower) and not math.isnan(upper)
    assert lower <= upper


def test_precision_and_recall_still_raise_on_the_full_data():
    with pytest.raises(ValueError, match="TP \\+ FP is 0"):
        infer_ci.ppv_score([1, 0, 1], [0, 0, 0])
    with pytest.raises(ValueError, match="TP \\+ FN is 0"):
        infer_ci.tpr_score([0, 0, 0], [1, 0, 1])


@pytest.mark.parametrize("func,y_true,y_pred", [
    (infer_ci.npv_score, [1, 0, 1], [1, 1, 1]),
    (infer_ci.fpr_score, [1, 1, 1], [1, 0, 1]),
    (infer_ci.tnr_score, [1, 1, 1], [1, 0, 1]),
], ids=["npv", "fpr", "specificity"])
def test_npv_fpr_and_tnr_have_no_value_on_the_full_data(func, y_true, y_pred):
    # Up to 0.3.0 this was 0.0 with a FutureWarning (INF-108).
    with pytest.warns(InferCIWarning, match="ZERO_DENOMINATOR"):
        value, (lower, upper) = func(y_true, y_pred)
    assert math.isnan(value) and math.isnan(lower) and math.isnan(upper)
    with pytest.warns(InferCIWarning, match="ZERO_DENOMINATOR"):
        assert math.isnan(func(y_true, y_pred, compute_ci=False))


ZERO = [("npv", [1, 0, 1], [1, 1, 1]), ("fpr", [1, 1, 1], [1, 0, 1]),
        ("specificity", [1, 1, 1], [1, 0, 1])]
ZERO_FUNCS = {"npv": infer_ci.npv_score, "fpr": infer_ci.fpr_score,
              "specificity": infer_ci.tnr_score}


@pytest.mark.parametrize("name,y_true,y_pred", ZERO, ids=[z[0] for z in ZERO])
@pytest.mark.parametrize("options", [
    {}, {"method": "wilson"}, {"method": "bootstrap_percentile", "n_resamples": 50, "seed": 1},
    {"compute_ci": False},
], ids=["default", "wilson", "bootstrap", "no interval"])
def test_evaluate_has_no_value_for_a_zero_denominator(name, y_true, y_pred, options):
    with pytest.warns(InferCIWarning, match="ZERO_DENOMINATOR") as caught:
        result = EV.evaluate(y_true, y_pred, task="classification", metric=name, **options)
    assert (result.estimate, result.ci_lower, result.ci_upper) == (None, None, None)
    assert result.warnings == ["ZERO_DENOMINATOR"]              # and not VALUE_UNDEFINED
    assert [w.message.code for w in caught
            if isinstance(w.message, InferCIWarning)] == ["ZERO_DENOMINATOR"]
    assert (result.n_resamples, result.seed) == (None, None)    # nothing was resampled
    assert result.metric == name and result.n == 3
    assert result.to_dict()["estimate"] is None
    value, (lower, upper) = result
    assert math.isnan(value) and math.isnan(lower) and math.isnan(upper)


@pytest.mark.parametrize("name,y_true,y_pred", ZERO, ids=[z[0] for z in ZERO])
@pytest.mark.parametrize("method", ["wilson", "bootstrap_bca"])
def test_a_direct_call_returns_a_result_with_no_value(name, y_true, y_pred, method):
    with pytest.warns(InferCIWarning, match="ZERO_DENOMINATOR"):
        result = ZERO_FUNCS[name](y_true, y_pred, method=method)
    assert isinstance(result, infer_ci.CIResult)
    assert (result.estimate, result.ci_lower, result.ci_upper) == (None, None, None)
    assert result.warnings == ["ZERO_DENOMINATOR"]
    assert (result.method, result.metric, result.n) == (method, name, 3)


@pytest.mark.parametrize("name,y_true,y_pred", ZERO, ids=[z[0] for z in ZERO])
def test_a_zero_denominator_is_the_same_as_in_the_grouped_function(name, y_true, y_pred):
    with pytest.warns(InferCIWarning):
        grouped = infer_ci.binary_metric_ci(y_true, y_pred, name, method="wilson")
    with pytest.warns(InferCIWarning):
        direct = ZERO_FUNCS[name](y_true, y_pred)
    assert grouped.estimate is None and direct.estimate is None
    assert "ZERO_DENOMINATOR" in grouped.warnings


def test_the_warning_points_at_the_callers_line():
    with pytest.warns(InferCIWarning, match="FP \\+ TN is 0") as caught:
        infer_ci.fpr_score([1, 1, 1], [1, 0, 1])
    assert caught[0].filename == __file__


def test_no_future_warning_is_left():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("ignore", InferCIWarning)
        infer_ci.npv_score([1, 0, 1], [1, 1, 1])


def test_a_zero_denominator_with_warnings_as_errors_is_a_runtime_error_in_evaluate():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="Error computing fpr with method wilson: "
                                               "ZERO_DENOMINATOR"):
            EV.evaluate([1, 1, 1], [1, 0, 1], task="classification", metric="fpr",
                        method="wilson")


# --- a perfect score with the bootstrap ---------------------------------------

@pytest.mark.parametrize("name", ["precision", "npv", "recall", "specificity"])
def test_bca_on_a_perfect_score_has_no_interval_and_says_so(name):
    # Up to 0.3.0 this was an interval two billionths wide, made by the 1e-7.
    with pytest.warns(InferCIWarning, match="INTERVAL_UNDEFINED"):
        result = EV.evaluate(Y_PERFECT, Y_PERFECT, task="classification", metric=name,
                             method="bootstrap_bca", n_resamples=300, seed=1)
    assert result.estimate == 1.0
    assert (result.ci_lower, result.ci_upper) == (None, None)
    assert result.warnings == ["INTERVAL_UNDEFINED"]


@pytest.mark.parametrize("name", ["precision", "npv", "recall", "specificity"])
def test_percentile_on_a_perfect_score_is_one_to_one(name):
    result = EV.evaluate(Y_PERFECT, Y_PERFECT, task="classification", metric=name,
                         method="bootstrap_percentile", n_resamples=300, seed=1)
    assert tuple(result) == (1.0, (1.0, 1.0)) and result.warnings == []
