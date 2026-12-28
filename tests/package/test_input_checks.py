"""Every metric function checks its arguments the same way (INF-122)."""
import subprocess
import sys
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import MetricEvaluator, bootstrap_ci, classification_report_with_ci, jackknife_ci

RNG = np.random.default_rng(3)
Y_TRUE = RNG.integers(0, 2, 60)
Y_PRED = np.where(RNG.random(60) < 0.8, Y_TRUE, 1 - Y_TRUE)
SCORES = np.clip(Y_TRUE * 0.4 + RNG.random(60) * 0.6, 0, 1)
VALUES = RNG.normal(10, 2, 60)
ESTIMATES = VALUES + RNG.normal(0, 1, 60)

BINARY = ["accuracy_score", "ppv_score", "npv_score", "tpr_score", "fpr_score", "tnr_score",
          "jaccard_score", "precision_score", "recall_score", "f1_score", "roc_auc_score"]
#: Every regression function that can be imported from infer_ci.
REGRESSION = [name for name in MetricEvaluator().regression_metrics if hasattr(infer_ci, name)] + ["r2_score"]
FAST = {"method": "bootstrap_percentile", "n_resamples": 60}


def data(name):
    if name in REGRESSION:
        return VALUES, ESTIMATES
    return Y_TRUE, SCORES if name == "roc_auc_score" else Y_PRED


def formula_method(name):
    return {"method": "jackknife"} if name in REGRESSION else {}


def call(name, **kwargs):
    if name == "adjusted_r2_score":
        # This function takes num_features before the data.
        return infer_ci.adjusted_r2_score(
            **{"num_features": 2, "y_true": VALUES, "y_pred": ESTIMATES, **kwargs})
    return getattr(infer_ci, name)(*data(name), **kwargs)


def same(first, second):
    return np.array_equal([first[0], *first[1]], [second[0], *second[1]])


# --- confidence_level ---

@pytest.mark.parametrize("level", [95, 1.5, 1, 0, -0.1, float("nan")])
@pytest.mark.parametrize("name", BINARY + REGRESSION)
def test_confidence_level_outside_0_and_1(name, level):
    for options in (formula_method(name), FAST):
        with pytest.raises(ValueError, match="between 0 and 1"):
            call(name, confidence_level=level, **options)


@pytest.mark.parametrize("level", ["0.95", None, True])
def test_confidence_level_must_be_a_number(level):
    with pytest.raises(TypeError, match="must be a number"):
        call("mae", confidence_level=level, **FAST)


def test_confidence_level_message_suggests_the_fraction():
    with pytest.raises(ValueError, match="pass 0.95"):
        call("accuracy_score", confidence_level=95)


@pytest.mark.parametrize("compute_ci", [True, False])
@pytest.mark.parametrize("task, metric, y", [
    ("classification", "accuracy", (Y_TRUE, Y_PRED)), ("regression", "mae", (VALUES, ESTIMATES))])
def test_confidence_level_through_evaluate(task, metric, y, compute_ci):
    with pytest.raises(ValueError, match="pass 0.95"):
        MetricEvaluator().evaluate(*y, task, metric, confidence_level=95, compute_ci=compute_ci)


def test_confidence_level_in_the_helpers():
    with pytest.raises(ValueError, match="pass 0.95"):
        classification_report_with_ci(Y_TRUE, Y_PRED, confidence_level=95)
    for function in (bootstrap_ci, jackknife_ci):
        with pytest.raises(ValueError, match="pass 0.95"):
            function(VALUES, ESTIMATES, lambda t, p: np.mean(t - p), confidence_level=95)


# --- unknown arguments ---

@pytest.mark.parametrize("name", BINARY + REGRESSION)
def test_ignored_unknown_argument_warns(name):
    options = formula_method(name)
    with pytest.warns(FutureWarning, match="'n_resample' is ignored. Did you mean 'n_resamples'") as record:
        result = call(name, n_resample=5, **options)
    # med_abs_err with the jackknife also warns about its interval
    record = [w for w in record if "JACKKNIFE_MEDIAN" not in str(w.message)]
    assert len(record) == 1
    assert record[0].filename == __file__
    assert same(result, call(name, **options))


@pytest.mark.parametrize("name", ["accuracy_score", "npv_score", "precision_score", "roc_auc_score"])
def test_unknown_argument_that_raised_still_raises(name):
    with pytest.raises(TypeError, match="n_resample"):
        call(name, n_resample=5, method="bootstrap_percentile")


@pytest.mark.parametrize("name", BINARY + REGRESSION)
def test_argument_of_another_metric_is_silent(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="JACKKNIFE_MEDIAN")  # about the interval
        call(name, n_resamples=50, random_state=1, num_features=2, **formula_method(name))


def test_unknown_argument_through_evaluate():
    with pytest.warns(FutureWarning, match="'foo' is ignored") as record:
        MetricEvaluator().evaluate(Y_TRUE, Y_PRED, "classification", "accuracy", "wilson", foo=1)
    assert [w.filename for w in record] == [__file__]


# --- seed ---

@pytest.mark.parametrize("name", BINARY + REGRESSION)
def test_seed_is_random_state(name):
    first = call(name, seed=5, **FAST)
    assert same(first, call(name, seed=5, **FAST))
    assert same(first, call(name, random_state=5, **FAST))
    assert not same(first, call(name, seed=6, **FAST))


@pytest.mark.parametrize("name", ["accuracy_score", "f1_score", "mae"])
def test_seed_and_random_state_together(name):
    with pytest.raises(ValueError, match="not both"):
        call(name, seed=5, random_state=5, **FAST)


# --- messages in place of assert ---

@pytest.mark.parametrize("name", BINARY)
def test_unknown_method(name):
    with pytest.raises(ValueError, match="Unknown method 'nope'"):
        call(name, method="nope")


@pytest.mark.parametrize("name", ["f1_score", "precision_score", "recall_score"])
def test_unknown_average(name):
    with pytest.raises(ValueError, match="average='weighted' is not supported"):
        call(name, average="weighted")


@pytest.mark.parametrize("labels, message", [
    (np.where(Y_TRUE == 1, "yes", "no"), "pass pos_label"),
    (np.where(Y_TRUE == 1, 1, -1), "pass pos_label"),
    (np.ones(60, dtype=int), "needs both classes"),
])
def test_auc_labels(labels, message):
    with pytest.raises(ValueError, match=message):
        infer_ci.roc_auc_score(labels, SCORES)


def test_checks_stay_with_python_O():
    code = ("import infer_ci\n"
            "for kwargs in ({'method': 'nope'}, {'confidence_level': 95}):\n"
            "    try:\n        infer_ci.accuracy_score([0, 1, 1], [0, 1, 0], **kwargs)\n"
            "    except ValueError:\n        print('ok')\n")
    done = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["ok", "ok"]
