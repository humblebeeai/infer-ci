"""Problems found in the review of ``dev`` before 0.4.0 (INF-124)."""

import math
import os
import warnings

import numpy as np
import pandas as pd
import pytest

import infer_ci
from infer_ci import MetricEvaluator, classification_report_with_ci

BINARY_TRUE = np.array([0, 1] * 20)
BINARY_PRED = np.array([0, 1] * 15 + [1, 0] * 5)
MULTI_TRUE = np.array([0, 1, 2] * 10)
MULTI_PRED = np.array([0, 1, 1] * 5 + [0, 1, 2] * 5)
RNG = np.random.default_rng(0)
REG_TRUE = np.abs(RNG.normal(10, 2, 30))
REG_PRED = REG_TRUE + 0.5 * RNG.random(30)
FAST = {"method": "bootstrap_percentile", "n_resamples": 50, "random_state": 1}

CLASSIFICATION = ["accuracy_score", "ppv_score", "npv_score", "tpr_score", "fpr_score", "tnr_score",
                  "f1_score", "precision_score", "recall_score", "jaccard_score", "roc_auc_score"]
REGRESSION = ["mae", "mse", "rmse", "r2_score", "mape", "huber_loss", "med_abs_err", "exp_var_score",
              "rmse_log", "mean_bia_dev", "sym_mean_abs_per_error"]


def evaluate(y_true, y_pred, task, metric, method=None, **kwargs):
    return MetricEvaluator().evaluate(y_true, y_pred, task, metric, method, **kwargs)


# --- classification report ---

def test_report_uses_the_confidence_level_everywhere():
    wide = classification_report_with_ci(MULTI_TRUE, MULTI_PRED, confidence_level=0.99, round_ndigits=8)
    narrow = classification_report_with_ci(MULTI_TRUE, MULTI_PRED, confidence_level=0.5, round_ndigits=8)
    compared = 0
    for column in ("Precision CI", "Recall CI", "F1-Score CI"):
        for (a, b), (c, d) in zip(wide[column], narrow[column]):
            if d > c:
                assert b - a > d - c
                compared += 1
    assert compared > 10
    expected = infer_ci.precision_score(MULTI_TRUE, MULTI_PRED, 0.5, average="micro")[1]
    row = narrow[narrow["Class"] == "micro"].iloc[0]
    assert row["Precision CI"] == pytest.approx(expected)


def test_report_with_a_class_that_is_never_predicted():
    with pytest.warns(infer_ci.InferCIWarning, match="EMPTY_CLASS|counts as 0"):
        report = classification_report_with_ci([0, 1, 2, 2], [0, 1, 1, 1])
    row = report[report["Class"] == "Class 2"].iloc[0]
    assert math.isnan(row["Precision"]) and np.isnan(row["Precision CI"]).all()
    assert row["Recall"] == 0 and row["F1-Score"] == 0 and row["Support"] == 2


def test_report_shows_a_class_that_is_only_predicted():
    with pytest.warns(infer_ci.InferCIWarning):
        report = classification_report_with_ci([0, 1, 0, 1], [0, 1, 2, 1], numerical_to_label_map={0: "a", 1: "b"})
    assert list(report["Class"]) == ["a", "b", "Class 2", "micro", "macro"]
    row = report.iloc[2]
    assert row["Precision"] == 0 and math.isnan(row["Recall"]) and row["Support"] == 0


def test_report_still_needs_a_name_for_every_true_class():
    with pytest.raises(ValueError, match="Missing labels"):
        classification_report_with_ci([0, 1], [0, 1], numerical_to_label_map={0: "a"})


# --- length ---

@pytest.mark.parametrize("name", CLASSIFICATION)
@pytest.mark.parametrize("compute_ci", [True, False])
def test_classification_length(name, compute_ci):
    with pytest.raises(ValueError, match="same length, but they have 3 and 1 rows"):
        getattr(infer_ci, name)([1, 0, 1], [1], compute_ci=compute_ci)


@pytest.mark.parametrize("name", REGRESSION)
def test_regression_length(name):
    with pytest.raises(ValueError, match="same length, but they have 3 and 1 rows"):
        getattr(infer_ci, name)([1.0, 2.0, 3.0], [1.0], compute_ci=False)


@pytest.mark.parametrize("metric", ["p95_abs_err", "median_err"])
def test_continuous_length(metric):
    with pytest.raises(ValueError, match="equal length"):
        evaluate([1.0, 2.0, 3.0], [1.0], "regression", metric)


def test_a_single_number_as_baseline_still_works():
    expected = np.abs(REG_TRUE - REG_TRUE.mean()).mean()
    assert infer_ci.mae(REG_TRUE, REG_TRUE.mean(), compute_ci=False) == pytest.approx(expected)


# --- method names ---

@pytest.mark.parametrize("name", ["f1_score", "precision_score", "recall_score"])
@pytest.mark.parametrize("average", ["micro", "macro", "binary"])
def test_unknown_method_of_an_average(name, average):
    with pytest.raises(ValueError, match="Unknown method 'nope'"):
        getattr(infer_ci, name)(BINARY_TRUE, BINARY_PRED, average=average, method="nope")


@pytest.mark.parametrize("name", ["f1_score", "precision_score", "recall_score"])
@pytest.mark.parametrize("average", ["micro", "macro"])
def test_ignored_method_warns_and_changes_nothing(name, average):
    func = getattr(infer_ci, name)
    with pytest.warns(UserWarning, match=f"method='wilson' is ignored for {average}") as record:
        result = func(MULTI_TRUE, MULTI_PRED, average=average, method="wilson")
    assert [w.filename for w in record] == [__file__]
    assert result == func(MULTI_TRUE, MULTI_PRED, average=average)


@pytest.mark.parametrize("metric, data, asked, used", [
    ("f1", "binary", "wilson", "takahashi"),
    ("f1", "multi", "wilson", "takahashi"),
    ("precision_takahashi", "multi", "wilson", "takahashi"),
    ("recall_takahashi", "multi", "takahashi", "takahashi"),
    ("precision_takahashi", "binary", "takahashi", "wilson"),
    ("recall_takahashi", "binary", "beta", "beta"),
    ("f1", "multi", "bootstrap_percentile", "bootstrap_percentile"),
])
def test_result_records_the_method_that_was_used(metric, data, asked, used):
    pair = (BINARY_TRUE, BINARY_PRED) if data == "binary" else (MULTI_TRUE, MULTI_PRED)
    kwargs = {"n_resamples": 50, "seed": 1} if asked.startswith("bootstrap") else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert evaluate(*pair, "classification", metric, asked, **kwargs).method == used


def test_recorded_method_with_pos_label():
    labels = np.where(BINARY_TRUE == 1, "yes", "no"), np.where(BINARY_PRED == 1, "yes", "no")
    result = evaluate(*labels, "classification", "precision_takahashi", "takahashi", pos_label="yes")
    assert result.method == "wilson"


# --- zero denominator ---

ZERO = {"npv_score": ([1, 0, 1], [1, 1, 1]), "fpr_score": ([1, 1, 1], [1, 0, 1]), "tnr_score": ([1, 1, 1], [1, 0, 1])}


@pytest.mark.parametrize("name", ZERO)
def test_arguments_are_checked_with_a_zero_denominator(name):
    func = getattr(infer_ci, name)
    with pytest.raises(ValueError, match="Unknown method 'nope'"):
        func(*ZERO[name], method="nope")
    with pytest.raises(TypeError, match="n_resample"):
        func(*ZERO[name], method="bootstrap_bca", n_resample=100)
    with pytest.warns(infer_ci.InferCIWarning) as record:
        result = func(*ZERO[name], method="bootstrap_bca", n_resamples=100, seed=1)
    assert result.estimate is None
    assert [w.filename for w in record] == [__file__]


# --- columns and object data ---

@pytest.mark.parametrize("metric", ["p95_abs_err", "median_err", "mae"])
@pytest.mark.parametrize("columns", [(True, False), (False, True), (True, True)])
def test_one_column_input(metric, columns):
    groups = np.repeat(np.arange(10), 3)
    options = {"method": "bootstrap_percentile", "n_resamples": 50, "seed": 1}
    pair = [x.reshape(-1, 1) if column else x for x, column in zip((REG_TRUE, REG_PRED), columns)]
    for grouping in ({}, {"groups": groups}, {"groups": groups.reshape(-1, 1)}):
        flat = {k: v.ravel() for k, v in grouping.items()}
        assert (evaluate(*pair, "regression", metric, **options, **grouping)
                == evaluate(REG_TRUE, REG_PRED, "regression", metric, **options, **flat))


def test_two_columns_of_groups_raise():
    with pytest.raises(ValueError):
        evaluate(REG_TRUE, REG_PRED, "regression", "mae", groups=np.zeros((30, 2)))


def test_constant_object_data_gives_the_clear_error():
    with pytest.raises(ValueError, match="same"):
        infer_ci.r2_score(pd.Series([2, 2, 2], dtype=object), [1.0, 2.0, 3.0], compute_ci=False)


# --- where warnings point ---

def test_module_filter_works_for_a_warning_of_another_library():
    # BCa on equal values makes scipy warn.
    y = [1] * 20
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        evaluate(y, y, "classification", "accuracy", "bootstrap_bca", n_resamples=50, seed=1)
    if not any("scipy" in w.filename for w in record):
        pytest.skip("this scipy version gives no warning here")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", module="scipy")
        evaluate(y, y, "classification", "accuracy", "bootstrap_bca", n_resamples=50, seed=1)
    assert not any("scipy" in w.filename for w in record)


@pytest.mark.parametrize("namespace", [{}, {"__name__": "__main__"}])
def test_warnings_are_shown_in_a_notebook_cell(namespace):
    # The code of a cell has a file name that belongs to no module.
    cell = ("from infer_ci import MetricEvaluator\n"
            "MetricEvaluator().evaluate([0, 1] * 9, [0, 1] * 9, 'classification', 'f1', 'wilson')\n"
            "MetricEvaluator().evaluate([1.0, 1.0, 2.0], [1.0, 1.1, 2.1], 'regression', 'r2',\n"
            "                           'bootstrap_percentile', n_resamples=50, seed=1)\n")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        exec(compile(cell, "/tmp/ipykernel_1/123.py", "exec"), dict(namespace))
    shown = [(w.filename, w.lineno) for w in record if "infer" not in w.filename]
    assert ("/tmp/ipykernel_1/123.py", 2) in shown
    assert any("LOW_VALID_RESAMPLES" in str(w.message) or getattr(w.message, "code", "") == "LOW_VALID_RESAMPLES"
               for w in record)


def test_low_valid_resamples_points_at_the_caller():
    with pytest.warns(infer_ci.InferCIWarning) as record:
        infer_ci.r2_score([1.0, 1.0, 2.0], [1.0, 1.1, 2.1], **FAST)
    assert {w.filename for w in record if issubclass(w.category, infer_ci.InferCIWarning)} == {__file__}


def test_empty_class_points_at_the_caller():
    with pytest.warns(infer_ci.InferCIWarning) as record:
        infer_ci.precision_score([0, 1, 2, 2], [0, 1, 1, 1], average="macro")
    assert [w.filename for w in record] == [__file__]


# --- plots ---

@pytest.fixture
def titles(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.chdir(tmp_path)
    seen = []
    original = plt.savefig

    def savefig(path, *args, **kwargs):
        axes = plt.gca()
        seen.append(axes.get_title() + " ".join(axes.get_legend_handles_labels()[1]))
        kwargs["dpi"] = 20
        return original(path, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", savefig)
    return seen


def test_every_plot_has_its_own_name_and_file(titles):
    metrics = ["huber_loss", "med_abs_err", "exp_var_score", "rmse_log", "mean_bia_dev", "sym_mean_abs_per_error"]
    results = MetricEvaluator().evaluate_multiple(REG_TRUE, REG_PRED, "regression", metrics, plot=True, **FAST)
    paths = [results[m].extra["plot_path"] for m in metrics]
    assert len(set(paths)) == len(metrics)
    for metric, path in zip(metrics, paths):
        assert os.path.exists(path)
        assert os.path.basename(path).startswith(metric + "_")


def test_same_plot_twice_keeps_both_files(titles):
    paths = {evaluate(REG_TRUE, REG_PRED, "regression", "mae", plot=True, **FAST).extra["plot_path"] for _ in range(3)}
    assert len(paths) == 3 and all(os.path.exists(p) for p in paths)


@pytest.mark.parametrize("level, text", [(0.9, "90%"), (0.995, "99.5%")])
def test_plot_shows_the_confidence_level(titles, level, text):
    evaluate(REG_TRUE, REG_PRED, "regression", "mae", plot=True, confidence_level=level, **FAST)
    assert text in titles[0] and "95% " not in titles[0].replace("99.5% ", "")


def test_detection_seed_is_checked():
    with pytest.raises(ValueError, match="seed"):
        evaluate("nowhere", [], "detection", "map50", seed=-1)
