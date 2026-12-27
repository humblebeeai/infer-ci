import json
import time
import warnings

import numpy as np
import pytest
from sklearn import metrics as skm

from infer_ci import ComparisonResult, InferCIWarning, compare_models
from infer_ci.classification._formulas import binary_metrics_from_counts
from infer_ci.classification.grouped import bootstrap_binary_metric
from infer_ci.intervals.bootstrap import iter_resample_indices, percentile_interval
from infer_ci.ci_warnings import LOW_VALID_RESAMPLES, SINGLE_CLASS, ZERO_DENOMINATOR

METRICS = ("accuracy", "precision", "recall", "f1")


def make_data(n=300, prevalence=0.2, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    a = np.where(rng.random(n) < 0.80, y, 1 - y)
    b = np.where(rng.random(n) < 0.88, y, 1 - y)
    return y, a, b


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InferCIWarning)
        return fn(*args, **kwargs)


@pytest.mark.parametrize("metric", METRICS)
def test_each_model_equals_the_single_model_engine_with_the_same_seed(metric):
    y, a, b = make_data()
    r = quiet(compare_models, y, a, b, metric=metric, n_resamples=999, seed=11)
    for pred, res in ((a, r.model_a), (b, r.model_b)):
        ref = bootstrap_binary_metric(y, pred, metric=metric, n_resamples=999, seed=11)
        assert res.estimate == pytest.approx(ref.estimate, abs=1e-15)
        assert (res.ci_lower, res.ci_upper) == pytest.approx((ref.ci_lower, ref.ci_upper), abs=1e-15)
        assert res.n_valid == ref.n_valid


def test_diff_uses_the_same_draws_for_both_models():
    # Two engine calls with the same seed and number of rows draw identically,
    # so B - A per resample equals the difference of the two distributions.
    y, a, b = make_data()
    A = bootstrap_binary_metric(y, a, metric="f1", n_resamples=999, seed=3).distribution
    B = bootstrap_binary_metric(y, b, metric="f1", n_resamples=999, seed=3).distribution
    r = quiet(compare_models, y, a, b, metric="f1", n_resamples=999, seed=3)
    lo, hi, n_valid = percentile_interval(B - A, 0.95)
    assert (r.diff.ci_lower, r.diff.ci_upper, r.diff.n_valid) == pytest.approx((lo, hi, n_valid))


def test_matches_a_naive_per_resample_loop():
    y, a, b = make_data(n=60, seed=5)
    r = quiet(compare_models, y, a, b, metric="recall", n_resamples=200, seed=9)
    diffs = []
    for chunk in iter_resample_indices(60, 200, 9):
        for idx in chunk:
            ra = skm.recall_score(y[idx], a[idx], zero_division=np.nan)
            rb = skm.recall_score(y[idx], b[idx], zero_division=np.nan)
            diffs.append(rb - ra)
    lo, hi, n_valid = percentile_interval(np.array(diffs), 0.95)
    assert r.diff.n_valid == n_valid
    assert (r.diff.ci_lower, r.diff.ci_upper) == pytest.approx((lo, hi), abs=1e-12)


@pytest.mark.parametrize("metric", METRICS)
def test_point_estimates_equal_sklearn(metric):
    y, a, b = make_data()
    sk = {"accuracy": skm.accuracy_score, "precision": skm.precision_score,
          "recall": skm.recall_score, "f1": skm.f1_score}[metric]
    r = quiet(compare_models, y, a, b, metric=metric, n_resamples=50, seed=0)
    assert r.model_a.estimate == pytest.approx(sk(y, a))
    assert r.model_b.estimate == pytest.approx(sk(y, b))
    assert r.diff.estimate == pytest.approx(sk(y, b) - sk(y, a))


def test_negative_difference_keeps_its_sign():
    y, a, b = make_data()
    r = quiet(compare_models, y, b, a, metric="accuracy", n_resamples=200, seed=0)
    assert r.diff.estimate < 0 and r.diff.ci_lower < 0


def test_identical_models_give_a_zero_difference():
    y, a, _ = make_data()
    r = quiet(compare_models, y, a, a, metric="f1", n_resamples=200, seed=0)
    assert r.diff.estimate == 0.0 and (r.diff.ci_lower, r.diff.ci_upper) == (0.0, 0.0)


def test_undefined_metric_for_one_model_gives_null_diff():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    a = np.array([0, 1, 0, 0, 1, 1, 1, 0])
    b = np.zeros(8, dtype=int)  # no positive predictions: precision is 0/0
    r = quiet(compare_models, y, a, b, metric="precision", n_resamples=300, seed=0)
    assert r.model_a.estimate is not None
    assert r.model_b.estimate is None and ZERO_DENOMINATOR in r.model_b.warnings
    assert r.diff.estimate is None and r.diff.ci_lower is None
    assert ZERO_DENOMINATOR in r.diff.warnings


def test_rare_positives_give_low_valid_resamples_but_keep_estimates():
    y = np.array([1] + [0] * 19)
    a = y.copy()
    b = np.array([1, 1] + [0] * 18)
    r = quiet(compare_models, y, a, b, metric="recall", n_resamples=500, seed=1)
    assert r.diff.estimate == 0.0
    assert r.diff.ci_lower is None and LOW_VALID_RESAMPLES in r.diff.warnings
    assert r.diff.n_valid < 0.9 * 500


def test_single_class_y_true_is_flagged_on_every_result():
    y = np.zeros(10, dtype=int)
    a = np.array([0, 1] * 5)
    r = quiet(compare_models, y, a, a, metric="accuracy", n_resamples=50, seed=0)
    for res in (r.model_a, r.model_b, r.diff):
        assert SINGLE_CLASS in res.warnings


def test_each_warning_is_emitted_once():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    b = np.zeros(8, dtype=int)
    with pytest.warns(InferCIWarning) as record:
        compare_models(y, y, b, metric="precision", n_resamples=100, seed=0)
    codes = [w.message.code for w in record]
    assert codes.count(ZERO_DENOMINATOR) == 1


def test_groups_resample_whole_groups_and_stay_reproducible():
    y, a, b = make_data(n=400, seed=2)
    groups = np.repeat(np.arange(40), 10)
    r1 = quiet(compare_models, y, a, b, metric="f1", n_resamples=500, seed=4, groups=groups)
    r2 = quiet(compare_models, y, a, b, metric="f1", n_resamples=500, seed=4, groups=groups,
               chunk_size=37)
    rows = quiet(compare_models, y, a, b, metric="f1", n_resamples=500, seed=4)
    assert r1.diff.to_dict() == r2.diff.to_dict()
    assert r1.diff.estimate == rows.diff.estimate
    assert (r1.diff.ci_lower, r1.diff.ci_upper) != (rows.diff.ci_lower, rows.diff.ci_upper)


def test_string_labels_with_pos_label():
    y, a, b = make_data()
    lab = np.array(["normal", "defect"])
    r = quiet(compare_models, lab[y], lab[a], lab[b], metric="recall",
              n_resamples=100, seed=0, pos_label="defect")
    ref = quiet(compare_models, y, a, b, metric="recall", n_resamples=100, seed=0)
    assert r.diff.to_dict()["ci_lower"] == ref.diff.to_dict()["ci_lower"]
    assert r.to_dict()["pos_label"] == "defect"


def test_seed_is_recorded_when_not_given():
    y, a, b = make_data()
    r = quiet(compare_models, y, a, b, n_resamples=50)
    assert r.model_a.seed == r.model_b.seed == r.diff.seed
    assert 0 <= r.diff.seed < 2 ** 32


def test_to_dict_is_json_ready_with_null():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    b = np.zeros(8, dtype=int)
    r = quiet(compare_models, y, y, b, metric="precision", n_resamples=100, seed=0)
    d = r.to_dict()
    assert set(d) == {"metric", "pos_label", "difference", "model_a", "model_b", "diff"}
    text = json.dumps(d, allow_nan=False)
    assert '"estimate": null' in text
    assert d["diff"]["difference"] == "model_b - model_a"
    assert d["model_a"]["n_resamples"] == 100 and d["model_a"]["seed"] == 0


@pytest.mark.parametrize("bad, match", [
    (dict(metric="auc"), "unknown metric"),
    (dict(confidence=1.0), "confidence"),
    (dict(n_resamples=0), "n_resamples"),
    (dict(pos_label=2), "pos_label"),
])
def test_invalid_arguments_raise(bad, match):
    y, a, b = make_data(n=20)
    with pytest.raises(ValueError, match=match):
        compare_models(y, a, b, **{"n_resamples": 10, "seed": 0, **bad})


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="equal length"):
        compare_models([0, 1, 0], [0, 1], [0, 1, 1], n_resamples=10, seed=0)
    with pytest.raises(ValueError, match="at most two labels"):
        compare_models([0, 1, 0], [0, 1, 0], [0, 2, 1], n_resamples=10, seed=0)
    with pytest.raises(ValueError, match="not be empty"):
        compare_models([], [], [], n_resamples=10, seed=0)


def test_returns_a_comparison_result():
    y, a, b = make_data(n=30)
    assert isinstance(quiet(compare_models, y, a, b, n_resamples=10, seed=0), ComparisonResult)


@pytest.mark.slow
def test_runtime_10k_rows_9999_resamples_four_metrics_under_60s():
    y, a, b = make_data(n=10_000, prevalence=0.07, seed=8)
    start = time.perf_counter()
    for metric in METRICS:
        quiet(compare_models, y, a, b, metric=metric, n_resamples=9999, seed=42)
    assert time.perf_counter() - start < 60
