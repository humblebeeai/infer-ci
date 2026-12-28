"""Regression metrics on data where they are undefined, on columns and on integers (INF-105)."""

import math
import pickle
import warnings

import numpy as np
import pytest
from scipy.stats import bootstrap

import infer_ci
from infer_ci import InferCIWarning, MetricEvaluator
from infer_ci.intervals.bootstrap import (
    ResampledTuple, _leave_one_out, bootstrap_ci, interval_from_resamples)
from infer_ci.regression._shared import is_constant, regression_arrays

EV = MetricEvaluator()

RNG = np.random.default_rng(0)
Y = RNG.normal(10, 2, 40)
P = Y + RNG.normal(0, 1, 40)

BOOT = dict(method="bootstrap_percentile", n_resamples=200, random_state=1)

# the data of the issue: MAPE was 8333333333333334.0 in 0.3.0
Y_ZERO = [0.0, 2, 3, 4, 5, 6] * 5
P_ZERO = [0.5, 2, 3, 4, 5, 7] * 5

Y_CONSTANT = [3.0] * 20
P_CONSTANT = list(np.linspace(2, 4, 20))

VARIATION = {
    "r2": infer_ci.r2_score,
    "exp_var_score": infer_ci.exp_var_score,
    "adjusted_r2_score": lambda y, p, **kw: infer_ci.adjusted_r2_score(2, y, p, **kw),
}

# 6 of 10 y_true are equal: about 0.6% of the resamples hold one value only
Y_FEW = np.array([1.0] * 6 + [2.0] * 4)
P_FEW = np.array([1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 1.8, 2.1, 2.2, 1.9])

# 4 of 5 are equal: about a third of the resamples hold one value only
Y_MOST = [1.0, 1, 1, 1, 2]
P_MOST = [1.1, 0.9, 1.0, 1.2, 1.8]


def silent(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


# --- undefined on the full data ------------------------------------------------

@pytest.mark.parametrize("options", [BOOT, {"method": "jackknife"}, {"compute_ci": False}],
                         ids=["bootstrap", "jackknife", "no interval"])
def test_mape_with_a_zero_in_y_true_raises(options):
    with pytest.raises(ValueError, match=r"MAPE is undefined when y_true contains 0 "
                                         r"\(5 of 30 values are 0\)"):
        infer_ci.mape(Y_ZERO, P_ZERO, **options)


def test_mape_with_a_zero_raises_through_evaluate():
    with pytest.raises(RuntimeError, match="Error computing mape with method bootstrap_bca: "
                                           "MAPE is undefined when y_true contains 0"):
        EV.evaluate(Y_ZERO, P_ZERO, task="regression", metric="mape")
    with pytest.raises(RuntimeError, match="MAPE is undefined"):
        EV.evaluate(Y_ZERO, P_ZERO, task="regression", metric="mape", compute_ci=False)


def test_mape_with_a_zero_only_in_y_pred_is_fine():
    assert infer_ci.mape([1.0, 2.0], [0.0, 2.0], compute_ci=False) == 50.0


def test_mape_is_the_exact_division():
    assert infer_ci.mape([4.0, 5.0], [3.0, 6.0], compute_ci=False) == (25.0 + 20.0) / 2
    assert infer_ci.mape([-4.0, 5.0], [-3.0, 6.0], compute_ci=False) == (25.0 + 20.0) / 2


@pytest.mark.parametrize("name", list(VARIATION))
@pytest.mark.parametrize("options", [BOOT, {"method": "jackknife"}, {"compute_ci": False}],
                         ids=["bootstrap", "jackknife", "no interval"])
def test_constant_y_true_raises(name, options):
    with pytest.raises(ValueError, match=r"is undefined when every value in y_true is the same "
                                         r"\(3\.0\)"):
        VARIATION[name](Y_CONSTANT, P_CONSTANT, **options)


@pytest.mark.parametrize("name", list(VARIATION))
def test_constant_y_true_raises_even_for_a_perfect_prediction(name):
    # Up to 0.3.0 this was 1.0, and any other prediction a number near -1e15.
    with pytest.raises(ValueError, match="every value in y_true is the same"):
        VARIATION[name](Y_CONSTANT, Y_CONSTANT, compute_ci=False)


def test_constant_y_true_is_found_where_the_variance_is_not_exactly_zero():
    y_true = [0.1] * 7                      # np.var([0.1] * 7) is 1.9e-34, not 0
    assert np.var(y_true) != 0 and is_constant(y_true)
    with pytest.raises(ValueError, match="every value in y_true is the same"):
        infer_ci.r2_score(y_true, [0.1, 0.2, 0.1, 0.3, 0.1, 0.1, 0.2], compute_ci=False)


@pytest.mark.parametrize("metric", ["r2", "exp_var_score"])
def test_constant_y_true_raises_through_evaluate(metric):
    with pytest.raises(RuntimeError, match=f"Error computing {metric} with method "
                                           "bootstrap_bca: .* is undefined when every value"):
        EV.evaluate(Y_CONSTANT, P_CONSTANT, task="regression", metric=metric)


def test_a_constant_prediction_is_fine():
    assert infer_ci.r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], compute_ci=False) == 0.0


# --- the values without the 1e-15 ----------------------------------------------

def test_r2_and_explained_variance_are_the_exact_division():
    y_true, y_pred = [1.0, 2.0, 3.0], [1.0, 2.0, 4.0]
    assert infer_ci.r2_score(y_true, y_pred, compute_ci=False) == 1 - 1 / 2
    assert infer_ci.exp_var_score(y_true, y_pred, compute_ci=False) == pytest.approx(
        1 - np.var([0, 0, -1.0]) / np.var(y_true), rel=1e-15)
    assert infer_ci.r2_score(y_true, y_true, compute_ci=False) == 1.0


def test_adjusted_r2_is_the_exact_formula():
    r2 = infer_ci.r2_score(Y, P, compute_ci=False)
    assert infer_ci.adjusted_r2_score(3, Y, P, compute_ci=False) == pytest.approx(
        1 - (1 - r2) * 39 / 36, rel=1e-15)


@pytest.mark.parametrize("name", ["r2_score", "exp_var_score", "mape", "sym_mean_abs_per_error"])
def test_values_on_ordinary_data_move_only_in_the_last_digits(name):
    # values computed with infer-ci 0.3.0
    expected = {"r2_score": 0.4904172468592236, "exp_var_score": 0.5270068387890174,
                "mape": 9.663369430316058, "sym_mean_abs_per_error": 9.454355811840067}[name]
    assert getattr(infer_ci, name)(Y, P, compute_ci=False) == pytest.approx(expected, rel=1e-13)


def test_smape_counts_a_row_of_two_zeros_as_no_error():
    assert infer_ci.sym_mean_abs_per_error([0, 0, 1, 2.0], [0, 0, 1, 3.0],
                                           compute_ci=False) == 10.0
    assert infer_ci.sym_mean_abs_per_error([0, 0.0], [0, 0.0], compute_ci=False) == 0.0
    assert infer_ci.sym_mean_abs_per_error([0.0, 1.0], [2.0, 1.0], compute_ci=False) == 100.0


def test_smape_keeps_nan_for_missing_values():
    assert math.isnan(silent(infer_ci.sym_mean_abs_per_error, [np.nan, 1.0], [1.0, 1.0],
                             compute_ci=False))


# --- undefined resamples --------------------------------------------------------

@pytest.mark.parametrize("method", ["bootstrap_percentile", "bootstrap_basic", "bootstrap_bca"])
@pytest.mark.parametrize("func", [infer_ci.r2_score, infer_ci.exp_var_score],
                         ids=["r2", "exp_var"])
def test_undefined_resamples_are_dropped_and_counted(func, method):
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # no warning: enough resamples are defined
        result = func(Y_FEW, P_FEW, method=method, n_resamples=2000, random_state=1)
    value, (lower, upper) = result
    assert isinstance(result, ResampledTuple)
    assert result.n_resamples == 2000 and 1900 <= result.n_valid < 2000
    assert -5 < lower < value < upper < 5              # 0.3.0: a bound near -1e14 or +1e14


def test_the_interval_of_the_kept_resamples_is_the_percentile_of_them():
    value, (lower, upper), samples = bootstrap_ci(
        Y_FEW, P_FEW, lambda a, b: silent(infer_ci.r2_score, a, b, compute_ci=False)
        if not is_constant(a) else np.nan,
        n_resamples=2000, method="bootstrap_percentile", random_state=1, return_samples=True,
        show_progress=False, drop_undefined=True)
    assert not np.isnan(samples).any() and samples.size < 2000
    assert (lower, upper) == tuple(np.percentile(samples, [2.5, 97.5]))


def test_evaluate_records_n_valid():
    result = EV.evaluate(Y_FEW, P_FEW, task="regression", metric="r2",
                         method="bootstrap_percentile", n_resamples=2000, seed=1)
    assert result.n_resamples == 2000 and 1900 <= result.n_valid < 2000
    assert result.warnings == [] and result.ci_lower is not None
    assert result.to_dict()["n_valid"] == result.n_valid


def test_n_valid_is_not_recorded_when_nothing_was_dropped():
    result = EV.evaluate(Y, P, task="regression", metric="r2", method="bootstrap_percentile",
                         n_resamples=200, seed=1)
    assert result.n_valid is None
    assert type(infer_ci.r2_score(Y, P, **BOOT)) is tuple


@pytest.mark.parametrize("method", ["bootstrap_percentile", "bootstrap_basic", "bootstrap_bca"])
def test_too_many_undefined_resamples_give_no_interval(method):
    with pytest.warns(InferCIWarning, match="LOW_VALID_RESAMPLES: The metric was undefined on"):
        value, (lower, upper) = infer_ci.r2_score(Y_MOST, P_MOST, method=method,
                                                  n_resamples=300, random_state=1)
    assert value == pytest.approx(0.875) and math.isnan(lower) and math.isnan(upper)


def test_too_many_undefined_resamples_through_evaluate():
    with pytest.warns(InferCIWarning, match="LOW_VALID_RESAMPLES"):
        result = EV.evaluate(Y_MOST, P_MOST, task="regression", metric="r2",
                             method="bootstrap_percentile", n_resamples=300, seed=1)
    assert result.estimate == pytest.approx(0.875)
    assert (result.ci_lower, result.ci_upper) == (None, None)
    assert result.warnings == ["LOW_VALID_RESAMPLES"]       # and not INTERVAL_UNDEFINED
    assert result.n_valid < 0.9 * 300


def test_the_jackknife_has_no_interval_when_leaving_a_row_out_is_undefined():
    value, (lower, upper) = silent(infer_ci.r2_score, Y_MOST, P_MOST, method="jackknife")
    assert value == pytest.approx(0.875) and math.isnan(lower) and math.isnan(upper)
    result = silent(EV.evaluate, Y_MOST, P_MOST, task="regression", metric="r2",
                    method="jackknife")
    assert result.warnings == ["INTERVAL_UNDEFINED"]


def test_a_plot_is_drawn_from_the_kept_resamples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = silent(infer_ci.r2_score, Y_FEW, P_FEW, method="bootstrap_percentile",
                    n_resamples=2000, random_state=1, plot=True)
    assert isinstance(result, ResampledTuple) and len(result) == 3
    assert result.n_valid < 2000


def test_missing_values_are_not_treated_as_undefined_resamples():
    # NaN in the data: there is no value, so no resample is dropped.
    y_true = Y.copy()
    y_true[3] = np.nan
    result = silent(infer_ci.r2_score, y_true, P, **BOOT)
    assert type(result) is tuple and math.isnan(result[0])


def test_other_metrics_keep_scipys_interval_by_default():
    def sometimes_undefined(a, b):
        return np.nan if is_constant(a) else float(np.mean(a - b))
    value, (lower, upper) = silent(bootstrap_ci, Y_FEW, P_FEW, sometimes_undefined,
                                   n_resamples=2000, method="bootstrap_percentile",
                                   random_state=1, show_progress=False)
    assert math.isnan(lower) and math.isnan(upper)


@pytest.mark.parametrize("method", ["bootstrap_percentile", "bootstrap_basic", "bootstrap_bca"])
@pytest.mark.parametrize("confidence", [0.9, 0.95])
def test_the_interval_formulas_are_scipys(method, confidence):
    def r2(a, b):
        return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
    reference = bootstrap((np.arange(len(Y)),), statistic=lambda i: r2(Y[i], P[i]),
                          n_resamples=999, confidence_level=confidence,
                          method=method.split("_")[1], random_state=5, vectorized=False)
    interval = interval_from_resamples(
        np.asarray(reference.bootstrap_distribution), r2(Y, P), method, confidence,
        lambda: _leave_one_out(Y, P, r2))
    assert interval == pytest.approx(
        (reference.confidence_interval.low, reference.confidence_interval.high), rel=1e-12)


def test_a_resampled_tuple_is_a_tuple_and_survives_pickle():
    result = ResampledTuple((0.5, (0.1, 0.9)), 100, 97)
    assert result == (0.5, (0.1, 0.9)) and isinstance(result, tuple)
    copy = pickle.loads(pickle.dumps(result))
    assert copy == result and (copy.n_resamples, copy.n_valid) == (100, 97)


@pytest.mark.parametrize("drop_undefined", [False, True])
def test_a_warning_is_not_lost_when_the_metric_raises(drop_undefined):
    def failing(a, b):
        warnings.warn("said before the error", RuntimeWarning)
        raise ValueError("the error")
    with pytest.warns(RuntimeWarning, match="said before the error"):
        with pytest.raises(ValueError, match="the error"):
            bootstrap_ci(Y, P, failing, n_resamples=20, random_state=1, show_progress=False,
                         drop_undefined=drop_undefined)


def test_a_warning_from_every_resample_is_shown_once():
    # log1p(-3) is undefined, and most resamples hold that row
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        infer_ci.rmse_log([1.0, 2, 3, 4, 5, -3], [1.0, 2, 3, 4, 6, 2], **BOOT)
    assert 1 <= len([w for w in caught if "log1p" in str(w.message)]) <= 2


# --- columns ---------------------------------------------------------------------

METRICS = ["mae", "mse", "rmse", "r2_score", "mape", "exp_var_score", "med_abs_err",
           "mean_bia_dev", "huber_loss", "rmse_log", "sym_mean_abs_per_error"]


@pytest.mark.parametrize("name", METRICS)
@pytest.mark.parametrize("true_is_column,pred_is_column",
                         [(True, True), (True, False), (False, True)])
def test_a_column_gives_the_same_value_as_a_flat_array(name, true_is_column, pred_is_column):
    func = getattr(infer_ci, name)
    y_true = Y.reshape(-1, 1) if true_is_column else Y
    y_pred = P.reshape(-1, 1) if pred_is_column else P
    assert func(y_true, y_pred, compute_ci=False) == func(Y, P, compute_ci=False)


def test_a_column_against_a_flat_array_is_not_broadcast():
    # Up to 0.3.0 every row was paired with every row: an MAE of 1.90 for 0.96.
    assert infer_ci.mae(Y.reshape(-1, 1), P, compute_ci=False) == np.mean(np.abs(Y - P))
    value, interval = infer_ci.mae(Y.reshape(-1, 1), P, **BOOT)
    assert (value, tuple(interval)) == (lambda r: (r[0], tuple(r[1])))(infer_ci.mae(Y, P, **BOOT))
    result = EV.evaluate(Y.reshape(-1, 1), P, task="regression", metric="mae",
                         method="bootstrap_percentile", n_resamples=200, seed=1)
    assert result.estimate == np.mean(np.abs(Y - P))


def test_boxes_with_four_columns_are_left_alone():
    y_true, y_pred = regression_arrays(np.ones((5, 4)), np.ones((5, 4)))
    assert y_true.shape == y_pred.shape == (5, 4)


# --- integers ----------------------------------------------------------------------

U_TRUE = np.array([10, 200, 30, 250, 5], dtype=np.uint8)
U_PRED = np.array([20, 180, 60, 240, 9], dtype=np.uint8)
I_TRUE = np.array([100, -100, 50, 120, -90], dtype=np.int8)
I_PRED = np.array([-100, 100, 40, -120, 90], dtype=np.int8)


@pytest.mark.parametrize("name", ["mae", "mse", "rmse", "r2_score", "mape", "mean_bia_dev",
                                  "med_abs_err", "huber_loss", "exp_var_score"])
@pytest.mark.parametrize("y_true,y_pred", [(U_TRUE, U_PRED), (I_TRUE, I_PRED)],
                         ids=["uint8", "int8"])
def test_small_integers_give_the_value_of_the_same_numbers_as_floats(name, y_true, y_pred):
    func = getattr(infer_ci, name)
    assert func(y_true, y_pred, compute_ci=False) == func(
        y_true.astype(float), y_pred.astype(float), compute_ci=False)


def test_uint8_does_not_wrap_around():
    # 10 - 20 is 246 in uint8: 0.3.0 returned an MAE of 150.8 here.
    assert infer_ci.mae(U_TRUE, U_PRED, compute_ci=False) == 14.8
    assert infer_ci.mse(I_TRUE, I_PRED, compute_ci=False) == 34020.0


def test_integers_in_a_bootstrap_are_floats_too():
    value, interval = infer_ci.mae(U_TRUE, U_PRED, **BOOT)
    expected = infer_ci.mae(U_TRUE.astype(float), U_PRED.astype(float), **BOOT)
    assert (value, tuple(interval)) == (expected[0], tuple(expected[1]))


def test_float32_and_text_are_not_converted():
    assert infer_ci.mae(Y.astype(np.float32), P.astype(np.float32),
                        compute_ci=False).dtype == np.float32
    with pytest.raises(TypeError):
        infer_ci.mae(["1", "2"], ["2", "2"], compute_ci=False)
    with pytest.raises(TypeError):
        infer_ci.mae([True, False], [False, False], compute_ci=False)


# --- the jackknife and the median ----------------------------------------------

def test_the_jackknife_of_a_median_warns_and_keeps_its_result():
    with pytest.warns(InferCIWarning, match="^JACKKNIFE_MEDIAN: ") as caught:
        value, (lower, upper) = infer_ci.med_abs_err(Y, P, method="jackknife")
    assert len(caught) == 1 and caught[0].filename == __file__
    expected = infer_ci.jackknife_ci(Y, P, lambda t, p: np.median(np.abs(t - p)), 0.95)
    assert value == pytest.approx(expected[0])
    assert (lower, upper) == pytest.approx(expected[1])


def test_the_jackknife_warning_is_recorded_by_evaluate():
    with pytest.warns(InferCIWarning, match="JACKKNIFE_MEDIAN"):
        result = EV.evaluate(Y, P, task="regression", metric="med_abs_err", method="jackknife")
    assert result.warnings == ["JACKKNIFE_MEDIAN"] and result.ci_lower < result.ci_upper


@pytest.mark.parametrize("func, options", [
    (infer_ci.med_abs_err, BOOT),
    (infer_ci.med_abs_err, {"method": "jackknife", "compute_ci": False}),
    (infer_ci.mae, {"method": "jackknife"}),
], ids=["bootstrap", "no interval", "mean"])
def test_no_jackknife_warning_elsewhere(func, options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        func(Y, P, **options)
