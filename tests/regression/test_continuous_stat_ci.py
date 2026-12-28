"""Tests for continuous_stat_ci: a statistic of a numeric value per row, with groups."""

import warnings

import numpy as np
import pandas as pd
import pytest

from infer_ci import continuous_stat_ci, mae, mean_bia_dev
from infer_ci.intervals.bootstrap import resample_counts, unit_index, percentile_interval
from infer_ci.regression._formulas import STATISTICS
from infer_ci.regression.continuous import _weighted_quantile


def quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return continuous_stat_ci(*args, **kwargs)


def reference(values, statistic, groups, n_resamples, seed, confidence=0.95):
    """Slow reference from the definition: rebuild every resample row by row
    from the same draws and apply numpy's own mean or quantile."""
    x = np.asarray(values, dtype=float)
    use_abs, q = STATISTICS[statistic]
    if use_abs:
        x = np.abs(x)
    row_unit, n_units = unit_index(len(x), groups)
    members = [np.flatnonzero(row_unit == u) for u in range(n_units)]
    dist = []
    for draws in resample_counts(n_units, n_resamples, seed, 64, False):
        for counts in draws:
            rows = np.concatenate([np.repeat(members[u], int(c)) for u, c in enumerate(counts)])
            sample = x[rows]
            dist.append(sample.mean() if q is None else np.quantile(sample, q, method="linear"))
    return percentile_interval(np.asarray(dist), confidence)


# --- exact agreement with the slow reference ---------------------------------------

@pytest.mark.parametrize("statistic", list(STATISTICS))
@pytest.mark.parametrize("grouped", [True, False])
def test_matches_the_reference_on_random_data(statistic, grouped):
    rng = np.random.default_rng(7)
    for trial in range(20):
        n_people = int(rng.integers(2, 8))
        sizes = rng.integers(1, 6, n_people)
        groups = np.repeat([f"p{i}" for i in range(n_people)], sizes)
        # mostly zeros with a few large gaps, like attendance timing errors
        values = np.where(rng.random(len(groups)) < 0.7, 0.0, rng.normal(0, 30, len(groups)).round())
        g = groups if grouped else None
        r = quiet(values, statistic, groups=g, n_resamples=300, seed=trial)
        lo, hi, n_valid = reference(values, statistic, g, 300, trial)
        assert r.ci_lower == pytest.approx(lo, abs=1e-12)
        assert r.ci_upper == pytest.approx(hi, abs=1e-12)
        assert r.n_valid == n_valid == 300


@pytest.mark.parametrize("q", [0.0, 0.1, 0.5, 0.95, 1.0])
def test_weighted_quantile_equals_numpy_on_repeated_values(q):
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(1, 12))
        v = np.sort(rng.normal(0, 10, n).round(1))
        w = rng.integers(0, 4, (1, n)).astype(float)
        if w.sum() == 0:
            w[0, 0] = 1
        expected = np.quantile(np.repeat(v, w[0].astype(int)), q, method="linear")
        assert _weighted_quantile(v, w, q)[0] == pytest.approx(expected, abs=1e-12)


# --- estimates --------------------------------------------------------------------

def test_estimates_by_hand():
    x = [0, 0, 10, -20, 5]
    assert quiet(x, "mean", seed=1).estimate == pytest.approx(-1.0)
    assert quiet(x, "mean_abs", seed=1).estimate == pytest.approx(7.0)
    assert quiet(x, "median", seed=1).estimate == 0.0
    assert quiet(x, "median_abs", seed=1).estimate == 5.0
    assert quiet(x, "p95_abs", seed=1).estimate == pytest.approx(np.quantile([0, 0, 10, 20, 5], 0.95))


def test_estimate_does_not_depend_on_groups():
    x = [0, 3, -4, 12, 0, 1]
    g = ["a", "a", "b", "b", "c", "c"]
    for s in STATISTICS:
        assert quiet(x, s, groups=g, seed=1).estimate == quiet(x, s, seed=1).estimate


def test_mean_abs_and_mean_equal_the_existing_regression_metrics():
    rng = np.random.default_rng(0)
    real, system = rng.normal(540, 30, 50), rng.normal(540, 30, 50)
    gap = system - real
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mae_value = mae(list(real), list(system), compute_ci=False)
        bias_value = mean_bia_dev(list(real), list(system), compute_ci=False)
    assert quiet(gap, "mean_abs", seed=1).estimate == pytest.approx(mae_value, abs=1e-12)
    assert quiet(gap, "mean", seed=1).estimate == pytest.approx(bias_value, abs=1e-12)


# --- groups make the interval honest ------------------------------------------------

def test_groups_widen_the_interval_when_errors_stick_to_people():
    # 20 people x 10 days: two people are always 60 minutes off, everyone else 0
    groups = np.repeat(np.arange(20), 10)
    values = np.where(groups < 2, 60.0, 0.0)
    rows = quiet(values, "mean_abs", seed=3)
    people = quiet(values, "mean_abs", groups=groups, seed=3)
    assert rows.estimate == people.estimate == 6.0
    assert (people.ci_upper - people.ci_lower) > 2 * (rows.ci_upper - rows.ci_lower)
    assert people.n_groups == 20 and people.resampling_unit == "group"
    assert rows.n_groups is None and rows.resampling_unit == "row"


@pytest.mark.slow
def test_person_level_interval_covers_the_truth():
    """30 people x 10 days, each person with their own mean error: the 95%
    person-level interval for the mean should cover the true mean about 95% of
    the time; the row-level interval falls short."""
    rng = np.random.default_rng(2026)
    true_mean, n_runs = 0.0, 400
    hits = {"group": 0, "row": 0}
    for run in range(n_runs):
        person_mean = rng.normal(true_mean, 5, 30)
        groups = np.repeat(np.arange(30), 10)
        values = person_mean[groups] + rng.normal(0, 2, len(groups))
        for unit, g in (("group", groups), ("row", None)):
            r = quiet(values, "mean", groups=g, n_resamples=999, seed=run)
            hits[unit] += r.ci_lower <= true_mean <= r.ci_upper
    assert hits["group"] / n_runs >= 0.90
    assert hits["row"] / n_runs < 0.75


# --- edge cases --------------------------------------------------------------------

def test_one_group_keeps_only_the_estimate():
    r = quiet([1, 2, 3], "mean", groups=["a", "a", "a"], seed=1)
    assert r.estimate == 2.0 and r.ci_lower is None and r.ci_upper is None
    assert r.n_valid is None and "SINGLE_PERSON" in r.warnings


def test_all_zeros_give_zero_and_no_warning():
    r = quiet([0, 0, 0, 0], "mean_abs", groups=["a", "a", "b", "b"], seed=1)
    assert (r.estimate, r.ci_lower, r.ci_upper) == (0.0, 0.0, 0.0)
    assert r.warnings == []


def test_one_row_without_groups_gives_a_point():
    r = quiet([4.0], "mean", seed=1)
    assert (r.estimate, r.ci_lower, r.ci_upper) == (4.0, 4.0, 4.0)


@pytest.mark.parametrize("values, message", [
    ([], "at least one row"),
    ([1.0, np.nan], "missing or infinite"),
    ([1.0, np.inf], "missing or infinite"),
    (["a", "b"], "must be numbers"),
    (["1", "2"], "must be numbers"),
    ([True, False], "must be numbers"),
    ([1.0, True], "must be numbers"),
    (np.array([True, False]), "must be numbers"),
    (pd.Series(["5", "3"]), "must be numbers"),
    ([[1.0, 2.0]], "one-dimensional"),
])
def test_bad_values_are_errors(values, message):
    with pytest.raises(ValueError, match=message):
        quiet(values, "mean")


def test_bad_arguments_are_errors():
    with pytest.raises(ValueError, match="unknown statistic"):
        quiet([1, 2], "p99")
    with pytest.raises(ValueError, match="one entry per row"):
        quiet([1, 2, 3], "mean", groups=["a", "b"])
    with pytest.raises(ValueError, match="missing values"):
        quiet([1, 2], "mean", groups=["a", None])
    with pytest.raises(ValueError, match="confidence"):
        quiet([1, 2], "mean", confidence=1.5)


# --- the result -------------------------------------------------------------------

def test_seed_makes_the_interval_reproducible():
    x, g = np.arange(40) % 7, np.arange(40) % 9
    a = quiet(x, "p95_abs", groups=g, seed=42)
    b = quiet(x, "p95_abs", groups=g, seed=42)
    assert (a.ci_lower, a.ci_upper) == (b.ci_lower, b.ci_upper) and a.seed == 42


def test_numeric_inputs_are_accepted():
    for v in ([1, 2, 3], np.array([1, 2, 3], dtype=np.int32), pd.Series([1.5, 2, 3]),
              pd.Series([1, 2, 3], dtype="Int64"), np.array([1, 2.5, 3], dtype=object)):
        assert quiet(v, "mean", seed=1).estimate == pytest.approx(np.mean(np.asarray(v, dtype=float)))


def test_result_record_and_input_types():
    df = pd.DataFrame({"gap": [0, 5, -3, 0, 12, 0], "person": list("aabbcc")})
    r = quiet(df.gap, "mean_abs", groups=df.person, seed=7)
    d = r.to_dict()
    assert d["metric"] == "mean_abs" and d["method"] == "bootstrap_percentile"
    assert d["n"] == 6 and d["n_groups"] == 3 and d["n_resamples"] == 9999 and d["seed"] == 7
    assert quiet(df.gap.tolist(), "mean_abs", groups=df.person.tolist(), seed=7).ci_lower == r.ci_lower
