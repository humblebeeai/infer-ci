"""``return_distribution=True``: the resampled values behind a bootstrap interval."""

import json
import warnings

import numpy as np
import pytest

from infer_ci import binary_metric_ci, continuous_stat_ci
from infer_ci.result import CIResult

RNG = np.random.default_rng(3)
N = 300
PERSON = np.repeat(np.arange(30), 10)
Y_TRUE = RNG.integers(0, 2, N)
Y_PRED = np.where(RNG.random(N) < 0.8, Y_TRUE, 1 - Y_TRUE)
GAPS = RNG.normal(2.0, 5.0, N)


def _percentile_bounds(dist, confidence=0.95):
    valid = dist[np.isfinite(dist)]
    alpha = 1 - confidence
    return np.quantile(valid, [alpha / 2, 1 - alpha / 2], method="linear"), valid.size


@pytest.mark.parametrize("groups", [None, PERSON])
@pytest.mark.parametrize("metric", ["accuracy", "precision", "recall", "f1", "jaccard"])
def test_binary_distribution_gives_the_interval(metric, groups):
    r = binary_metric_ci(Y_TRUE, Y_PRED, metric, groups=groups, method="bootstrap_percentile",
                         n_resamples=999, seed=11, return_distribution=True)
    assert r.distribution.shape == (999,)
    assert r.distribution.dtype == np.float64
    (lo, hi), n_valid = _percentile_bounds(r.distribution)
    assert (lo, hi) == (r.ci_lower, r.ci_upper)
    assert n_valid == r.n_valid


@pytest.mark.parametrize("statistic", ["mean", "mean_abs", "median", "median_abs", "p95_abs"])
def test_continuous_distribution_gives_the_interval(statistic):
    r = continuous_stat_ci(GAPS, statistic, groups=PERSON, n_resamples=999, seed=5,
                           return_distribution=True)
    assert r.distribution.shape == (999,)
    (lo, hi), n_valid = _percentile_bounds(r.distribution)
    assert (lo, hi) == (r.ci_lower, r.ci_upper)
    assert n_valid == r.n_valid


def test_same_numbers_with_and_without_distribution():
    """The option only keeps the values; it never changes the result."""
    for kwargs in ({}, {"return_distribution": True}):
        a = binary_metric_ci(Y_TRUE, Y_PRED, "f1", groups=PERSON, n_resamples=999, seed=2, **kwargs)
        b = continuous_stat_ci(GAPS, "mean_abs", groups=PERSON, n_resamples=999, seed=2, **kwargs)
        if not kwargs:
            plain = (a.to_dict(), b.to_dict())
        else:
            assert (a.to_dict(), b.to_dict()) == plain


def test_default_is_none():
    assert binary_metric_ci(Y_TRUE, Y_PRED, "f1", n_resamples=99, seed=1).distribution is None
    assert continuous_stat_ci(GAPS, "mean", n_resamples=99, seed=1).distribution is None


def test_left_out_of_dict_json_repr_and_equality():
    r = binary_metric_ci(Y_TRUE, Y_PRED, "recall", groups=PERSON, n_resamples=999, seed=4,
                         return_distribution=True)
    assert "distribution" not in r.to_dict()
    json.loads(r.to_json())                      # still valid JSON
    assert "distribution" not in repr(r)
    rebuilt = CIResult.from_dict(r.to_dict())
    assert rebuilt.distribution is None
    assert rebuilt == r                          # the array does not take part in ==


def test_undefined_resamples_are_nan():
    """Precision is undefined in a resample with no predicted positives: that entry is NaN."""
    y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0] * 3)
    y_pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = binary_metric_ci(y_true, y_pred, "precision", groups=np.arange(30),
                             n_resamples=999, seed=0, return_distribution=True)
    assert np.isnan(r.distribution).any()
    assert np.isfinite(r.distribution).sum() == r.n_valid


def test_single_person_has_no_distribution():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = binary_metric_ci(Y_TRUE, Y_PRED, "accuracy", groups=np.zeros(N), n_resamples=99,
                             seed=0, return_distribution=True)
    assert "SINGLE_PERSON" in r.warnings
    assert r.distribution is None


def test_wilson_raises():
    with pytest.raises(ValueError, match="bootstrap_percentile"):
        binary_metric_ci(Y_TRUE, Y_PRED, "accuracy", return_distribution=True)
    with pytest.raises(ValueError, match="bootstrap_percentile"):
        binary_metric_ci(Y_TRUE, Y_PRED, "accuracy", groups=PERSON, method="wilson",
                         return_distribution=True)
