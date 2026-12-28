"""AUC with missing scores, and with a class so rare that some resamples miss it."""

import warnings

import numpy as np
import pytest
import sklearn.metrics

from infer_ci import MetricEvaluator, roc_auc_score
from infer_ci.ci_warnings import InferCIWarning

BOOTSTRAP = ("bootstrap_bca", "bootstrap_percentile", "bootstrap_basic")


def _scores(n_positive, n_rows, seed=0):
    y_true = np.array([1] * n_positive + [0] * (n_rows - n_positive))
    return y_true, y_true * 1.2 + np.random.default_rng(seed).normal(0, 1, n_rows)


@pytest.mark.parametrize("method", ("delong",) + BOOTSTRAP)
@pytest.mark.parametrize("dtype", (float, object))
def test_missing_score_raises(method, dtype):
    # Up to 0.4.0rc2 'delong' never finished on this.
    y_true, scores = _scores(10, 20)
    scores = scores.astype(dtype)
    scores[3] = np.nan
    with pytest.raises(ValueError, match="1 of 20 scores are missing"):
        roc_auc_score(y_true, scores, method=method)
    with pytest.raises(RuntimeError, match="1 of 20 scores are missing"):
        MetricEvaluator().evaluate(y_true, scores, task="classification", metric="auc", method=method)


@pytest.mark.parametrize("method", BOOTSTRAP)
def test_rare_class_has_an_interval(method):
    y_true, scores = _scores(5, 100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = MetricEvaluator().evaluate(
            y_true, scores, task="classification", metric="auc", method=method,
            n_resamples=1999, seed=1)
    assert result.estimate == pytest.approx(sklearn.metrics.roc_auc_score(y_true, scores))
    assert result.ci_lower < result.estimate < result.ci_upper
    assert result.warnings == []
    assert 0.9 * 1999 < result.n_valid < 1999


def test_percentile_interval_uses_the_resamples_with_both_classes():
    y_true, scores = _scores(5, 100)
    _, interval = roc_auc_score(y_true, scores, method="bootstrap_percentile", n_resamples=999,
                                random_state=np.random.RandomState(3))
    rows = np.random.RandomState(3).randint(0, 100, (999, 100))      # the draws of scipy's bootstrap
    values = [sklearn.metrics.roc_auc_score(y_true[r], scores[r])
              for r in rows if 0 < y_true[r].sum()]
    assert len(values) < 999
    assert interval == pytest.approx(np.percentile(values, [2.5, 97.5]))


def test_too_few_usable_resamples_give_no_interval():
    y_true, scores = _scores(1, 30)      # about 36% of the resamples miss the one positive
    with pytest.warns(InferCIWarning, match="LOW_VALID_RESAMPLES"):
        result = MetricEvaluator().evaluate(
            y_true, scores, task="classification", metric="auc", n_resamples=499, seed=1)
    assert result.estimate is not None
    assert result.ci_lower is None and result.ci_upper is None
    assert result.warnings == ["LOW_VALID_RESAMPLES"]
