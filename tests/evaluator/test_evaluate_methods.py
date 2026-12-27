"""MetricEvaluator.evaluate() accepts each metric's own methods (takahashi, delong)
and forwards plot= and compute_ci= only to functions that support them (INF-65)."""
import numpy as np
import pytest

from infer_ci import MetricEvaluator, f1_score, precision_score, recall_score, roc_auc_score

rng = np.random.default_rng(65)
Y_BIN = rng.integers(0, 2, 120)
P_BIN = np.where(rng.random(120) < 0.8, Y_BIN, 1 - Y_BIN)
Y_MULTI = rng.integers(0, 3, 120)
P_MULTI = np.where(rng.random(120) < 0.7, Y_MULTI, (Y_MULTI + 1) % 3)
SCORE = np.clip(Y_BIN * 0.4 + rng.random(120) * 0.6, 0, 1)


@pytest.fixture
def ev():
    return MetricEvaluator()


@pytest.mark.parametrize("metric, func", [
    ("f1", f1_score), ("precision_takahashi", precision_score), ("recall_takahashi", recall_score)])
@pytest.mark.parametrize("average", ["micro", "macro"])
def test_takahashi_matches_the_metric_function(ev, metric, func, average):
    result = ev.evaluate(Y_MULTI, P_MULTI, task="classification", metric=metric,
                         method="takahashi", average=average)
    assert result == func(Y_MULTI, P_MULTI, method="takahashi", average=average)


def test_delong_auc_matches_roc_auc_score(ev):
    result = ev.evaluate(Y_BIN, SCORE, task="classification", metric="auc", method="delong")
    assert result == roc_auc_score(Y_BIN, SCORE, method="delong")


def test_bootstrap_auc_runs(ev):
    auc, (lower, upper) = ev.evaluate(Y_BIN, SCORE, task="classification", metric="auc",
                                      method="bootstrap_percentile", n_resamples=200, random_state=0)
    assert lower <= auc <= upper


def test_auc_without_ci_returns_the_estimate(ev):
    auc = ev.evaluate(Y_BIN, SCORE, task="classification", metric="auc", method="delong",
                      compute_ci=False)
    assert auc.estimate == roc_auc_score(Y_BIN, SCORE, method="delong")[0]
    assert (auc.ci_lower, auc.ci_upper, auc.method) == (None, None, None)


@pytest.mark.parametrize("metric, method", [
    ("accuracy", "takahashi"), ("auc", "wilson"), ("precision", "delong")])
def test_methods_a_metric_does_not_support_raise(ev, metric, method):
    y_pred = SCORE if metric == "auc" else P_BIN
    with pytest.raises(ValueError, match=f"Unknown classification method for {metric}"):
        ev.evaluate(Y_BIN, y_pred, task="classification", metric=metric, method=method)


@pytest.mark.parametrize("metric", ["precision_takahashi", "recall_takahashi"])
def test_multiclass_bootstrap_takahashi_metrics_run(ev, metric):
    value, (lower, upper) = ev.evaluate(Y_MULTI, P_MULTI, task="classification", metric=metric,
                                        method="bootstrap_percentile", n_resamples=200, random_state=0)
    assert lower <= value <= upper


@pytest.mark.parametrize("metric, y_true, y_pred", [
    ("precision_takahashi", Y_MULTI, P_MULTI), ("f1", Y_BIN, P_BIN), ("auc", Y_BIN, SCORE)])
def test_plot_where_unsupported_warns_and_still_computes(ev, metric, y_true, y_pred, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match="plot=True is not supported"):
        value, _ = ev.evaluate(y_true, y_pred, task="classification", metric=metric,
                               method="bootstrap_percentile", n_resamples=200, random_state=0, plot=True)
    assert 0 <= value <= 1
    assert not list(tmp_path.rglob("*.png"))


def test_plot_still_drawn_where_supported(ev, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ev.evaluate(Y_BIN, P_BIN, task="classification", metric="precision_takahashi",
                method="bootstrap_percentile", n_resamples=200, random_state=0, plot=True)
    assert len(list(tmp_path.rglob("*.png"))) == 1
