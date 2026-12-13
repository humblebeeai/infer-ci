import inspect
from unittest.mock import MagicMock, patch

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

from infer_ci import (
    CIScorer,
    MetricEvaluator,
    log_ci_result_mlflow,
    log_ci_result_wandb,
    make_ci_scorer,
)
from infer_ci.report import CIResult


def _make_ci_result():
    params = inspect.signature(CIResult).parameters
    kwargs = {}
    if "estimate" in params:
        kwargs["estimate"] = 0.75
    if "lower" in params:
        kwargs["lower"] = 0.5
    if "upper" in params:
        kwargs["upper"] = 1.0
    if "confidence_level" in params:
        kwargs["confidence_level"] = 0.95
    if "method" in params:
        kwargs["method"] = "bootstrap_bca"
    if "n_resamples" in params:
        kwargs["n_resamples"] = 100
    for name, param in params.items():
        if name not in kwargs and param.default is inspect.Parameter.empty:
            if name in ("metric", "metric_name"):
                kwargs[name] = "accuracy"
            elif name == "point_estimate":
                kwargs[name] = 0.75
            elif name == "ci_lower":
                kwargs[name] = 0.5
            elif name == "ci_upper":
                kwargs[name] = 1.0
            else:
                kwargs[name] = None
    return CIResult(**kwargs)


def test_evaluate_dataframe_columns():
    df = pd.DataFrame(
        {
            "label": [0, 1, 1, 0, 1, 0, 1, 1],
            "pred": [0, 1, 0, 0, 1, 0, 1, 1],
        }
    )
    evaluator = MetricEvaluator()
    res = evaluator.evaluate(
        df,
        "label",
        pred_col="pred",
        task="classification",
        metric="accuracy",
        compute_ci=False,
    )
    score = res[0] if isinstance(res, tuple) else res
    assert isinstance(score, (float, int)) or hasattr(score, "item")
    assert 0.0 <= float(score) <= 1.0


def test_sklearn_scorer_in_cross_val_score():
    X = [[0.0], [0.1], [0.2], [0.3], [1.0], [1.1], [1.2], [1.3]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    clf = DummyClassifier(strategy="most_frequent")
    scorer = make_ci_scorer(
        method="bootstrap_bca",
        confidence_level=0.95,
        seed=42,
    )
    scores = cross_val_score(clf, X, y, cv=2, scoring=scorer)
    assert len(scores) == 2
    assert isinstance(scorer, CIScorer)
    assert scorer.last_result is not None
    assert scorer.last_result.lower <= scorer.last_result.estimate <= scorer.last_result.upper


def test_log_ci_result_mlflow_and_wandb_mocked():
    ci_res = _make_ci_result()

    mock_mlflow = MagicMock()
    with patch.dict("sys.modules", {"mlflow": mock_mlflow}):
        log_ci_result_mlflow(ci_res, seed=42)
    assert mock_mlflow.log_metrics.called
    assert mock_mlflow.log_params.called

    mock_wandb = MagicMock()
    mock_run = MagicMock()
    mock_wandb.run = mock_run
    with patch.dict("sys.modules", {"wandb": mock_wandb}):
        log_ci_result_wandb(ci_res, seed=42)
    assert mock_run.log.called or mock_wandb.log.called
