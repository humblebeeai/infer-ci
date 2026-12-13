from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .evaluator import MetricEvaluator, TaskType
from .report import CIResult


def extract_xy_from_dataframe(
    df: pd.DataFrame,
    y_true: str = "label",
    y_pred: str = "pred",
) -> tuple[list[Any], list[Any]]:
    """Extract ground-truth and prediction lists from a pandas DataFrame by column name."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if y_true not in df.columns:
        raise KeyError(f"Column '{y_true}' not found in DataFrame.")
    if y_pred not in df.columns:
        raise KeyError(f"Column '{y_pred}' not found in DataFrame.")
    return df[y_true].tolist(), df[y_pred].tolist()


class CIScorer:
    """scikit-learn compatible scorer that computes metric estimates and confidence intervals."""

    def __init__(
        self,
        metric: str = "accuracy",
        task: str | TaskType = "classification",
        method: Optional[str] = None,
        confidence_level: float = 0.95,
        seed: Optional[int] = None,
        greater_is_better: bool = True,
    ) -> None:
        self.metric = metric
        self.task = task
        self.method = method
        self.confidence_level = confidence_level
        self.seed = seed
        self.greater_is_better = greater_is_better
        self.last_result: Optional[CIResult] = None
        self.history: list[CIResult] = []
        self._evaluator = MetricEvaluator()

    def score_with_ci(
        self,
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
    ) -> CIResult:
        raw = self._evaluator.evaluate(
            y_true=list(y_true),
            y_pred=list(y_pred),
            task=self.task,
            metric=self.metric,
            method=self.method if self.method is not None else "bootstrap_bca",
            confidence_level=self.confidence_level,
            compute_ci=True,
        )

        if isinstance(raw, tuple) and len(raw) == 2:
            estimate, bounds = raw
            lower, upper = bounds
        else:
            estimate = float(raw)
            lower, upper = estimate, estimate

        result = CIResult(
            metric=self.metric,
            estimate=float(estimate),
            lower=float(lower),
            upper=float(upper),
            method=self.method or "bootstrap_bca",
        )
        self.last_result = result
        self.history.append(result)
        return result

    def __call__(
        self,
        estimator: Any,
        X: Any,
        y_true: Sequence[Any],
    ) -> float:
        y_pred = estimator.predict(X)
        res = self.score_with_ci(y_true=y_true, y_pred=y_pred)
        return res.estimate if self.greater_is_better else -res.estimate


def make_ci_scorer(
    metric: str = "accuracy",
    task: str | TaskType = "classification",
    method: Optional[str] = None,
    confidence_level: float = 0.95,
    seed: Optional[int] = None,
    greater_is_better: bool = True,
) -> Callable[[Any, Any, Sequence[Any]], float]:
    """Create a callable scorer compatible with sklearn cross-validation helpers."""
    return CIScorer(
        metric=metric,
        task=task,
        method=method,
        confidence_level=confidence_level,
        seed=seed,
        greater_is_better=greater_is_better,
    )


def _extract_ci_fields(
    ci_result: CIResult,
    prefix: str = "",
    seed: Optional[int] = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    metric_name = f"{prefix}{ci_result.metric}"
    metrics = {
        f"{metric_name}_estimate": float(ci_result.estimate),
        f"{metric_name}_ci_lower": float(ci_result.lower),
        f"{metric_name}_ci_upper": float(ci_result.upper),
    }
    params: dict[str, Any] = {
        f"{metric_name}_ci_method": ci_result.method,
        f"{metric_name}_ci_bounds": f"[{ci_result.lower}, {ci_result.upper}]",
    }
    effective_seed = seed if seed is not None else getattr(ci_result, "seed", None)
    if effective_seed is not None:
        params[f"{metric_name}_seed"] = effective_seed
    return metrics, params


def log_ci_result_mlflow(
    ci_result: CIResult,
    prefix: str = "",
    seed: Optional[int] = None,
    mlflow_client: Any = None,
) -> None:
    """Log CIResult fields (estimate, bounds, method, seed) to MLflow."""
    if mlflow_client is None:
        try:
            import mlflow as _mlflow
        except ImportError as exc:
            raise ImportError(
                "MLflow is not installed. Install it with `pip install mlflow` to use MLflow logging."
            ) from exc
        mlflow_client = _mlflow

    metrics, params = _extract_ci_fields(ci_result=ci_result, prefix=prefix, seed=seed)
    if hasattr(mlflow_client, "log_metrics"):
        mlflow_client.log_metrics(metrics)
    if hasattr(mlflow_client, "log_params"):
        mlflow_client.log_params(params)


def log_ci_result_wandb(
    ci_result: CIResult,
    prefix: str = "",
    seed: Optional[int] = None,
    wandb_run: Any = None,
) -> None:
    """Log CIResult fields (estimate, bounds, method, seed) to Weights & Biases."""
    if wandb_run is None:
        try:
            import wandb as _wandb
        except ImportError as exc:
            raise ImportError(
                "Weights & Biases is not installed. Install it with `pip install wandb` to use W&B logging."
            ) from exc
        wandb_run = _wandb

    metrics, params = _extract_ci_fields(ci_result=ci_result, prefix=prefix, seed=seed)
    log_payload: dict[str, Any] = {**metrics, **params}
    if hasattr(wandb_run, "log"):
        wandb_run.log(log_payload)
    if hasattr(wandb_run, "config") and hasattr(wandb_run.config, "update"):
        wandb_run.config.update(params, allow_val_change=True)
