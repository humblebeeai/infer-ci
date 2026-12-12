from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Union
import warnings as py_warnings

import numpy as np
import pandas as pd

from .evaluator import MetricEvaluator


@dataclass
class CIResult:
    """Single metric evaluation result with confidence interval metadata."""

    metric: str
    estimate: float
    lower: float
    upper: float
    method: str
    warnings: List[str] = field(default_factory=list)

    @property
    def ci(self) -> tuple[float, float]:
        return (self.lower, self.upper)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "method": self.method,
            "warnings": "; ".join(self.warnings) if self.warnings else "",
        }


class CIReportList(list[CIResult]):
    """List of CIResult objects with table export helpers."""

    def to_dataframe(self) -> pd.DataFrame:
        if not self:
            return pd.DataFrame(
                columns=[
                    "metric",
                    "estimate",
                    "lower",
                    "upper",
                    "ci_lower",
                    "ci_upper",
                    "method",
                    "warnings",
                ]
            )
        return pd.DataFrame([item.to_dict() for item in self])

    def to_markdown(self, index: bool = False) -> str:
        df = self.to_dataframe()
        return df.to_markdown(index=index)

    def to_html(self, index: bool = False) -> str:
        df = self.to_dataframe()
        return df.to_html(index=index)


def _default_metrics_for_task(task_key: str) -> list[str]:
    if task_key == "binary":
        return ["accuracy", "precision", "recall", "f1", "specificity", "auc"]
    if task_key == "multiclass":
        return ["accuracy"]
    if task_key == "regression":
        return ["mae", "mse", "rmse", "r2"]
    raise ValueError(
        f"Unsupported task '{task_key}'. Expected one of: 'binary', 'multiclass', 'regression'."
    )


def _resolve_method(evaluator: MetricEvaluator, evaluator_task: str, metric: str, method: Optional[str]) -> str:
    if method is not None:
        return method
    if evaluator_task == "classification":
        if metric == "auc":
            return "delong"
        return "wilson"
    if evaluator_task == "regression":
        methods = evaluator.get_available_methods("regression")
        return methods[0] if methods else "bootstrap_bca"
    return "bootstrap_bca"


def report(
    y_true: Sequence[Union[int, float]],
    y_pred: Sequence[Union[int, float]],
    task: str = "classification",
    metrics: Optional[Sequence[str]] = None,
    method: Optional[str] = None,
    confidence_level: float = 0.95,
    **kwargs: Any,
) -> CIReportList:
    """Compute confidence intervals for a task and return a list of CIResult items."""
    task_key = task.lower()
    if task_key == "classification":
        unique_labels = np.unique(y_true)
        resolved_task = "binary" if len(unique_labels) <= 2 else "multiclass"
    else:
        resolved_task = task_key

    evaluator_task = "classification" if resolved_task in ("binary", "multiclass") else resolved_task
    metric_names = list(metrics) if metrics is not None else _default_metrics_for_task(resolved_task)

    evaluator = MetricEvaluator()
    results = CIReportList()

    for metric_name in metric_names:
        resolved_method = _resolve_method(evaluator, evaluator_task, metric_name, method)
        captured_warnings: List[str] = []

        with py_warnings.catch_warnings(record=True) as caught:
            py_warnings.simplefilter("always")
            raw = evaluator.evaluate(
                y_true=list(y_true),
                y_pred=list(y_pred),
                task=evaluator_task,
                metric=metric_name,
                method=resolved_method,
                confidence_level=confidence_level,
                compute_ci=True,
                **kwargs,
            )

        for w in caught:
            captured_warnings.append(str(w.message))

        if resolved_task == "multiclass" and metric_name != "accuracy":
            captured_warnings.append(
                f"Multiclass input evaluated with base '{evaluator_task}' evaluator for metric '{metric_name}'."
            )

        if isinstance(raw, tuple) and len(raw) == 2:
            estimate_val, bounds = raw
            lower_val, upper_val = bounds
        else:
            raise ValueError(f"Unexpected evaluation return format for metric '{metric_name}': {raw!r}")

        results.append(
            CIResult(
                metric=metric_name,
                estimate=float(estimate_val),
                lower=float(lower_val),
                upper=float(upper_val),
                method=resolved_method,
                warnings=captured_warnings,
            )
        )

    return results
