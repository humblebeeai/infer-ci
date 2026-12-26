"""Compare two models on the same samples with a paired bootstrap.

:func:`compare_models` answers "is model B better than model A, and by how
much?" for one binary metric. Both models are evaluated on the **same**
resamples, so the interval of the difference ``B - A`` accounts for the fact
that the two models were scored on the same data.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import ci_warnings
from .classification._formulas import BINARY_METRICS, binary_metrics_from_counts
from .intervals.bootstrap import (
    BootstrapResult,
    resample_counts,
    unit_index,
    percentile_interval,
    resolve_chunk_size,
)
from ._validation import check_counts, resolve_seed
from .result import CIResult, ci_result_from_bootstrap, single_class_codes

#: Metrics ``compare_models`` supports (binary, computed from confusion counts).
COMPARISON_METRICS = BINARY_METRICS


@dataclass
class ComparisonResult:
    """Result of :func:`compare_models`.

    ``model_a`` and ``model_b`` hold each model's metric with its interval;
    ``diff`` holds ``B - A`` with the paired interval. All three come from the
    same resamples and the same seed.
    """

    metric: str
    model_a: CIResult
    model_b: CIResult
    diff: CIResult
    pos_label: Any = 1

    @property
    def warnings(self):
        """All warning codes of the three results, without duplicates."""
        codes = self.model_a.warnings + self.model_b.warnings + self.diff.warnings
        return list(dict.fromkeys(codes))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready dictionary with ``model_a``, ``model_b`` and ``diff``."""
        pos_label = self.pos_label.item() if isinstance(self.pos_label, np.generic) \
            else self.pos_label
        return {
            "metric": self.metric,
            "pos_label": pos_label,
            "difference": "model_b - model_a",
            "model_a": self.model_a.to_dict(),
            "model_b": self.model_b.to_dict(),
            "diff": self.diff.to_dict(),
        }


def _indicators(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``(n, 4)`` tp, fp, fn, tn indicators from boolean truth and prediction."""
    return np.column_stack([t & p, ~t & p, t & ~p, ~t & ~p]).astype(np.float64)


def _check_inputs(y_true, pred_a, pred_b, pos_label):
    arrays = [np.asarray(a) for a in (y_true, pred_a, pred_b)]
    if any(a.ndim != 1 for a in arrays) or len({a.shape for a in arrays}) != 1:
        raise ValueError("y_true, pred_a and pred_b must be one-dimensional and of equal length")
    if arrays[0].size == 0:
        raise ValueError("y_true, pred_a and pred_b must not be empty")
    labels = np.unique(np.concatenate(arrays)).tolist()
    if len(labels) > 2:
        raise ValueError(f"binary metrics need at most two labels, got {labels}")
    if len(labels) == 2 and not any(label == pos_label for label in labels):
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels {labels}")
    return arrays


def compare_models(y_true,
                   pred_a,
                   pred_b,
                   metric: str = "f1",
                   n_resamples: int = 9999,
                   seed: Optional[int] = None,
                   confidence: float = 0.95,
                   min_valid_ratio: float = 0.9,
                   groups: Optional[Sequence] = None,
                   pos_label=1,
                   chunk_size: Optional[int] = None) -> ComparisonResult:
    """Paired percentile bootstrap for one binary metric of two models.

    Parameters
    ----------
    y_true, pred_a, pred_b : array-like of shape (n,)
        True labels and the two models' predicted labels for the same samples.
    metric : str
        One of ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``specificity``, ``npv``, ``fpr``. Computed from confusion counts with
        ``pos_label`` as the positive class: no averaging, no small constant
        in the denominator.
    n_resamples, seed, confidence
        Bootstrap settings. The seed actually used is recorded in every result.
    min_valid_ratio : float
        If fewer resamples than this share give a defined value, the interval
        is reported as ``None`` with ``LOW_VALID_RESAMPLES``. For ``diff``, a
        resample counts only if the metric is defined for **both** models.
    groups : array-like, optional
        Resampling unit per row (for example a person or a batch). By default
        each row is its own unit. A single group keeps the point estimates
        and returns undefined intervals with ``SINGLE_PERSON``.
    pos_label
        The positive class (for example 1 for "defect").

    Returns
    -------
    ComparisonResult
        ``model_a``, ``model_b`` and ``diff`` (``B - A``), each a ``CIResult``.
        A negative ``diff`` means model B scored lower. Undefined values are
        ``None``, never 0.
    """
    if metric not in COMPARISON_METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {list(COMPARISON_METRICS)}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    check_counts(n_resamples, chunk_size)
    y, a, b = _check_inputs(y_true, pred_a, pred_b, pos_label)
    used_seed = resolve_seed(seed)

    t = y == pos_label
    row_unit, n_units = unit_index(len(y), groups)
    per_unit = {}
    for name, pred in (("a", a), ("b", b)):
        counts = np.zeros((n_units, 4))
        np.add.at(counts, row_unit, _indicators(t, pred == pos_label))
        per_unit[name] = counts
    chunk = resolve_chunk_size(chunk_size, n_units)

    def evaluate(counts):
        return binary_metrics_from_counts(counts, (metric,))[:, 0]

    est = {k: evaluate(v.sum(axis=0, keepdims=True))[0] for k, v in per_unit.items()}
    dist_a, dist_b = [], []
    for draws in resample_counts(n_units, n_resamples, used_seed, chunk, False):
        dist_a.append(evaluate(draws @ per_unit["a"]))
        dist_b.append(evaluate(draws @ per_unit["b"]))
    dist = {"a": np.concatenate(dist_a), "b": np.concatenate(dist_b)}
    dist["diff"] = dist["b"] - dist["a"]  # NaN unless both models are defined
    est["diff"] = est["b"] - est["a"]

    shared = single_class_codes(y)
    results = {}
    for key in ("a", "b", "diff"):
        lo, hi, n_valid = percentile_interval(dist[key], confidence)
        boot = BootstrapResult(
            estimate=float(est[key]), ci_lower=lo, ci_upper=hi, distribution=dist[key],
            n_valid=n_valid, n_resamples=int(n_resamples), confidence=confidence,
            seed=used_seed, resampling_unit="row" if groups is None else "group",
            n_groups=None if groups is None else n_units)
        extra = {"difference": "model_b - model_a"} if key == "diff" else None
        results[key] = ci_result_from_bootstrap(
            boot, n=len(y), min_valid_ratio=min_valid_ratio, metric=metric,
            warnings=shared, extra=extra, emit=False)

    comparison = ComparisonResult(metric=metric, model_a=results["a"],
                                  model_b=results["b"], diff=results["diff"],
                                  pos_label=pos_label)
    ci_warnings.emit(comparison.warnings, stacklevel=3)
    return comparison
