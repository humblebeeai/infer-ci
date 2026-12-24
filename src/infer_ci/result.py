"""Result object for confidence intervals.

:class:`CIResult` carries a value, its interval and everything needed to read
and repeat the run: method, confidence level, sample size, resample counts,
seed, warning codes and package versions. ``to_dict()`` gives a JSON-ready
dictionary in which undefined values are ``None`` (JSON ``null``), never 0.
"""

import json
import math
import platform
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import ci_warnings
from .__version__ import __version__


def runtime_versions() -> Dict[str, str]:
    """Versions that affect the result: infer-ci, numpy, scipy and Python."""
    import scipy

    return {
        "infer_ci": __version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
    }


def _optional_float(value) -> Optional[float]:
    """``None`` for ``None``/NaN/inf, else a plain Python float."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _optional_int(value) -> Optional[int]:
    return None if value is None else int(value)


@dataclass
class CIResult:
    """A point estimate with its confidence interval and run record.

    ``estimate``, ``ci_lower`` and ``ci_upper`` are ``None`` when undefined.
    ``warnings`` holds warning codes (see :mod:`infer_ci.ci_warnings`).
    ``resampling_unit`` records ``"row"`` or ``"group"`` when available.
    ``n_groups`` counts distinct units for a grouped run.
    ``extra`` holds metric-specific fields (for example ``threshold``) that
    ``to_dict()`` adds at the top level.
    ``distribution`` holds the resampled values behind a bootstrap interval when
    the function was called with ``return_distribution=True``, else ``None``. It
    is left out of ``to_dict()``, ``to_json()``, ``repr()`` and ``==``.

    A result also reads like the tuple that ``MetricEvaluator.evaluate()``
    returned up to 0.3.0, so ``value, (lower, upper) = result``, ``result[0]``,
    ``len(result)`` and ``result == (value, (lower, upper))`` work. In this tuple form an undefined value is NaN, not
    ``None``, because code written for the tuple formats and tests the values
    as numbers. When ``extra`` holds a ``plot_path``, it is the third item.
    ``float(result)`` is the estimate. ``method`` is ``None`` for a result
    without an interval (``compute_ci=False``).
    """

    estimate: Optional[float]
    ci_lower: Optional[float]
    ci_upper: Optional[float]
    method: Optional[str]
    confidence: float
    n: int
    n_resamples: Optional[int] = None
    n_valid: Optional[int] = None
    seed: Optional[int] = None
    warnings: List[str] = field(default_factory=list)
    versions: Dict[str, str] = field(default_factory=runtime_versions)
    metric: Optional[str] = None
    quantile_method: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    resampling_unit: Optional[str] = None
    n_groups: Optional[int] = None
    distribution: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.estimate = _optional_float(self.estimate)
        self.ci_lower = _optional_float(self.ci_lower)
        self.ci_upper = _optional_float(self.ci_upper)
        self.confidence = float(self.confidence)
        self.n = int(self.n)
        self.n_resamples = _optional_int(self.n_resamples)
        self.n_valid = _optional_int(self.n_valid)
        self.seed = _optional_int(self.seed)
        self.n_groups = _optional_int(self.n_groups)
        self.warnings = [ci_warnings.check_code(c) for c in self.warnings]
        if self.distribution is not None:
            self.distribution = np.asarray(self.distribution, dtype=np.float64)
        clash = set(self.extra) & {f for f in self.__dataclass_fields__ if f != "extra"}
        if clash:
            raise ValueError(f"extra must not reuse field names: {sorted(clash)}")

    def _as_tuple(self) -> tuple:
        """``(estimate, (ci_lower, ci_upper))`` with NaN for ``None``, plus the plot path if any."""
        nan = float("nan")
        items = (nan if self.estimate is None else self.estimate,
                 (nan if self.ci_lower is None else self.ci_lower,
                  nan if self.ci_upper is None else self.ci_upper))
        if "plot_path" in self.extra:
            items += (self.extra["plot_path"],)
        return items

    def __iter__(self):
        return iter(self._as_tuple())

    def __getitem__(self, index):
        return self._as_tuple()[index]

    def __len__(self) -> int:
        return len(self._as_tuple())

    def __float__(self) -> float:
        return self._as_tuple()[0]

    def __eq__(self, other):
        """Equal to another result with the same fields, or to the tuple it reads as.

        ``result == (value, (lower, upper))`` works as it did when ``evaluate()``
        returned a tuple. As with tuples, a NaN (an undefined value) never
        compares equal.
        """
        if isinstance(other, tuple):
            return self._as_tuple() == other
        if other.__class__ is self.__class__:
            return all(getattr(self, f.name) == getattr(other, f.name)
                       for f in fields(self) if f.compare)
        return NotImplemented

    __hash__ = None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready dictionary; warnings become ``{"code", "message"}`` entries."""
        out: Dict[str, Any] = {
            "metric": self.metric,
            "estimate": self.estimate,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "confidence": self.confidence,
            "method": self.method,
            "quantile_method": self.quantile_method,
            "n": self.n,
            "n_resamples": self.n_resamples,
            "n_valid": self.n_valid,
            "seed": self.seed,
            "warnings": ci_warnings.warning_entries(self.warnings),
            "versions": dict(self.versions),
        }
        if self.resampling_unit is not None:
            out["resampling_unit"] = self.resampling_unit
            out["n_groups"] = self.n_groups
        out.update(self.extra)
        return out

    def to_json(self, **kwargs) -> str:
        """``to_dict()`` as a JSON string; NaN can never appear (it is ``null``)."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CIResult":
        """Rebuild a result from ``to_dict()`` output."""
        data = dict(data)
        known = {f for f in cls.__dataclass_fields__ if f not in ("extra", "distribution")}
        kwargs = {k: data.pop(k) for k in list(data) if k in known}
        kwargs["warnings"] = [w["code"] if isinstance(w, dict) else w
                              for w in kwargs.get("warnings", [])]
        return cls(**kwargs, extra=data)


def single_class_codes(y_true) -> List[str]:
    """``[SINGLE_CLASS]`` if ``y_true`` holds fewer than two distinct labels, else ``[]``."""
    return [ci_warnings.SINGLE_CLASS] if len(np.unique(np.asarray(y_true))) < 2 else []


def ci_result_from_bootstrap(boot,
                             n: int,
                             min_valid_ratio: float = 0.9,
                             metric: Optional[str] = None,
                             warnings: Sequence[str] = (),
                             extra: Optional[Dict[str, Any]] = None,
                             emit: bool = True,
                             keep_distribution: bool = False) -> CIResult:
    """Turn an engine ``BootstrapResult`` into a :class:`CIResult`.

    - An undefined estimate (NaN) becomes ``None`` with ``ZERO_DENOMINATOR``.
    - If fewer than ``min_valid_ratio`` of the resamples are valid, both bounds
      become ``None`` with ``LOW_VALID_RESAMPLES``. A defined estimate is kept.
    - With one resampling group, both bounds, ``n_resamples`` and ``n_valid``
      become ``None`` with ``SINGLE_PERSON``: resampling one group says nothing
      about the variation between groups.
    - ``warnings`` adds codes found by the caller (for example ``SINGLE_CLASS``).
    - With ``emit=True`` every code is also emitted as an ``InferCIWarning``.
    - With ``keep_distribution=True`` the result keeps a copy of the resampled
      values (NaN where a resample is undefined) in ``distribution``, except with
      one resampling group, where there is no interval to show.
    """
    if not 0 <= min_valid_ratio <= 1:
        raise ValueError("min_valid_ratio must be between 0 and 1")
    codes = list(dict.fromkeys(warnings))
    estimate = _optional_float(boot.estimate)
    lower, upper = _optional_float(boot.ci_lower), _optional_float(boot.ci_upper)
    if estimate is None and ci_warnings.ZERO_DENOMINATOR not in codes:
        codes.append(ci_warnings.ZERO_DENOMINATOR)
    n_resamples, n_valid = boot.n_resamples, boot.n_valid
    distribution = np.array(boot.distribution, dtype=np.float64) if keep_distribution else None
    if boot.n_groups == 1:
        distribution = None
        lower = upper = n_resamples = n_valid = None
        if ci_warnings.SINGLE_PERSON not in codes:
            codes.append(ci_warnings.SINGLE_PERSON)
    elif boot.n_valid < min_valid_ratio * boot.n_resamples:
        lower = upper = None
        if ci_warnings.LOW_VALID_RESAMPLES not in codes:
            codes.append(ci_warnings.LOW_VALID_RESAMPLES)
    if emit:
        ci_warnings.emit(codes)
    return CIResult(
        estimate=estimate, ci_lower=lower, ci_upper=upper,
        method=boot.method, confidence=boot.confidence, n=n,
        n_resamples=n_resamples, n_valid=n_valid, seed=boot.seed,
        warnings=codes, metric=metric, quantile_method=boot.quantile_method,
        extra=dict(extra or {}), resampling_unit=boot.resampling_unit,
        n_groups=boot.n_groups, distribution=distribution)
