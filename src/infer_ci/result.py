"""Result object for confidence intervals.

:class:`CIResult` carries a value, its interval and everything needed to read
and repeat the run: method, confidence level, sample size, resample counts,
seed, warning codes and package versions. ``to_dict()`` gives a JSON-ready
dictionary in which undefined values are ``None`` (JSON ``null``), never 0.
"""

import json
import math
import numbers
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


def _tuple_number(value) -> np.float64:
    """The value as it appears in the tuple form: ``numpy.float64``, NaN when undefined."""
    value = _optional_float(value)
    return np.float64("nan") if value is None else np.float64(value)


@dataclass(eq=False)
class CIResult(tuple):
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

    A result is also a tuple: the one that ``MetricEvaluator.evaluate()``
    returned up to 0.3.0, ``(estimate, (ci_lower, ci_upper))``. So
    ``value, (lower, upper) = result``, ``result[0]``, ``len(result)``,
    ``result == (value, (lower, upper))``, ``isinstance(result, tuple)``,
    ``json.dumps(result)``, ``sorted()`` and ``hash()`` work as they do for a
    tuple. In the tuple an undefined value is NaN, not ``None``, because code
    written for the tuple formats and tests the values as numbers, and the
    values are ``numpy.float64``. When ``extra`` holds a ``plot_path``, it is
    the third item. ``method`` is ``None`` for a result without an interval
    (``compute_ci=False``).

    Where a tuple has no meaning of its own, a result acts as its estimate:
    ``float(result)``, ``round(result, 3)``, ``f"{result:.3f}"`` and
    ``result > 0.5`` use the estimate.

    The tuple is fixed when the result is created, so ``estimate``,
    ``ci_lower``, ``ci_upper`` and ``extra`` cannot be assigned afterwards.
    Use ``dataclasses.replace(result, estimate=...)`` for a changed copy.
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

    def __new__(cls, *args, **kwargs):
        # The tuple part is built here, from the same arguments __init__ gets.
        params = dict(zip(_FIELD_NAMES, args))
        params.update(kwargs)
        items = (_tuple_number(params.get("estimate")),
                 (_tuple_number(params.get("ci_lower")), _tuple_number(params.get("ci_upper"))))
        extra = params.get("extra") or {}
        if "plot_path" in extra:
            items += (extra["plot_path"],)
        return tuple.__new__(cls, items)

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
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value):
        if name in _TUPLE_FIELDS and self.__dict__.get("_sealed"):
            raise AttributeError(
                f"{name} cannot be assigned: the tuple form of the result is fixed. "
                f"Use dataclasses.replace(result, {name}=...) for a changed copy.")
        object.__setattr__(self, name, value)

    def __reduce__(self):
        # pickle, copy and deepcopy rebuild the result from its fields
        return (_rebuild, ({f.name: getattr(self, f.name) for f in fields(self)},))

    def __float__(self) -> float:
        return float(tuple.__getitem__(self, 0))

    # Up to 0.3.0, evaluate(..., compute_ci=False) returned a plain number. The
    # uses of a number that a tuple has no meaning for work on the estimate:
    # a format specification, round() and comparison with a number.
    def __format__(self, spec: str) -> str:
        return format(float(self), spec) if spec else str(self)

    def __round__(self, ndigits=None):
        return round(float(self), ndigits)

    def _compare(self, other, number_op, tuple_op):
        if isinstance(other, numbers.Real) and not isinstance(other, bool):
            return number_op(float(self), other)
        return tuple_op(self, other)

    def __lt__(self, other):
        return self._compare(other, float.__lt__, tuple.__lt__)

    def __le__(self, other):
        return self._compare(other, float.__le__, tuple.__le__)

    def __gt__(self, other):
        return self._compare(other, float.__gt__, tuple.__gt__)

    def __ge__(self, other):
        return self._compare(other, float.__ge__, tuple.__ge__)

    def __eq__(self, other):
        """Equal to another result with the same fields, or to the tuple it is.

        ``result == (value, (lower, upper))`` works as it did when ``evaluate()``
        returned a plain tuple. A NaN (an undefined value) compares as it does
        in a tuple: equal only to the same NaN object.
        """
        if isinstance(other, CIResult):
            return all(getattr(self, f.name) == getattr(other, f.name)
                       for f in fields(self) if f.compare)
        if isinstance(other, tuple):
            return tuple.__eq__(self, other)
        return NotImplemented

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = tuple.__hash__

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


_FIELD_NAMES = tuple(f.name for f in fields(CIResult))
_TUPLE_FIELDS = ("estimate", "ci_lower", "ci_upper", "extra")


def _rebuild(state: Dict[str, Any]) -> CIResult:
    return CIResult(**state)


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
