"""Input checks, written once and used by every metric.

Labels, shapes, numbers, the confidence level, resample counts and seeds are
checked here, so that the same input gets the same answer whichever function
it is passed to.
"""

import difflib
import numbers
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

SeedLike = Optional[Union[int, np.integer]]


MAX_SEED = 2 ** 32 - 1


# --- labels ---

def flatten_column(values) -> np.ndarray:
    """``values`` as an array, with a single column of shape (n, 1) flattened to (n,).

    A column holds one value per row, so it can only be read one way. Other
    shapes are returned as they are.
    """
    values = np.asarray(values)
    if values.ndim == 2 and values.shape[1] == 1:
        return values.ravel()
    return values


def one_dimensional(values, name: str) -> np.ndarray:
    """``values`` as a one-dimensional array, accepting a single column of shape (n, 1).

    Anything with more columns or more dimensions raises ``ValueError``.
    """
    values = flatten_column(values)
    if values.ndim > 1:
        raise ValueError(
            f"{name} must be one-dimensional or a single column, got shape {values.shape}.")
    return values


def binarize_labels(y_true: List, y_pred: List, pos_label: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """Map binary labels to 0/1, with ``pos_label`` as 1.

    With ``pos_label=None`` (the default), the labels must be 0 and 1 and class 1
    is positive, as before. Other labels, such as strings or ``{1, 2}``, need an
    explicit ``pos_label``, so that two labels are never treated as binary by
    accident.

    With an explicit ``pos_label``, labels can be numbers, strings or booleans.
    At most two distinct labels may appear across ``y_true`` and ``y_pred``. When
    two labels appear, ``pos_label`` must be one of them; when only one label
    appears, it is positive if it equals ``pos_label`` and negative otherwise.

    A single column of shape (n, 1) is read as n labels and returned flat.

    Raises
    ------
    ValueError
        If ``pos_label`` is None and a label is not 0 or 1, if more than two
        labels appear, if two labels appear and neither is ``pos_label``, or
        if an input has more than one column.
    """
    y_true = one_dimensional(y_true, "y_true")
    y_pred = one_dimensional(y_pred, "y_pred")
    check_same_length(y_true, y_pred)
    labels = set(y_true.tolist()) | set(y_pred.tolist())
    if pos_label is None:
        if len(labels) > 2:
            raise ValueError(
                f"Labels must be binary values, but there are {len(labels)} classes: "
                f"{sorted_labels(labels)}.")
        if not labels <= {0, 1}:
            raise ValueError(
                "Labels must be binary values (0 or 1), or pass pos_label to choose the positive "
                f"class; the labels are {sorted_labels(labels)}.")
        return y_true.astype(int), y_pred.astype(int)
    if len(labels) > 2:
        raise ValueError(
            f"This metric is supported only for binary classification, but the labels are {sorted_labels(labels)}.")
    if len(labels) == 2 and pos_label not in labels:
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels {sorted_labels(labels)}.")
    if y_true.size == 0 or y_pred.size == 0:
        return y_true.astype(int), y_pred.astype(int)
    to_binary = np.vectorize(lambda label: int(label == pos_label), otypes=[int])
    return to_binary(y_true), to_binary(y_pred)


def check_same_length(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Raise ``ValueError`` when the two inputs have a different number of rows.

    numpy would repeat an input of length 1 for every row of the other one, and
    the metric would be a number. A single number (not a list) is left alone:
    repeating it is what the caller asks for.
    """
    if y_true.ndim and y_pred.ndim and len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have the same length, "
            f"but they have {len(y_true)} and {len(y_pred)} rows.")


def sorted_labels(labels) -> list:
    """Labels in a stable order for error messages (mixed types sort by repr)."""
    try:
        return sorted(labels)
    except TypeError:
        return sorted(labels, key=repr)


def check_binary(y_true, y_pred, pos_label) -> Tuple[np.ndarray, np.ndarray]:
    y_true = flatten_column(y_true)
    y_pred = flatten_column(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be one-dimensional and of equal length")
    if y_true.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    labels = np.unique(np.concatenate([y_true, y_pred])).tolist()
    if len(labels) > 2:
        raise ValueError(f"binary metrics need at most two labels, got {labels}")
    if len(labels) == 2 and not any(label == pos_label for label in labels):
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels {labels}")
    return y_true == pos_label, y_pred == pos_label


# --- numbers ---

def numeric_values(values) -> np.ndarray:
    raw = np.asarray(values)
    # True/False or text are not numbers here: float(True) would silently be 1.0.
    # A list like [1.0, True] already becomes float64 in numpy, so check its items.
    items = raw.ravel() if raw.dtype.kind == "O" else (
        values if isinstance(values, (list, tuple)) else ())
    if raw.dtype.kind in "bUSa" or any(
            isinstance(v, (bool, np.bool_, str, bytes)) for v in items):
        raise ValueError("values must be numbers, not booleans or text")
    try:
        x = raw.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError("values must be numbers") from None
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if x.size and not np.isfinite(x).all():
        raise ValueError("values must not contain missing or infinite values")
    return x


# --- confidence level and resample counts ---

def check_confidence(confidence: float) -> None:
    if isinstance(confidence, (bool, np.bool_)) or not isinstance(confidence, numbers.Real):
        raise TypeError(f"confidence must be a number between 0 and 1, got {confidence!r}")
    if not 0 < confidence < 1:
        hint = f"; for a {confidence:g}% interval pass {confidence / 100:g}" if 50 <= confidence < 100 else ""
        raise ValueError(f"confidence must be between 0 and 1, both excluded, got {confidence!r}{hint}")


def check_method(method: str, available: Sequence[str]) -> None:
    if method not in available:
        raise ValueError(f"Unknown method {method!r}. Available: {', '.join(available)}")


def check_zero_one(y_true, y_pred) -> None:
    """Raise ``ValueError`` unless every label is between 0 and 1."""
    for name, values in (("y_true", y_true), ("y_pred", y_pred)):
        if np.min(values) < 0 or np.max(values) > 1:
            raise ValueError(
                f"This metric is supported only for binary classification: {name} must hold 0 and 1.")


# --- keyword arguments of the metric functions ---

#: Arguments that at least one metric function uses. One that this metric does
#: not use is accepted in silence, so that one set of arguments can be passed
#: to several metrics.
KNOWN_ARGUMENTS = frozenset({
    "n_resamples", "random_state", "seed", "plot", "plot_per_class", "compute_ci", "pos_label",
    "average", "labels", "multi_class", "delta", "num_features", "metric_name", "return_samples",
})

_PACKAGE_FOLDER = os.path.dirname(os.path.abspath(__file__)) + os.sep


def callers_stacklevel() -> int:
    """The ``stacklevel`` that points a warning of the calling function at the user's line."""
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and os.path.abspath(
            frame.f_code.co_filename).startswith(_PACKAGE_FOLDER):
        frame, level = frame.f_back, level + 1
    return level


def check_arguments(kwargs: Dict[str, Any], confidence_level: float,
                    strict: bool = False) -> Dict[str, Any]:
    """Check what every metric function takes; return the keyword arguments to pass on.

    - ``confidence_level`` must be between 0 and 1.
    - ``seed`` becomes ``random_state``, the name the bootstrap helpers use.
    - A name that no metric function knows is left out with a ``FutureWarning``:
      it was ignored up to 0.3.0 and will be an error in the next release. With
      ``strict=True`` it is passed on, for a function that raises a
      ``TypeError`` for it.
    """
    check_confidence(confidence_level)
    options = dict(kwargs)
    seed = options.pop("seed", None)
    if seed is not None:
        if options.get("random_state") is not None:
            raise ValueError("Pass seed= or random_state=, not both.")
        options["random_state"] = check_seed(seed)
    if strict:
        return options
    for name in [name for name in options if name not in KNOWN_ARGUMENTS]:
        del options[name]
        close = difflib.get_close_matches(name, sorted(KNOWN_ARGUMENTS), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        warnings.warn(
            f"Unknown argument {name!r} is ignored.{hint} It will raise a TypeError in the "
            "next release.", FutureWarning, stacklevel=callers_stacklevel())
    return options


def emit_recorded(item: warnings.WarningMessage, registry: dict) -> None:
    """Emit a recorded warning again, at its own line and from its own module.

    Without the module name, a filter such as
    ``warnings.filterwarnings("ignore", module="scipy")`` would not match it.
    """
    module = next((name for name, loaded in list(sys.modules.items())
                   if getattr(loaded, "__file__", None) == item.filename), None)
    # A notebook cell has no module. Python drops a warning with module=None.
    known = {} if module is None else {"module": module}
    warnings.warn_explicit(item.message, item.category, item.filename, item.lineno,
                           registry=registry, **known)


def _is_count(value) -> bool:
    """A positive integer that is not a bool (``True`` is an int in Python)."""
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)) and value >= 1)


def check_counts(n_resamples: int, chunk_size: Optional[int]) -> None:
    if not _is_count(n_resamples):
        raise ValueError("n_resamples must be a positive integer")
    if chunk_size is not None and not _is_count(chunk_size):
        raise ValueError("chunk_size must be a positive integer or None")


# --- seeds ---

def resolve_seed(seed: SeedLike = None) -> int:
    """Return a concrete integer seed; with ``None``, draw a fresh one below 2**32."""
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint32)[0])
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return int(seed)


def check_seed(seed) -> int:
    """A seed= value as a plain int; ``TypeError``/``ValueError`` if it cannot be a seed."""
    seed = resolve_seed(seed)
    if seed > MAX_SEED:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    return seed


def draw_seed() -> int:
    """A seed for a run that was given none, drawn from numpy's global generator.

    Up to 0.3.0 an unseeded bootstrap used the global generator directly, so
    ``np.random.seed(...)`` before the call made it repeatable. Drawing the
    seed from the same generator keeps that, and the seed can be recorded.
    """
    return int(np.random.randint(0, 2 ** 32, dtype=np.uint32))
