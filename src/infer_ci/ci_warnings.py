"""Warning codes for results that need care when reading them.

Each code has one plain-language sentence. New APIs return the codes in
``CIResult.warnings`` and also emit an :class:`InferCIWarning`, so they show up
both in saved results and in an interactive session.

The full reference, with what to do for each code, is in
``docs/getting-started/error-codes.md``.
"""

import warnings
from typing import Dict, Iterable, List, Optional

ZERO_DENOMINATOR = "ZERO_DENOMINATOR"
LOW_VALID_RESAMPLES = "LOW_VALID_RESAMPLES"
ZERO_ERRORS = "ZERO_ERRORS"
ALL_ERRORS = "ALL_ERRORS"
SINGLE_PERSON = "SINGLE_PERSON"
SINGLE_CLASS = "SINGLE_CLASS"
GROUPS_IGNORED = "GROUPS_IGNORED"
INTERVAL_UNDEFINED = "INTERVAL_UNDEFINED"
VALUE_UNDEFINED = "VALUE_UNDEFINED"
EMPTY_CLASS = "EMPTY_CLASS"
JACKKNIFE_MEDIAN = "JACKKNIFE_MEDIAN"

#: Code -> one-sentence message.
WARNING_MESSAGES: Dict[str, str] = {
    ZERO_DENOMINATOR: (
        "The metric is undefined on this data because its denominator is zero "
        "(for example, precision with no positive predictions), so it is reported "
        "as null, not 0."
    ),
    LOW_VALID_RESAMPLES: (
        "Too few resamples gave a defined value, so the confidence interval is "
        "not reported."
    ),
    ZERO_ERRORS: (
        "Zero errors were observed; a [0, 0] interval does not mean errors are "
        "impossible."
    ),
    ALL_ERRORS: (
        "Every trial was an error; a [1, 1] interval does not mean errors are "
        "certain, and a 100% error rate usually means the threshold or the labels "
        "are wrong."
    ),
    SINGLE_PERSON: (
        "Only one person or group is in the data used (for FMR and FNMR, in the "
        "pairs the rate uses), so a person-level confidence interval cannot be "
        "computed."
    ),
    SINGLE_CLASS: (
        "Only one class appears in the true labels, so metrics that need the other "
        "class are undefined; check that pos_label matches your labels."
    ),
    GROUPS_IGNORED: (
        "groups was given with method='wilson', which treats every row as "
        "independent and ignores the groups; if the same people repeat, the "
        "interval can be too narrow."
    ),
    INTERVAL_UNDEFINED: (
        "The method could not compute a confidence interval on this data (for "
        "example bootstrap_bca with many equal values), so the interval is not "
        "reported; try method='bootstrap_percentile'."
    ),
    VALUE_UNDEFINED: (
        "The metric could not be computed on this data (for example missing or "
        "infinite values in the input, empty input, or AUC with one class), so it "
        "is reported as null."
    ),
    EMPTY_CLASS: (
        "A class has a zero denominator in a macro average (for precision it is "
        "never predicted, for recall it is not in the true labels), so it counts "
        "as 0 in the average, as in scikit-learn; the interval does not cover the "
        "uncertainty of that class."
    ),
    JACKKNIFE_MEDIAN: (
        "The jackknife interval of a median is not reliable and is often far too "
        "narrow; use method='bootstrap_bca' or 'bootstrap_percentile'."
    ),
}

#: All codes, in a stable order.
WARNING_CODES = tuple(WARNING_MESSAGES)


class InferCIWarning(UserWarning):
    """Warning emitted by infer-ci; ``code`` holds the warning code."""

    def __init__(self, code: str, message: Optional[str] = None):
        self.code = code
        self._text = f"{code}: {message or WARNING_MESSAGES[code]}"
        # Keep the constructor arguments in ``args`` so the warning can be
        # rebuilt from them (pickle, copy, pytest-xdist).
        super().__init__(code, message)

    def __str__(self) -> str:
        return self._text


def check_code(code: str) -> str:
    """Return ``code`` if it is a known warning code, else raise ``ValueError``."""
    if code not in WARNING_MESSAGES:
        raise ValueError(f"unknown warning code {code!r}; choose from {list(WARNING_CODES)}")
    return code


def warning_entries(codes: Iterable[str]) -> List[Dict[str, str]]:
    """``[{"code": ..., "message": ...}, ...]`` for the given codes, in order."""
    return [{"code": check_code(c), "message": WARNING_MESSAGES[c]} for c in codes]


def emit(codes: Iterable[str], stacklevel: int = 3) -> None:
    """Emit one :class:`InferCIWarning` per code."""
    for code in codes:
        warnings.warn(InferCIWarning(check_code(code)), stacklevel=stacklevel)
