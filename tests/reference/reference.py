"""Deliberately simple reference implementation (INF-63, plan D-2).

Written from the specification, not from the library code, and kept slow and
obvious on purpose: plain Python loops, one resample and one row or pair at a
time. It does **not** import infer_ci. Acceptance expected results (A8) are
generated from this file, so acceptance is not circular.

Shared conventions with the library (part of the specification):

- Draws: ``numpy.random.default_rng(seed).integers(0, n_units, size=(n_resamples, n_units))``.
  Row r is resample r: the indices of the drawn units, in order.
- Units: for ``compare_models`` each row is a unit. For FMR/FNMR the units are
  the distinct person keys of both key columns, **sorted**, so unit k is the
  k-th key in sorted order.
- Interval: two-sided percentile of the defined (finite) resample values,
  linear interpolation between order statistics (Hyndman & Fan type 7).
- Undefined values are ``nan`` here (``None`` / ``null`` in the library output).
"""

import math

import numpy as np

METRICS = ("accuracy", "precision", "recall", "f1")


# --- shared helpers ----------------------------------------------------------

def draws(n_units, n_resamples, seed):
    """All resamples as an ``(n_resamples, n_units)`` array of drawn unit indices."""
    return np.random.default_rng(seed).integers(0, n_units, size=(n_resamples, n_units))


def divide(num, den):
    """num / den, or nan when den is 0 (never 0 for an undefined value)."""
    return num / den if den else math.nan


def percentile_interval(values, confidence):
    """(lower, upper, n_valid) over the finite values; type-7 quantiles written out by hand."""
    valid = sorted(v for v in values if math.isfinite(v))
    if not valid:
        return math.nan, math.nan, 0
    alpha = 1 - confidence

    def quantile(p):
        h = (len(valid) - 1) * p
        lo = math.floor(h)
        hi = min(lo + 1, len(valid) - 1)
        return valid[lo] + (h - lo) * (valid[hi] - valid[lo])

    return quantile(alpha / 2), quantile(1 - alpha / 2), len(valid)


# --- compare_models: paired B - A --------------------------------------------

def binary_metric(y_true, y_pred, metric, pos_label=1):
    """One binary metric for one sample, counted row by row."""
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        t, p = t == pos_label, p == pos_label
        if t and p:
            tp += 1
        elif p:
            fp += 1
        elif t:
            fn += 1
        else:
            tn += 1
    if metric == "accuracy":
        return divide(tp + tn, tp + fp + fn + tn)
    if metric == "precision":
        return divide(tp, tp + fp)
    if metric == "recall":
        return divide(tp, tp + fn)
    if metric == "f1":
        return divide(2 * tp, 2 * tp + fp + fn)
    raise ValueError(metric)


def paired_values(y_true, pred_a, pred_b, rows, metric, pos_label=1):
    """(A, B, B - A) on the resample given by ``rows``; B - A is nan unless both are defined."""
    y = [y_true[i] for i in rows]
    a = binary_metric(y, [pred_a[i] for i in rows], metric, pos_label)
    b = binary_metric(y, [pred_b[i] for i in rows], metric, pos_label)
    diff = b - a if math.isfinite(a) and math.isfinite(b) else math.nan
    return a, b, diff


def compare_models_reference(y_true, pred_a, pred_b, metric, n_resamples, seed,
                             confidence=0.95, pos_label=1):
    """Estimate and interval for A, B and B - A, one resample at a time."""
    y_true, pred_a, pred_b = list(y_true), list(pred_a), list(pred_b)
    n = len(y_true)
    full = paired_values(y_true, pred_a, pred_b, range(n), metric, pos_label)
    per_resample = [paired_values(y_true, pred_a, pred_b, rows, metric, pos_label)
                    for rows in draws(n, n_resamples, seed)]
    out = {}
    for k, key in enumerate(("model_a", "model_b", "diff")):
        lo, hi, n_valid = percentile_interval([v[k] for v in per_resample], confidence)
        out[key] = {"estimate": full[k], "ci_lower": lo, "ci_upper": hi, "n_valid": n_valid}
    return out


# --- verification_rate_ci: person-level FMR / FNMR ---------------------------

def weighted_rate(pairs, threshold, rate, times_drawn):
    """FMR or FNMR when person k was drawn ``times_drawn[k]`` times.

    ``pairs`` is a list of (person_a, person_b, score, same_person). Genuine
    pairs weigh m_a, impostor pairs m_a * m_b, in both the error and the pair count.
    """
    errors = total = 0
    for a, b, score, same in pairs:
        if rate == "FNMR" and same:
            weight, error = times_drawn.get(a, 0), score < threshold
        elif rate == "FMR" and not same:
            weight, error = times_drawn.get(a, 0) * times_drawn.get(b, 0), score >= threshold
        else:
            continue
        total += weight
        errors += weight * error
    return divide(errors, total)


def verification_reference(pairs, threshold, rate, n_resamples, seed, confidence=0.95):
    """FMR or FNMR with a person-level interval, one resample and one pair at a time."""
    pairs = list(pairs)
    persons = sorted({p for a, b, _, _ in pairs for p in (a, b)})
    everyone_once = {p: 1 for p in persons}
    eligible = [p for p in pairs if bool(p[3]) == (rate == "FNMR")]
    values = []
    for drawn in draws(len(persons), n_resamples, seed):
        times_drawn = {}
        for k in drawn:
            times_drawn[persons[k]] = times_drawn.get(persons[k], 0) + 1
        values.append(weighted_rate(pairs, threshold, rate, times_drawn))
    lo, hi, n_valid = percentile_interval(values, confidence)
    return {
        "estimate": weighted_rate(pairs, threshold, rate, everyone_once),
        "ci_lower": lo, "ci_upper": hi, "n_valid": n_valid,
        "n_pairs": len(eligible),
        "n_errors": sum(1 for _, _, score, same in eligible
                        if (score < threshold if same else score >= threshold)),
        "n_persons": len(persons),
    }
