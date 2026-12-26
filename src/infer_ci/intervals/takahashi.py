"""Normal-approximation intervals for precision, recall and F1.

Micro and macro averages follow Takahashi et al. (2022),
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/ ; the binary F1 interval
is a delta-method derivation in the same spirit, from the derivatives of F1
with respect to the cells of the 2x2 confusion matrix.

Every function takes the value and the counts it was computed from, and returns
``(lower, upper)`` clipped to [0, 1]. The values themselves are computed in
``classification/_formulas.py``.
"""

import numpy as np
from scipy.stats import norm

from .clipping import clip_unit_interval


def _normal_interval(value, variance, confidence_level):
    alpha = 1 - confidence_level
    z = norm.ppf(1 - alpha / 2)
    ci = value - z * np.sqrt(variance), value + z * np.sqrt(variance)
    return clip_unit_interval(ci)


def micro_interval(value, n, confidence_level):
    """Interval for a micro average, which is one proportion of ``n`` rows."""
    variance = value * (1 - value) / n
    return _normal_interval(value, variance, confidence_level)


def macro_rate_interval(value, per_class, totals, p, n, confidence_level, axis):
    """Interval for macro precision (``axis=0``) or macro recall (``axis=1``).

    ``p`` is the confusion matrix as proportions, ``totals`` its column sums
    (precision) or row sums (recall), ``per_class`` the per-class rates and
    ``n`` the number of rows.
    """
    derivative = np.diag((1 - per_class) / (len(p) * totals))
    for i in range(len(p)):
        indices = [j for j in range(len(p)) if i != j]
        if axis == 0:
            derivative[indices, i] -= per_class[i] / (len(p) * totals[i])
        else:
            derivative[i, indices] -= per_class[i] / (len(p) * totals[i])
    p = p.flatten()
    derivative = derivative.flatten()
    variance = np.diag(p) - np.outer(p, p)

    delta_method_variance = derivative.transpose().dot(variance).dot(derivative)
    delta_method_variance = delta_method_variance / n
    return _normal_interval(value, delta_method_variance, confidence_level)


def binary_f1_interval(f1, p, n, confidence_level):
    """Delta-method interval for binary F1; ``p`` is the 2x2 matrix as proportions."""
    denom = p[0][1] + p[1][0] + 2 * p[1][1]
    derivative = np.array(
        [0, -f1 / denom, -f1 / denom, 2 * (1 - f1) / denom])
    p = p.flatten()
    variance = np.diag(p) - np.outer(p, p)
    delta_method_variance = derivative.transpose().dot(variance).dot(derivative)
    delta_method_variance = delta_method_variance / n
    return _normal_interval(f1, delta_method_variance, confidence_level)


def macro_f1_interval(f1, f1i, FP, FN, TP, CM, n_rows, confidence_level):
    """Interval for macro F1; ``f1i`` holds the per-class F1 values."""
    # Breaking down the equation for Var(MACROF1) in 3.2
    # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8936911/#APP1

    # Takahashi et al. (2022), eq. for Var(maF1), with cell
    # proportions p_ij (not counts):
    # a_i = p_i. + p_.i - 2 p_ii, b_i = p_i. + p_.i
    n = CM.sum()
    a = (FP + FN) / n
    b = (TP + FP + TP + FN) / n + 1e-7
    first_term = f1i * a / (b**2) * (f1i / 2 + a / b)

    second_term = 0
    for i in range(CM.shape[0]):
        for j in range(CM.shape[1]):
            if i == j:
                continue
            second_term += (CM[j][i] / n) * f1i[i] * f1i[j] / (b[i] * b[j])

    variance = 2 * (first_term.sum() + second_term) / (len(f1i) ** 2)
    variance = variance / n_rows
    return _normal_interval(f1, variance, confidence_level)
