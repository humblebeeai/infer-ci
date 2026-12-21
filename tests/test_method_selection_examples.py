"""The worked examples of docs/research/method-selection.md.

Each test runs the code of one example and checks the numbers printed on the page,
so the page fails here first when a code change alters them.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from infer_ci import (accuracy_score, binary_metric_ci, compare_models, tpr_score,
                      verification_rate_ci)
from infer_ci.ci_warnings import ZERO_DENOMINATOR


def quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


# --- Small samples ------------------------------------------------------------

@pytest.mark.parametrize("method, lower, upper", [
    ("wilson", 0.596, 0.982),
    ("beta", 0.555, 0.997),
    ("normal", 0.714, 1.000),
])
def test_small_sample_recall(method, lower, upper):
    value, (lo, hi) = tpr_score([1] * 10, [1] * 9 + [0], method=method)
    assert value == pytest.approx(0.9)
    assert (lo, hi) == pytest.approx((lower, upper), abs=5e-4)


# --- Class imbalance ----------------------------------------------------------

def imbalanced():
    y_true = np.r_[np.ones(20, int), np.zeros(980, int)]
    y_pred = np.r_[np.ones(15, int), np.zeros(5, int), np.ones(10, int), np.zeros(970, int)]
    return y_true, y_pred


def test_class_imbalance():
    y_true, y_pred = imbalanced()
    acc, acc_ci = accuracy_score(y_true, y_pred)
    rec, rec_ci = tpr_score(y_true, y_pred)
    assert acc == pytest.approx(0.985)
    assert acc_ci == pytest.approx((0.975, 0.991), abs=5e-4)
    assert rec == pytest.approx(0.75)
    assert rec_ci == pytest.approx((0.531, 0.888), abs=5e-4)
    # The point of the example: the rare-class interval is much wider.
    assert rec_ci[1] - rec_ci[0] > 10 * (acc_ci[1] - acc_ci[0])


def test_never_positive_precision_is_undefined():
    y_true, _ = imbalanced()
    r = quiet(binary_metric_ci, y_true, np.zeros(1000, int), "precision", seed=0)
    assert r.estimate is None and r.ci_lower is None and r.ci_upper is None
    assert r.warnings == [ZERO_DENOMINATOR]


# --- Repeated observations ----------------------------------------------------

def test_compare_models_groups_widen_interval():
    rng = np.random.default_rng(67)
    persons = np.repeat(np.arange(40), 10)
    y_true = rng.integers(0, 2, 400)
    gap = rng.normal(0.10, 0.20, 40)[persons]
    p_a = np.full(400, 0.85)
    p_b = np.clip(p_a - gap, 0, 1)
    u = rng.random(400)
    pred_a = np.where(u < p_a, y_true, 1 - y_true)
    pred_b = np.where(u < p_b, y_true, 1 - y_true)

    rows = quiet(compare_models, y_true, pred_a, pred_b, metric="accuracy", seed=0).diff
    grouped = quiet(compare_models, y_true, pred_a, pred_b, metric="accuracy", seed=0,
                    groups=persons).diff
    assert rows.estimate == grouped.estimate == pytest.approx(-0.093, abs=5e-4)
    assert (rows.ci_lower, rows.ci_upper) == pytest.approx((-0.130, -0.055), abs=5e-4)
    assert (grouped.ci_lower, grouped.ci_upper) == pytest.approx((-0.157, -0.030), abs=5e-4)
    assert (grouped.ci_upper - grouped.ci_lower) > 1.5 * (rows.ci_upper - rows.ci_lower)


def verification_pairs():
    rng = np.random.default_rng(67)
    n_persons, images = 20, 3
    person_effect = rng.normal(0, 0.5, n_persons)
    rows = []
    for a in range(n_persons):
        for b in range(a, n_persons):
            for i in range(images):
                for j in range(images):
                    if a == b and i >= j:
                        continue
                    if a == b:
                        score = 3 + rng.normal()
                    else:
                        score = person_effect[a] + person_effect[b] + rng.normal()
                    rows.append((a, b, score, a == b))
    return pd.DataFrame(rows, columns=["person_a_key", "person_b_key", "score", "same_person"])


def test_verification_person_level_is_wider():
    r = quiet(verification_rate_ci, verification_pairs(), threshold=2.0, rate="FMR", seed=0)
    info = r.to_dict()
    assert (info["n_pairs"], info["n_errors"], info["n_persons"]) == (1710, 94, 20)
    assert r.estimate == pytest.approx(0.0550, abs=5e-5)
    assert (r.ci_lower, r.ci_upper) == pytest.approx((0.0182, 0.1080), abs=5e-5)
    lower, upper = proportion_confint(info["n_errors"], info["n_pairs"], method="wilson")
    assert (lower, upper) == pytest.approx((0.0451, 0.0668), abs=5e-5)
    assert (r.ci_upper - r.ci_lower) > 3 * (upper - lower)
