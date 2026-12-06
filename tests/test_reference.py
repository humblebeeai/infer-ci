"""Hand-checked cases and library-vs-reference agreement (INF-63).

The working for every H-case is in tests/reference/HAND_CHECKS.md.
"""

import math
import warnings
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest

from infer_ci import InferCIWarning, compare_models, verification_rate_ci
from infer_ci.bootstrap_engine import iter_resample_indices
from infer_ci.ci_warnings import (
    SINGLE_CLASS,
    SINGLE_PERSON,
    ZERO_DENOMINATOR,
    ZERO_ERRORS,
)
from tests.reference.reference import (
    METRICS,
    compare_models_reference,
    draws,
    paired_values,
    verification_reference,
    weighted_rate,
)

Y = [1, 1, 1, 0, 0, 0]
A = [1, 1, 0, 1, 0, 0]
B = [1, 1, 1, 1, 1, 0]

H4 = [("A", "B", 0.6, False), ("B", "A", 0.3, False), ("A", "C", 0.9, False),
      ("A", "A", 0.8, True), ("B", "B", 0.4, True), ("C", "C", 0.7, True)]
H5 = [("A", "B", 0.5, False), ("B", "A", 0.1, False),
      ("A", "A", 0.5, True), ("B", "B", 0.9, True)]
COLUMNS = ["person_a_key", "person_b_key", "score", "same_person"]


def frame(pairs):
    return pd.DataFrame(pairs, columns=COLUMNS)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InferCIWarning)
        return fn(*args, **kwargs)


def exact(value, fraction):
    return value == pytest.approx(float(fraction), abs=1e-15)


# --- H1-H3: compare_models ---------------------------------------------------

H1 = {"accuracy": (F(2, 3), F(2, 3)), "precision": (F(2, 3), F(3, 5)),
      "recall": (F(2, 3), F(1)), "f1": (F(2, 3), F(3, 4))}


@pytest.mark.parametrize("metric", METRICS)
def test_h1_full_sample(metric):
    a, b = H1[metric]
    ref = paired_values(Y, A, B, range(6), metric)
    assert exact(ref[0], a) and exact(ref[1], b) and exact(ref[2], b - a)
    lib = quiet(compare_models, Y, A, B, metric=metric, n_resamples=50, seed=0)
    assert exact(lib.model_a.estimate, a) and exact(lib.model_b.estimate, b)
    assert exact(lib.diff.estimate, b - a)


H2 = {"accuracy": (F(2, 3), F(5, 6)), "precision": (F(2, 3), F(3, 4)),
      "recall": (F(2, 3), F(1)), "f1": (F(2, 3), F(6, 7))}


@pytest.mark.parametrize("metric", METRICS)
def test_h2_one_paired_resample(metric):
    a, b = H2[metric]
    ref = paired_values(Y, A, B, [0, 0, 2, 3, 5, 5], metric)
    assert exact(ref[0], a) and exact(ref[1], b) and exact(ref[2], b - a)


def test_h3_undefined_model_makes_the_difference_undefined():
    a, b, diff = paired_values(Y, A, B, [2, 2, 4, 4, 5, 5], "precision")
    assert math.isnan(a) and exact(b, F(1, 2)) and math.isnan(diff)


# --- H4-H5: FMR / FNMR -------------------------------------------------------

def test_h4_full_sample():
    ref = verification_reference(H4, 0.5, "FMR", n_resamples=10, seed=0)
    assert exact(ref["estimate"], F(2, 3)) and (ref["n_pairs"], ref["n_errors"]) == (3, 2)
    assert exact(verification_reference(H4, 0.5, "FNMR", 10, 0)["estimate"], F(1, 3))
    for rate, value in (("FMR", F(2, 3)), ("FNMR", F(1, 3))):
        lib = quiet(verification_rate_ci, frame(H4), threshold=0.5, rate=rate,
                    n_resamples=50, seed=0)
        assert exact(lib.estimate, value)


def test_h4_person_weights_and_both_directions():
    m = {"A": 2, "B": 1}  # units 0, 0, 1 of the sorted persons A, B, C
    assert exact(weighted_rate(H4, 0.5, "FMR", m), F(1, 2))
    assert exact(weighted_rate(H4, 0.5, "FNMR", m), F(1, 3))


def test_h5_score_at_the_threshold_is_a_match():
    fmr = quiet(verification_rate_ci, frame(H5), threshold=0.5, rate="FMR",
                n_resamples=200, seed=0)
    assert exact(fmr.estimate, F(1, 2)) and fmr.to_dict()["n_errors"] == 1
    assert exact(verification_reference(H5, 0.5, "FMR", 10, 0)["estimate"], F(1, 2))


# --- H6: expected nulls and warning codes ------------------------------------

def test_h6a_zero_denominator():
    r = quiet(compare_models, [1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0],
              metric="precision", n_resamples=100, seed=0)
    assert r.model_a.estimate == 1.0
    assert r.model_b.estimate is None and ZERO_DENOMINATOR in r.model_b.warnings
    assert r.diff.estimate is None and ZERO_DENOMINATOR in r.diff.warnings


def test_h6b_single_class():
    r = quiet(compare_models, [0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0],
              metric="accuracy", n_resamples=100, seed=0)
    assert (r.model_a.estimate, r.model_b.estimate, r.diff.estimate) == (0.75, 1.0, 0.25)
    for res in (r.model_a, r.model_b, r.diff):
        assert SINGLE_CLASS in res.warnings


ONE = [("A", "A", 0.9, True), ("A", "A", 0.3, True)]


def test_h6c_single_person():
    r = quiet(verification_rate_ci, frame(ONE), threshold=0.5, rate="FNMR",
              n_resamples=100, seed=0)
    assert r.estimate == 0.5 and r.ci_lower is None and r.ci_upper is None
    assert r.warnings == [SINGLE_PERSON] and (r.n_resamples, r.n_valid) == (None, None)


def test_h6d_single_person_fmr():
    r = quiet(verification_rate_ci, frame(ONE), threshold=0.5, rate="FMR",
              n_resamples=100, seed=0)
    assert r.estimate is None and r.warnings == [SINGLE_PERSON, ZERO_DENOMINATOR]


def test_h6e_zero_errors():
    r = quiet(verification_rate_ci, frame(H5), threshold=0.5, rate="FNMR",
              n_resamples=200, seed=0)
    assert r.estimate == 0.0 and (r.ci_lower, r.ci_upper) == (0.0, 0.0)
    assert r.warnings == [ZERO_ERRORS]
    ref = verification_reference(H5, 0.5, "FNMR", 200, 0)
    assert (ref["ci_lower"], ref["ci_upper"], ref["n_valid"]) == (0.0, 0.0, 200)


# --- the reference is independent of the library ----------------------------

@pytest.mark.parametrize("n_units, n_resamples, chunk", [(7, 1000, 37), (200, 99, None),
                                                         (1, 20, 3)])
def test_reference_draws_equal_the_engine_draws(n_units, n_resamples, chunk):
    engine = np.concatenate(list(iter_resample_indices(n_units, n_resamples, 5, chunk)))
    assert np.array_equal(draws(n_units, n_resamples, 5), engine)


def random_binary(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    return y, np.where(rng.random(n) < 0.8, y, 1 - y), np.where(rng.random(n) < 0.9, y, 1 - y)


def random_pairs(n_persons, n_pairs, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n_persons, n_pairs)
    b = np.where(rng.random(n_pairs) < 0.4, a, rng.integers(0, n_persons, n_pairs))
    score = np.where(a == b, rng.normal(0.7, 0.15, n_pairs), rng.normal(0.3, 0.15, n_pairs))
    return [(f"p{x:02d}", f"p{z:02d}", float(s), bool(x == z)) for x, z, s in zip(a, b, score)]


def assert_same(lib, ref):
    assert lib.n_valid == ref["n_valid"]
    for key in ("estimate", "ci_lower", "ci_upper"):
        got, want = getattr(lib, key), ref[key]
        if want is None or (isinstance(want, float) and math.isnan(want)):
            assert got is None, key
        else:
            assert got == pytest.approx(want, abs=1e-12), key


# --- library == reference, same seed ------------------------------------------

@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("data", ["hand", "random"])
def test_compare_models_equals_reference(metric, data):
    y, a, b = (Y, A, B) if data == "hand" else random_binary(80, seed=4)
    lib = quiet(compare_models, y, a, b, metric=metric, n_resamples=300, seed=17,
                min_valid_ratio=0.0)
    ref = compare_models_reference(y, a, b, metric, n_resamples=300, seed=17)
    for key in ("model_a", "model_b", "diff"):
        assert_same(getattr(lib, key), ref[key])


@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
@pytest.mark.parametrize("data", ["H4", "random"])
def test_verification_equals_reference(rate, data):
    pairs = H4 if data == "H4" else random_pairs(15, 200, seed=6)
    lib = quiet(verification_rate_ci, frame(pairs), threshold=0.5, rate=rate,
                n_resamples=300, seed=23, min_valid_ratio=0.0)
    ref = verification_reference(pairs, 0.5, rate, n_resamples=300, seed=23)
    assert_same(lib, ref)
    d = lib.to_dict()
    assert (d["n_pairs"], d["n_errors"], d["n_persons"]) == \
        (ref["n_pairs"], ref["n_errors"], ref["n_persons"])
