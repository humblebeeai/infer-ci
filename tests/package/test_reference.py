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
from infer_ci.intervals.bootstrap import iter_resample_indices
from infer_ci.ci_warnings import (
    ALL_ERRORS,
    LOW_VALID_RESAMPLES,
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
    """Library CIResult equals the reference result: numbers to 1e-12, the rest exactly."""
    assert (lib.n_resamples, lib.n_valid) == (ref["n_resamples"], ref["n_valid"])
    assert lib.warnings == ref["warnings"]
    for key in ("estimate", "ci_lower", "ci_upper"):
        got, want = getattr(lib, key), ref[key]
        if want is None:
            assert got is None, key
        else:
            assert got == pytest.approx(want, abs=1e-12), key


def assert_same_counts(lib, ref):
    d = lib.to_dict()
    assert (d["n_pairs"], d["n_errors"], d["n_persons"]) == \
        (ref["n_pairs"], ref["n_errors"], ref["n_persons"])


# --- library == reference, same seed: values, nulls and warning codes ----------

@pytest.mark.parametrize("ratio", [0.9, 0.0])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("data", ["hand", "random"])
def test_compare_models_equals_reference(metric, data, ratio):
    y, a, b = (Y, A, B) if data == "hand" else random_binary(80, seed=4)
    lib = quiet(compare_models, y, a, b, metric=metric, n_resamples=300, seed=17,
                min_valid_ratio=ratio)
    ref = compare_models_reference(y, a, b, metric, n_resamples=300, seed=17,
                                   min_valid_ratio=ratio)
    for key in ("model_a", "model_b", "diff"):
        assert_same(getattr(lib, key), ref[key])


# Persons who appear in only one kind of pair (review of #90): u0-u9 only in
# genuine pairs, v0-v14 only in impostor pairs, plus shared persons p00-p14.
def one_kind_pairs(seed=7):
    rng = np.random.default_rng(seed)
    pairs = random_pairs(15, 200, seed=6)
    pairs += [(f"u{i}", f"u{i}", float(rng.normal(0.6, 0.2)), True) for i in range(10)]
    pairs += [(f"v{i}", f"v{(i + 1) % 15}", float(rng.normal(0.4, 0.2)), False)
              for i in range(15)]
    return pairs


@pytest.mark.parametrize("ratio", [0.9, 0.0])
@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
@pytest.mark.parametrize("data", ["H4", "random", "one_kind"])
def test_verification_equals_reference(rate, data, ratio):
    pairs = {"H4": H4, "random": random_pairs(15, 200, seed=6),
             "one_kind": one_kind_pairs()}[data]
    lib = quiet(verification_rate_ci, frame(pairs), threshold=0.5, rate=rate,
                n_resamples=300, seed=23, min_valid_ratio=ratio)
    ref = verification_reference(pairs, 0.5, rate, n_resamples=300, seed=23,
                                 min_valid_ratio=ratio)
    assert_same(lib, ref)
    assert_same_counts(lib, ref)


def test_one_kind_persons_are_not_units():
    pairs = one_kind_pairs()
    assert verification_reference(pairs, 0.5, "FNMR", 10, 0)["n_persons"] == 15 + 10
    assert verification_reference(pairs, 0.5, "FMR", 10, 0)["n_persons"] == 15 + 15


# Edge cases: the reference applies the output rules itself, and the library agrees.
EDGE = {
    "zero_denominator": ("cm", ([1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], "precision")),
    "single_class": ("cm", ([0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], "accuracy")),
    "single_person_fnmr": ("v", (ONE, "FNMR")),
    "single_person_fmr": ("v", (ONE, "FMR")),
    "zero_errors": ("v", (H5, "FNMR")),
    "all_errors": ("v", ([(f"p{i}", f"p{i}", 0.1, True) for i in range(40)], "FNMR")),
    "no_eligible_pairs": ("v", ([p for p in H4 if p[3]], "FMR")),
    "low_valid": ("v", ([("A", "B", 0.6, False), ("A", "A", 0.9, True),
                         ("B", "B", 0.2, True), ("C", "C", 0.8, True)], "FMR")),
}
EXPECTED_CODES = {
    "zero_denominator": None, "single_class": None,
    "single_person_fnmr": [SINGLE_PERSON], "single_person_fmr": [SINGLE_PERSON, ZERO_DENOMINATOR],
    "zero_errors": [ZERO_ERRORS], "all_errors": [ALL_ERRORS],
    "no_eligible_pairs": [ZERO_DENOMINATOR, LOW_VALID_RESAMPLES],
    "low_valid": [ALL_ERRORS, LOW_VALID_RESAMPLES],
}


@pytest.mark.parametrize("case", sorted(EDGE))
def test_edge_cases_equal_reference(case):
    kind, args = EDGE[case]
    if kind == "cm":
        y, a, b, metric = args
        lib = quiet(compare_models, y, a, b, metric=metric, n_resamples=100, seed=0)
        ref = compare_models_reference(y, a, b, metric, n_resamples=100, seed=0)
        for key in ("model_a", "model_b", "diff"):
            assert_same(getattr(lib, key), ref[key])
        return
    pairs, rate = args
    lib = quiet(verification_rate_ci, frame(pairs), threshold=0.5, rate=rate,
                n_resamples=100, seed=0)
    ref = verification_reference(pairs, 0.5, rate, n_resamples=100, seed=0)
    assert ref["warnings"] == EXPECTED_CODES[case]  # the rule, written down
    assert_same(lib, ref)
    assert_same_counts(lib, ref)


H7 = H4 + [("D", "D", 0.2, True), ("E", "F", 0.7, False)]


@pytest.mark.parametrize("rate, value, units", [("FMR", F(3, 4), 5), ("FNMR", F(2, 4), 4)])
def test_h7_persons_in_only_one_kind_of_pair(rate, value, units):
    ref = verification_reference(H7, 0.5, rate, n_resamples=50, seed=0, min_valid_ratio=0.0)
    assert exact(ref["estimate"], value) and ref["n_persons"] == units
    lib = quiet(verification_rate_ci, frame(H7), threshold=0.5, rate=rate,
                n_resamples=50, seed=0, min_valid_ratio=0.0)
    assert_same(lib, ref)
    assert_same_counts(lib, ref)


def test_valid_share_exactly_at_min_valid_ratio_keeps_the_interval():
    # Rule 2 uses "fewer than": n_valid == min_valid_ratio * n_resamples is enough.
    # 64 resamples, so k / 64 is exact in binary floating point.
    pairs = EDGE["low_valid"][1][0]
    k = verification_reference(pairs, 0.5, "FMR", 64, seed=3, min_valid_ratio=0.0)["n_valid"]
    assert 0 < k < 64
    for ratio, low_valid in ((k / 64, False), ((k + 1) / 64, True)):
        ref = verification_reference(pairs, 0.5, "FMR", 64, seed=3, min_valid_ratio=ratio)
        lib = quiet(verification_rate_ci, frame(pairs), threshold=0.5, rate="FMR",
                    n_resamples=64, seed=3, min_valid_ratio=ratio)
        assert (LOW_VALID_RESAMPLES in ref["warnings"]) is low_valid
        assert (ref["ci_lower"] is None) is low_valid
        assert_same(lib, ref)
