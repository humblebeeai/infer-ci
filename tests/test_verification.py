import json
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from infer_ci import InferCIWarning, verification_rate_ci
from infer_ci.bootstrap_engine import iter_resample_indices, percentile_interval
from infer_ci.ci_warnings import (
    ALL_ERRORS,
    LOW_VALID_RESAMPLES,
    SINGLE_PERSON,
    ZERO_DENOMINATOR,
    ZERO_ERRORS,
)

# Three persons. Threshold 0.5: a pair is a match when score >= 0.5.
#   genuine:  A-A 0.9 (ok), A-A 0.4 (error), B-B 0.8 (ok), C-C 0.3 (error) -> FNMR 2/4
#   impostor: A-B 0.6 (error), A-C 0.2 (ok), B-C 0.55 (error), B-A 0.1 (ok) -> FMR 2/4
PAIRS = pd.DataFrame({
    "person_a_key": ["A", "A", "B", "C", "A", "A", "B", "B"],
    "person_b_key": ["A", "A", "B", "C", "B", "C", "C", "A"],
    "score": [0.9, 0.4, 0.8, 0.3, 0.6, 0.2, 0.55, 0.1],
    "same_person": [True, True, True, True, False, False, False, False],
})


def quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InferCIWarning)
        return verification_rate_ci(*args, **kwargs)


def naive_rate(df, threshold, rate, m):
    """Weighted error rate for draw counts ``m`` (dict person -> times drawn), one pair at a time."""
    err = tot = 0.0
    for a, b, s, same in df[["person_a_key", "person_b_key", "score", "same_person"]].itertuples(index=False):
        if same != (rate == "FNMR"):
            continue
        w = m.get(a, 0) if same else m.get(a, 0) * m.get(b, 0)
        tot += w
        err += w * ((s < threshold) if same else (s >= threshold))
    return err / tot if tot else float("nan")


def naive_ci(df, threshold, rate, n_resamples, seed, confidence=0.95):
    used = df[df["same_person"] == (rate == "FNMR")]  # the pairs the rate uses
    persons = np.unique(np.concatenate([used["person_a_key"], used["person_b_key"]]))
    values = []
    for chunk in iter_resample_indices(len(persons), n_resamples, seed):
        for idx in chunk:
            drawn, counts = np.unique(persons[idx], return_counts=True)
            values.append(naive_rate(df, threshold, rate, dict(zip(drawn, counts))))
    return percentile_interval(np.array(values), confidence)


def random_pairs(n_persons=30, n_pairs=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n_persons, n_pairs)
    b = np.where(rng.random(n_pairs) < 0.4, a, rng.integers(0, n_persons, n_pairs))
    same = a == b
    score = np.where(same, rng.normal(0.7, 0.15, n_pairs), rng.normal(0.3, 0.15, n_pairs))
    return pd.DataFrame({"person_a_key": [f"p{i}" for i in a], "person_b_key": [f"p{i}" for i in b],
                         "score": score, "same_person": same})


# --- hand-checked ------------------------------------------------------------

def test_naive_weighting_by_hand():
    # A drawn twice, B never, C once.
    m = {"A": 2, "C": 1}
    # FNMR: A's pairs count twice (errors 2, pairs 4), C's once (1, 1) -> 3/5
    assert naive_rate(PAIRS, 0.5, "FNMR", m) == pytest.approx(3 / 5)
    # FMR: only A-C survives, weight 2 * 1 = 2, no error -> 0/2
    assert naive_rate(PAIRS, 0.5, "FMR", m) == 0.0


@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
def test_point_estimate_and_counts_by_hand(rate):
    r = quiet(PAIRS, threshold=0.5, rate=rate, n_resamples=200, seed=0)
    assert r.estimate == 0.5 and r.metric == rate
    d = r.to_dict()
    assert (d["n_pairs"], d["n_errors"], d["n_persons"], d["threshold"]) == (4, 2, 3, 0.5)
    assert d["n"] == 4


def test_score_equal_to_threshold_is_a_match():
    r = quiet(PAIRS, threshold=0.55, rate="FMR", n_resamples=50, seed=0)
    assert r.to_dict()["n_errors"] == 2  # A-B 0.6 and B-C 0.55
    r = quiet(PAIRS, threshold=0.8, rate="FNMR", n_resamples=50, seed=0)
    assert r.to_dict()["n_errors"] == 2  # B-B 0.8 is a match


# --- engine equals the naive loop --------------------------------------------

@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
def test_matches_naive_loop_on_the_hand_table(rate):
    r = quiet(PAIRS, threshold=0.5, rate=rate, n_resamples=300, seed=5,
              min_valid_ratio=0.0)
    lo, hi, n_valid = naive_ci(PAIRS, 0.5, rate, 300, 5)
    assert r.n_valid == n_valid
    assert (r.ci_lower, r.ci_upper) == pytest.approx((lo, hi), abs=1e-12)


@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
def test_matches_naive_loop_on_random_pairs(rate):
    df = random_pairs(n_persons=12, n_pairs=150, seed=3)
    r = quiet(df, threshold=0.5, rate=rate, n_resamples=200, seed=9, chunk_size=37)
    lo, hi, n_valid = naive_ci(df, 0.5, rate, 200, 9)
    assert r.n_valid == n_valid
    assert (r.ci_lower, r.ci_upper) == pytest.approx((lo, hi), abs=1e-12)


def test_chunk_size_does_not_change_the_result():
    df = random_pairs(seed=1)
    r1 = quiet(df, threshold=0.5, rate="FMR", n_resamples=300, seed=2)
    r2 = quiet(df, threshold=0.5, rate="FMR", n_resamples=300, seed=2, chunk_size=7)
    assert r1.to_dict() == r2.to_dict()


def test_person_level_interval_is_wider_than_pair_level():
    # 10 persons, many pairs each: resampling persons must give a wider interval
    # than treating the pairs as independent (normal approximation).
    df = random_pairs(n_persons=10, n_pairs=2000, seed=4)
    r = quiet(df, threshold=0.45, rate="FMR", n_resamples=999, seed=0)
    p, n = r.estimate, r.to_dict()["n_pairs"]
    pair_width = 2 * 1.96 * np.sqrt(p * (1 - p) / n)
    assert r.ci_upper - r.ci_lower > pair_width


# --- edge cases and warnings -------------------------------------------------

def test_zero_errors_gives_zero_and_a_zero_interval():
    with pytest.warns(InferCIWarning) as record:
        r = verification_rate_ci(random_pairs(seed=6), threshold=5.0, rate="FMR",
                                 n_resamples=200, seed=0)
    assert r.estimate == 0.0 and (r.ci_lower, r.ci_upper) == (0.0, 0.0)
    assert ZERO_ERRORS in r.warnings
    assert ZERO_ERRORS in [w.message.code for w in record]


@pytest.mark.parametrize("table", ["bootstrap", "single_person"])
def test_warnings_point_at_the_callers_line(table):
    if table == "single_person":  # SINGLE_PERSON
        df, rate = pd.DataFrame({"person_a_key": ["A"] * 2, "person_b_key": ["A"] * 2,
                                 "score": [0.9, 0.8], "same_person": [True] * 2}), "FNMR"
    else:  # ZERO_ERRORS: no impostor pair reaches 5.0
        df, rate = random_pairs(seed=6), "FMR"
    with pytest.warns(InferCIWarning) as record:
        verification_rate_ci(df, threshold=5.0, rate=rate, n_resamples=50, seed=0)
    assert {w.filename for w in record} == {__file__}


def test_pandas_nullable_dtypes_work():
    df = PAIRS.astype({"score": "Float64", "same_person": "boolean"})
    r = quiet(df, threshold=0.5, rate="FNMR", n_resamples=100, seed=2)
    assert r.to_dict() == quiet(PAIRS, threshold=0.5, rate="FNMR", n_resamples=100,
                                seed=2).to_dict()


def test_no_eligible_pairs_gives_null():
    genuine_only = PAIRS[PAIRS["same_person"]]
    r = quiet(genuine_only, threshold=0.5, rate="FMR", n_resamples=100, seed=0)
    assert r.estimate is None and r.ci_lower is None and r.ci_upper is None
    assert ZERO_DENOMINATOR in r.warnings and ZERO_ERRORS not in r.warnings
    assert LOW_VALID_RESAMPLES in r.warnings
    assert (r.to_dict()["n_pairs"], r.to_dict()["n_persons"]) == (0, 0)


def test_single_person_gives_estimate_only():
    one = pd.DataFrame({"person_a_key": ["A"] * 3, "person_b_key": ["A"] * 3,
                        "score": [0.9, 0.4, 0.7], "same_person": [True] * 3})
    with pytest.warns(InferCIWarning):
        r = verification_rate_ci(one, threshold=0.5, rate="FNMR", n_resamples=100, seed=0)
    assert r.estimate == pytest.approx(1 / 3)
    assert r.ci_lower is None and r.ci_upper is None
    assert r.warnings == [SINGLE_PERSON]
    assert r.to_dict()["n_persons"] == 1


def test_single_person_fmr_has_no_impostor_pairs():
    one = pd.DataFrame({"person_a_key": ["A"] * 3, "person_b_key": ["A"] * 3,
                        "score": [0.9, 0.4, 0.7], "same_person": [True] * 3})
    r = quiet(one, threshold=0.5, rate="FMR", n_resamples=100, seed=0)
    assert r.estimate is None and r.ci_lower is None and r.ci_upper is None
    assert r.warnings == [SINGLE_PERSON, ZERO_DENOMINATOR]
    assert (r.n_resamples, r.n_valid) == (None, None)
    assert r.to_dict()["n_pairs"] == 0


def test_every_pair_an_error_gives_one_with_all_errors():
    persons = [f"p{i}" for i in range(40)]
    df = pd.DataFrame({"person_a_key": persons, "person_b_key": persons,
                       "score": [0.1] * 40, "same_person": [True] * 40})
    with pytest.warns(InferCIWarning) as record:
        r = verification_rate_ci(df, threshold=0.5, rate="FNMR", n_resamples=200, seed=0)
    assert r.estimate == 1.0 and (r.ci_lower, r.ci_upper) == (1.0, 1.0)
    assert r.warnings == [ALL_ERRORS]
    assert [w.message.code for w in record] == [ALL_ERRORS]


def test_only_persons_in_eligible_pairs_are_counted():
    # Review example: every genuine pair is p0's; 50 other persons appear only in
    # impostor pairs. FNMR rests on one person, so it must say SINGLE_PERSON
    # (not a zero-width interval from resampling 51 persons).
    others = [f"p{i}" for i in range(1, 51)]
    df = pd.DataFrame({
        "person_a_key": ["p0"] * 40 + others,
        "person_b_key": ["p0"] * 40 + ["p0"] + others[:-1],
        "score": [0.9] * 24 + [0.3] * 16 + [0.1] * 50,
        "same_person": [True] * 40 + [False] * 50,
    })
    for ratio in (0.9, 0.0):
        r = quiet(df, threshold=0.5, rate="FNMR", n_resamples=500, seed=0,
                  min_valid_ratio=ratio)
        assert r.estimate == 0.4 and r.ci_lower is None and r.ci_upper is None
        assert r.warnings == [SINGLE_PERSON] and r.to_dict()["n_persons"] == 1
    fmr = quiet(df, threshold=0.5, rate="FMR", n_resamples=500, seed=0)
    assert fmr.to_dict()["n_persons"] == 51


@pytest.mark.parametrize("rate", ["FMR", "FNMR"])
def test_rows_the_rate_does_not_use_do_not_change_it(rate):
    # FMR depends only on impostor rows and FNMR only on genuine rows, so adding
    # persons who appear only in the other kind of pair changes nothing.
    df = random_pairs(n_persons=20, n_pairs=300, seed=11)
    extra = pd.DataFrame({"person_a_key": ["x1", "x2", "x1"], "person_b_key": ["x1", "x2", "x2"],
                          "score": [0.2, 0.9, 0.95], "same_person": [True, True, False]})
    keep = extra["same_person"] != (rate == "FNMR")  # only rows the rate does not use
    r1 = quiet(df, threshold=0.5, rate=rate, n_resamples=300, seed=4)
    r2 = quiet(pd.concat([df, extra[keep]], ignore_index=True), threshold=0.5, rate=rate,
               n_resamples=300, seed=4)
    assert r1.to_dict() == r2.to_dict()


def test_conflicting_same_person_is_rejected():
    bad = PAIRS.copy()
    bad.loc[4, "same_person"] = True  # A-B marked as the same person
    with pytest.raises(ValueError, match="does not match the two keys.*rows: 4"):
        verification_rate_ci(bad, threshold=0.5, n_resamples=10, seed=0)


@pytest.mark.parametrize("change, match", [
    (dict(rate="EER"), "rate must be"),
    (dict(threshold=float("nan")), "threshold"),
    (dict(confidence=1.0), "confidence"),
    (dict(n_resamples=0), "n_resamples"),
    (dict(min_valid_ratio=2), "min_valid_ratio"),
    (dict(score_col="similarity"), "no column 'similarity'"),
])
def test_invalid_arguments_raise(change, match):
    kwargs = {"threshold": 0.5, "n_resamples": 10, "seed": 0, **change}
    with pytest.raises(ValueError, match=match):
        verification_rate_ci(PAIRS, **kwargs)


def test_invalid_columns_raise():
    df = PAIRS.copy()
    df.loc[0, "score"] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        verification_rate_ci(df, threshold=0.5, n_resamples=10, seed=0)
    df = PAIRS.copy()
    df["person_b_key"] = df["person_b_key"].astype(object)
    df.loc[0, "person_b_key"] = None
    with pytest.raises(ValueError, match="missing values"):
        verification_rate_ci(df, threshold=0.5, n_resamples=10, seed=0)
    df = PAIRS.copy()
    df["same_person"] = ["yes"] * len(df)
    with pytest.raises(ValueError, match="True/False or 1/0"):
        verification_rate_ci(df, threshold=0.5, n_resamples=10, seed=0)
    with pytest.raises(ValueError, match="at least one row"):
        verification_rate_ci(PAIRS.iloc[:0], threshold=0.5, n_resamples=10, seed=0)


@pytest.mark.parametrize("threshold", ["0.5", True, None, float("inf")])
def test_threshold_must_be_a_real_number(threshold):
    with pytest.raises(ValueError, match="threshold must be a finite number"):
        verification_rate_ci(PAIRS, threshold=threshold, n_resamples=10, seed=0)


@pytest.mark.parametrize("scores", [
    [str(s) for s in PAIRS["score"]],          # text that looks like numbers
    list(PAIRS["same_person"]),                # True/False: probably the wrong column
])
def test_scores_must_be_numbers(scores):
    df = PAIRS.assign(score=scores)
    with pytest.raises(ValueError, match="must hold numbers"):
        verification_rate_ci(df, threshold=0.5, n_resamples=10, seed=0)


def test_columns_of_different_length_are_rejected():
    data = {c: list(PAIRS[c]) for c in PAIRS.columns}
    data["score"] = data["score"][:-1]
    with pytest.raises(ValueError, match="equal length"):
        verification_rate_ci(data, threshold=0.5, n_resamples=10, seed=0)


def test_plain_dict_input_works():
    data = {c: list(PAIRS[c]) for c in PAIRS.columns}
    r = quiet(data, threshold=0.5, rate="FMR", n_resamples=100, seed=3)
    assert r.to_dict() == quiet(PAIRS, threshold=0.5, rate="FMR", n_resamples=100,
                                seed=3).to_dict()


def test_custom_column_names_and_0_1_labels():
    df = PAIRS.rename(columns={"person_a_key": "id1", "person_b_key": "id2", "score": "sim",
                               "same_person": "genuine"})
    df["genuine"] = df["genuine"].astype(int)
    r = quiet(df, threshold=0.5, rate="fnmr", n_resamples=100, seed=1,
              key_a="id1", key_b="id2", score_col="sim", same_col="genuine")
    ref = quiet(PAIRS, threshold=0.5, rate="FNMR", n_resamples=100, seed=1)
    assert r.to_dict() == ref.to_dict()


# --- output ------------------------------------------------------------------

def test_to_dict_is_json_ready():
    r = quiet(PAIRS, threshold=0.5, rate="FMR", n_resamples=100, seed=42)
    d = json.loads(r.to_json())
    assert d["metric"] == "FMR" and d["seed"] == 42 and d["n_resamples"] == 100
    assert d["method"] == "bootstrap_percentile" and d["quantile_method"] == "linear"
    assert {"threshold", "n_pairs", "n_errors", "n_persons"} <= set(d)
    assert type(d["n_pairs"]) is int and type(d["threshold"]) is float


def test_seed_is_recorded_when_not_given():
    r = quiet(PAIRS, threshold=0.5, n_resamples=20)
    assert 0 <= r.seed < 2 ** 32


@pytest.mark.slow
def test_runtime_10k_pairs_9999_resamples_both_rates_under_60s():
    df = random_pairs(n_persons=200, n_pairs=10_000, seed=8)
    start = time.perf_counter()
    for rate in ("FMR", "FNMR"):
        quiet(df, threshold=0.5, rate=rate, n_resamples=9999, seed=42)
    assert time.perf_counter() - start < 60
