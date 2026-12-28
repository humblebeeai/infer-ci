"""binary_metric_ci with Jaccard: Wilson for independent events, groups for repeated people (INF-97)."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from infer_ci import InferCIWarning, binary_metric_ci
from infer_ci.classification.jaccard import jaccard_score
from infer_ci.intervals.bootstrap import QUANTILE_METHOD, resample_counts, resolve_chunk_size
from infer_ci.classification.grouped import bootstrap_binary_metric
from infer_ci.ci_warnings import LOW_VALID_RESAMPLES, SINGLE_PERSON, ZERO_DENOMINATOR

# Attendance rows: one row per expected or recorded event.
#   match -> TP (1, 1) · late, early, missed -> FN (1, 0) · extra -> FP (0, 1)
CODING = {"match": (1, 1), "late": (1, 0), "early": (1, 0), "missed": (1, 0), "extra": (0, 1)}


def attendance(statuses):
    y_true, y_pred = zip(*(CODING[s] for s in statuses))
    return np.array(y_true), np.array(y_pred)


def people_rows(matches_per_person, events_per_person=20):
    """Each person has ``events_per_person`` events; the rest of the matches are 'missed'."""
    statuses, groups = [], []
    for person, k in enumerate(matches_per_person):
        statuses += ["match"] * k + ["missed"] * (events_per_person - k)
        groups += [person] * events_per_person
    y_true, y_pred = attendance(statuses)
    return y_true, y_pred, np.array(groups)


# --- the plan's two 10-person examples ----------------------------------------

def test_errors_spread_evenly_give_a_narrow_person_level_interval():
    y_true, y_pred, people = people_rows([16] * 10)  # 160 matches, 4 misses each
    r = binary_metric_ci(y_true, y_pred, "jaccard", groups=people, n_resamples=2000, seed=97)
    assert r.estimate == 0.8 and r.method == "bootstrap_percentile"
    assert 0.78 <= r.ci_lower <= r.ci_upper <= 0.82
    assert (r.resampling_unit, r.n_groups) == ("group", 10)


def test_errors_in_two_people_give_a_wide_person_level_interval():
    y_true, y_pred, people = people_rows([20] * 8 + [0] * 2)  # same 160 matches
    wilson = binary_metric_ci(y_true, y_pred, "jaccard")
    grouped = binary_metric_ci(y_true, y_pred, "jaccard", groups=people, n_resamples=2000, seed=97)
    assert wilson.estimate == grouped.estimate == 0.8
    assert (grouped.ci_lower, grouped.ci_upper) == pytest.approx((0.5, 1.0))
    assert wilson.ci_upper - wilson.ci_lower < 0.12  # far too narrow for 10 people


# --- hand-checked 3-person case -----------------------------------------------

def test_three_person_case_matches_exact_fractions():
    # A: match, match, missed · B: match, extra · C: missed  ->  TP 3, FP 1, FN 2
    statuses = ["match", "match", "missed", "match", "extra", "missed"]
    people = np.array(["A", "A", "A", "B", "B", "C"])
    y_true, y_pred = attendance(statuses)
    boot = bootstrap_binary_metric(y_true, y_pred, metric="jaccard", groups=people,
                                   n_resamples=50, seed=3)
    assert Fraction(boot.estimate).limit_denominator(100) == Fraction(3, 6)

    # Per-person (tp, fp, fn), then the first resample's draw counts per person
    per_person = {"A": (2, 0, 1), "B": (1, 1, 0), "C": (0, 0, 1)}
    draws = next(resample_counts(3, 50, 3, resolve_chunk_size(None, 3), False))[0]
    tp, fp, fn = (sum(int(d) * per_person[p][i] for d, p in zip(draws, "ABC")) for i in range(3))
    expected = Fraction(tp, tp + fp + fn) if tp + fp + fn else None
    got = boot.distribution[0]
    assert (np.isnan(got) if expected is None else
            Fraction(got).limit_denominator(1000) == expected)


# --- the Wilson path ----------------------------------------------------------

@pytest.mark.parametrize("metric, count", [
    ("accuracy", lambda tp, fp, fn, tn: (tp + tn, tp + fp + fn + tn)),
    ("precision", lambda tp, fp, fn, tn: (tp, tp + fp)),
    ("recall", lambda tp, fp, fn, tn: (tp, tp + fn)),
    ("specificity", lambda tp, fp, fn, tn: (tn, tn + fp)),
    ("npv", lambda tp, fp, fn, tn: (tn, tn + fn)),
    ("fpr", lambda tp, fp, fn, tn: (fp, fp + tn)),
    ("jaccard", lambda tp, fp, fn, tn: (tp, tp + fp + fn)),
])
@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_wilson_equals_statsmodels(metric, count, confidence):
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, 200)
    y_pred = np.where(rng.random(200) < 0.8, y_true, 1 - y_true)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    k, n = count(tp, fp, fn, tn)
    r = binary_metric_ci(y_true, y_pred, metric, confidence=confidence)
    lo, hi = proportion_confint(k, n, alpha=1 - confidence, method="wilson")
    assert r.method == "wilson" and r.estimate == k / n
    assert r.ci_lower == pytest.approx(lo, abs=1e-12) and r.ci_upper == pytest.approx(hi, abs=1e-12)
    assert (r.n_resamples, r.n_valid, r.seed, r.resampling_unit) == (None, None, None, None)
    assert (r.to_dict()["successes"], r.to_dict()["events"]) == (k, n)


# --- the person-level path against a slow reference written from the spec -------

def reference_person_level(y_true, y_pred, groups, n_resamples, seed, confidence=0.95,
                           min_valid_ratio=0.9):
    """Plain loops: sum each person's counts by draw count, then Jaccard, then percentiles."""
    ids = list(dict.fromkeys(groups.tolist()))
    counts = {g: [0, 0, 0] for g in ids}
    for t, p, g in zip(y_true, y_pred, groups):
        if t and p:
            counts[g][0] += 1
        elif p:
            counts[g][1] += 1
        elif t:
            counts[g][2] += 1
    total = [sum(c[i] for c in counts.values()) for i in range(3)]
    estimate = total[0] / sum(total) if sum(total) else None
    values = []
    for chunk in resample_counts(len(ids), n_resamples, seed,
                                  resolve_chunk_size(None, len(ids)), False):
        for draws in chunk:
            tp = fp = fn = 0
            for d, g in zip(draws, ids):
                tp += int(d) * counts[g][0]
                fp += int(d) * counts[g][1]
                fn += int(d) * counts[g][2]
            if tp + fp + fn:
                values.append(tp / (tp + fp + fn))
    codes = [] if estimate is not None else [ZERO_DENOMINATOR]
    if len(ids) == 1:
        return estimate, None, None, None, codes + [SINGLE_PERSON]
    if len(values) < min_valid_ratio * n_resamples:
        return estimate, None, None, len(values), codes + [LOW_VALID_RESAMPLES]
    alpha = 1 - confidence
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2], method=QUANTILE_METHOD)
    return estimate, float(lo), float(hi), len(values), codes


def test_person_level_path_matches_the_reference_on_random_data():
    rng = np.random.default_rng(97)
    statuses = np.array(list(CODING))
    for i in range(2000):
        n_people = int(rng.integers(1, 7))
        sizes = rng.integers(1, 6, n_people)
        groups = np.repeat(np.arange(n_people), sizes)
        rows = rng.choice(statuses, len(groups), p=[0.55, 0.1, 0.1, 0.15, 0.1])
        if rng.random() < 0.05:  # some datasets with no events at all
            y_true = y_pred = np.zeros(len(groups), dtype=int)
        else:
            y_true, y_pred = attendance(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = binary_metric_ci(y_true, y_pred, "jaccard", groups=groups,
                                   n_resamples=99, seed=i)
        est, lo, hi, n_valid, codes = reference_person_level(y_true, y_pred, groups, 99, i)
        assert got.estimate == est, i
        assert (got.ci_lower, got.ci_upper) == (lo, hi), i
        assert got.n_valid == n_valid, i
        assert set(got.warnings) == set(codes), i


# --- attendance coding --------------------------------------------------------

def test_attendance_jaccard_is_matches_over_counted_rows():
    statuses = ["match"] * 8 + ["late", "early", "missed", "extra"]
    y_true, y_pred = attendance(statuses)
    r = binary_metric_ci(y_true, y_pred, "jaccard")
    assert r.estimate == 8 / len(statuses)
    assert (r.to_dict()["successes"], r.to_dict()["events"]) == (8, 12)


def test_attendance_rows_without_extras_do_not_warn_single_class():
    y_true, y_pred = attendance(["match"] * 9 + ["missed"])  # y_true is all 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for groups in (None, [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]):
            r = binary_metric_ci(y_true, y_pred, "jaccard", groups=groups, n_resamples=99, seed=1)
            assert r.warnings == [] and r.estimate == 0.9


# --- guards and edge cases ----------------------------------------------------

def test_groups_with_wilson_warns_and_ignores_groups():
    y_true, y_pred = [1, 1, 1, 0, 1], [1, 0, 1, 1, 1]
    with pytest.warns(InferCIWarning, match="GROUPS_IGNORED"):
        r = binary_metric_ci(y_true, y_pred, "jaccard", groups=[1, 1, 2, 2, 3], method="wilson")
    plain = binary_metric_ci(y_true, y_pred, "jaccard")
    assert r.method == "wilson"
    assert (r.estimate, r.ci_lower, r.ci_upper) == (plain.estimate, plain.ci_lower, plain.ci_upper)
    assert r.warnings == ["GROUPS_IGNORED"]
    assert plain.warnings == []


def test_f1_has_no_wilson_interval():
    with pytest.raises(ValueError, match="no Wilson interval"):
        binary_metric_ci([1, 0, 1], [1, 1, 0], "f1", method="wilson")
    assert binary_metric_ci([1, 0, 1, 1], [1, 1, 0, 1], "f1", n_resamples=99,
                            seed=1).method == "bootstrap_percentile"


def test_unknown_method_and_metric_are_errors():
    with pytest.raises(ValueError, match="unknown method"):
        binary_metric_ci([1, 0], [1, 0], "jaccard", method="bca")
    with pytest.raises(ValueError, match="unknown metric"):
        binary_metric_ci([1, 0], [1, 0], "iou")


@pytest.mark.parametrize("groups", [None, [1, 1, 2, 2]])
def test_no_events_gives_null_not_zero(groups):
    with pytest.warns(InferCIWarning) as emitted:
        r = binary_metric_ci([0, 0, 0, 0], [0, 0, 0, 0], "jaccard", groups=groups,
                             n_resamples=99, seed=1)
    assert r.estimate is None and (r.ci_lower, r.ci_upper) == (None, None)
    assert ZERO_DENOMINATOR in [w.message.code for w in emitted]


def test_one_group_keeps_only_the_estimate():
    with pytest.warns(InferCIWarning):
        r = binary_metric_ci([1, 1, 0], [1, 0, 1], "jaccard", groups=["p"] * 3,
                             n_resamples=99, seed=1)
    assert r.estimate == pytest.approx(1 / 3)
    assert (r.ci_lower, r.ci_upper, r.n_resamples, r.n_valid) == (None, None, None, None)
    assert SINGLE_PERSON in r.warnings


@pytest.mark.parametrize("groups", [[1, 2], [1, 2, None], [1, 2, float("nan")]])
def test_bad_groups_are_errors(groups):
    with pytest.raises(ValueError, match="groups"):
        binary_metric_ci([1, 0, 1], [1, 1, 0], "jaccard", groups=groups)


# --- the old jaccard_score bootstrap ------------------------------------------

@pytest.mark.parametrize("method", ["bootstrap_percentile", "bootstrap_bca", "bootstrap_basic"])
def test_old_jaccard_bootstrap_no_longer_scores_empty_resamples_as_zero(method):
    # 40 rows, of which 5 count: 3 TP, 1 FN, 1 FP.
    y_true = [1, 1, 1, 1, 0] + [0] * 35
    y_pred = [1, 1, 1, 0, 1] + [0] * 35
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimate, (lo, hi) = jaccard_score(y_true, y_pred, method=method, n_resamples=2000,
                                           random_state=np.random.RandomState(1))
    assert estimate == pytest.approx(0.6)
    assert (lo, hi) != (0.0, 1.0) and lo > 0 and hi <= 1


def test_old_jaccard_bootstrap_with_one_counted_row_has_no_interval():
    with pytest.warns(UserWarning, match="Only one row"):
        estimate, (lo, hi) = jaccard_score([1] + [0] * 39, [1] + [0] * 39,
                                           method="bootstrap_bca", n_resamples=999)
    assert estimate == 1.0 and np.isnan(lo) and np.isnan(hi)


# --- coverage (slow) ----------------------------------------------------------

@pytest.mark.slow
def test_person_level_interval_covers_the_truth_with_30_people_over_10_days():
    """30 people x 10 days x 2 events (in, out); each person has their own match rate."""
    rng = np.random.default_rng(2026)
    a, b = 17.0, 3.0  # person match rates ~ Beta(17, 3): mean 0.85, sd about 0.08
    truth = a / (a + b)
    covered = 0
    for run in range(1000):
        rates = rng.beta(a, b, 30)
        matches = rng.random((30, 20)) < rates[:, None]
        y_true = np.ones(600, dtype=int)
        y_pred = matches.ravel().astype(int)
        people = np.repeat(np.arange(30), 20)
        r = binary_metric_ci(y_true, y_pred, "jaccard", groups=people, n_resamples=999, seed=run)
        covered += r.ci_lower <= truth <= r.ci_upper
    assert covered / 1000 >= 0.90
