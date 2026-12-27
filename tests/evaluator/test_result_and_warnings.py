import json
import math
import warnings

import numpy as np
import pytest

import infer_ci
from infer_ci import CIResult, InferCIWarning, WARNING_CODES
from infer_ci.intervals.bootstrap import BootstrapResult, bootstrap_weighted
from infer_ci.classification.grouped import bootstrap_binary_metric, bootstrap_binary_metrics
from infer_ci.ci_warnings import (
    LOW_VALID_RESAMPLES,
    SINGLE_CLASS,
    SINGLE_PERSON,
    WARNING_MESSAGES,
    ZERO_DENOMINATOR,
    ZERO_ERRORS,
    emit,
    warning_entries,
)
from infer_ci.result import ci_result_from_bootstrap, single_class_codes

EXPECTED_CODES = {"ZERO_DENOMINATOR", "LOW_VALID_RESAMPLES", "ZERO_ERRORS", "ALL_ERRORS",
                  "SINGLE_PERSON", "SINGLE_CLASS", "GROUPS_IGNORED", "INTERVAL_UNDEFINED",
                  "VALUE_UNDEFINED", "EMPTY_CLASS", "JACKKNIFE_MEDIAN"}


def make_boot(estimate=0.5, lo=0.4, hi=0.6, n_valid=100, n_resamples=100):
    return BootstrapResult(
        estimate=estimate, ci_lower=lo, ci_upper=hi,
        distribution=np.full(n_resamples, np.nan), n_valid=n_valid,
        n_resamples=n_resamples, confidence=0.95, seed=7)


def convert(boot, **kwargs):
    """ci_result_from_bootstrap with warnings captured, so tests stay quiet."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ci_result_from_bootstrap(boot, n=50, **kwargs)
    return result, [w.message.code for w in caught if issubclass(w.category, InferCIWarning)]


# --- warning codes -----------------------------------------------------------

def test_all_codes_have_a_one_sentence_message():
    assert set(WARNING_CODES) == EXPECTED_CODES
    for code in WARNING_CODES:
        message = WARNING_MESSAGES[code]
        assert message.endswith(".") and message.count(". ") == 0, code


def test_codes_are_exported_from_the_package():
    assert infer_ci.WARNING_CODES == WARNING_CODES
    assert issubclass(infer_ci.InferCIWarning, UserWarning)


def test_emit_raises_inferciwarning_with_its_code():
    with pytest.warns(InferCIWarning, match="^ZERO_ERRORS: ") as record:
        emit([ZERO_ERRORS])
    assert record[0].message.code == ZERO_ERRORS


def test_unknown_code_is_rejected():
    with pytest.raises(ValueError, match="unknown warning code"):
        warning_entries(["NOT_A_CODE"])
    with pytest.raises(ValueError, match="unknown warning code"):
        CIResult(0.5, 0.4, 0.6, method="m", confidence=0.95, n=10, warnings=["X"])


# --- each code is triggered --------------------------------------------------

def test_zero_denominator_gives_null_estimate_never_zero():
    result, emitted = convert(make_boot(estimate=float("nan"), n_valid=0,
                                        lo=float("nan"), hi=float("nan")))
    assert result.estimate is None
    assert result.ci_lower is None and result.ci_upper is None
    assert ZERO_DENOMINATOR in result.warnings and ZERO_DENOMINATOR in emitted


def test_zero_denominator_from_real_engine_output():
    # No positive predictions: precision is 0/0 on the original sample.
    boot = bootstrap_binary_metric([0, 1, 0, 1, 1], [0, 0, 0, 0, 0],
                                   metric="precision", n_resamples=200, seed=1)
    result, _ = convert(boot, metric="precision")
    assert result.estimate is None
    assert result.to_dict()["estimate"] is None
    assert result.warnings[0] == ZERO_DENOMINATOR


def test_low_valid_resamples_drops_bounds_but_keeps_estimate():
    result, emitted = convert(make_boot(estimate=0.5, n_valid=89, n_resamples=100),
                              min_valid_ratio=0.9)
    assert result.estimate == 0.5
    assert result.ci_lower is None and result.ci_upper is None
    assert result.n_valid == 89
    assert result.warnings == [LOW_VALID_RESAMPLES] and emitted == [LOW_VALID_RESAMPLES]


def test_exactly_min_valid_ratio_keeps_the_interval():
    result, emitted = convert(make_boot(n_valid=90, n_resamples=100), min_valid_ratio=0.9)
    assert (result.ci_lower, result.ci_upper) == (0.4, 0.6)
    assert result.warnings == [] and emitted == []


def test_low_valid_resamples_from_real_engine_output():
    # One positive in 10 rows: most resamples draw no positive, so recall is undefined.
    y = [1] + [0] * 9
    boot = bootstrap_binary_metric(y, y, metric="recall", n_resamples=500, seed=3)
    assert boot.n_valid < 0.9 * 500
    result, _ = convert(boot)
    assert result.estimate == 1.0
    assert result.ci_lower is None and LOW_VALID_RESAMPLES in result.warnings


def test_caller_codes_are_kept_in_order_without_duplicates():
    result, emitted = convert(make_boot(estimate=0.0, lo=0.0, hi=0.0),
                              warnings=[ZERO_ERRORS, SINGLE_PERSON, ZERO_ERRORS])
    assert result.warnings == [ZERO_ERRORS, SINGLE_PERSON]
    assert emitted == [ZERO_ERRORS, SINGLE_PERSON]
    assert result.estimate == 0.0  # a measured zero stays 0, not None


def test_single_class_for_one_label_in_y_true():
    assert single_class_codes([0, 0, 0]) == [SINGLE_CLASS]
    assert single_class_codes([0, 1, 0]) == []


def test_single_class_catches_a_mismatched_pos_label():
    # INF-61 review: all labels are "defect" and pos_label is the default 1, so
    # the engine silently treats every row as negative. SINGLE_CLASS flags it.
    y = ["defect"] * 5
    boot = bootstrap_binary_metric(y, y, metric="recall", n_resamples=50, seed=0)
    result, emitted = convert(boot, warnings=single_class_codes(y))
    assert SINGLE_CLASS in result.warnings and SINGLE_CLASS in emitted
    assert "pos_label" in WARNING_MESSAGES[SINGLE_CLASS]


def test_emit_false_records_codes_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ci_result_from_bootstrap(make_boot(n_valid=1), n=5, emit=False)
    assert result.warnings == [LOW_VALID_RESAMPLES]


def test_invalid_min_valid_ratio_is_rejected():
    with pytest.raises(ValueError, match="min_valid_ratio"):
        ci_result_from_bootstrap(make_boot(), n=5, min_valid_ratio=1.5)


# --- CIResult and to_dict ----------------------------------------------------

def test_to_dict_has_every_field_with_plain_python_types():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1] * 10)
    p = np.array([0, 1, 0, 0, 1, 1, 0, 1] * 10)
    boot = bootstrap_binary_metric(y, p, metric="f1", n_resamples=999, seed=42)
    result, _ = convert(boot, metric="f1")
    d = result.to_dict()
    assert set(d) == {"metric", "estimate", "ci_lower", "ci_upper", "confidence",
                      "method", "quantile_method", "n", "n_resamples", "n_valid",
                      "seed", "warnings", "versions", "resampling_unit", "n_groups"}
    assert (d["resampling_unit"], d["n_groups"]) == ("row", None)
    assert d["seed"] == 42 and d["n_resamples"] == 999
    assert type(d["n_valid"]) is int and type(d["estimate"]) is float
    assert d["method"] == "bootstrap_percentile" and d["quantile_method"] == "linear"
    assert set(d["versions"]) == {"infer_ci", "numpy", "scipy", "python"}
    assert d["versions"]["numpy"] == np.__version__


def test_json_round_trip_keeps_every_value_and_uses_null():
    result = CIResult(estimate=None, ci_lower=float("nan"), ci_upper=np.float64(0.25),
                      method="bootstrap_percentile", confidence=0.95, n=np.int64(30),
                      n_resamples=9999, n_valid=np.int64(12), seed=np.uint32(5),
                      warnings=[ZERO_DENOMINATOR, LOW_VALID_RESAMPLES], metric="precision",
                      extra={"threshold": 0.42, "n_pairs": 30})
    text = result.to_json()
    assert "NaN" not in text and '"estimate": null' in text and '"ci_lower": null' in text
    data = json.loads(text)
    assert data["threshold"] == 0.42 and data["n_pairs"] == 30
    assert data["warnings"][0] == {"code": ZERO_DENOMINATOR,
                                   "message": WARNING_MESSAGES[ZERO_DENOMINATOR]}
    rebuilt = CIResult.from_dict(data)
    assert rebuilt.to_dict() == result.to_dict()


def test_negative_values_and_measured_zero_are_kept():
    result = CIResult(estimate=-0.03, ci_lower=-0.08, ci_upper=0.0,
                      method="bootstrap_percentile", confidence=0.95, n=100)
    d = result.to_dict()
    assert d["estimate"] == -0.03 and d["ci_upper"] == 0.0 and d["ci_upper"] is not None


def test_extra_cannot_overwrite_a_field():
    with pytest.raises(ValueError, match="extra must not reuse"):
        CIResult(0.5, 0.4, 0.6, method="m", confidence=0.95, n=10, extra={"estimate": 1})


def test_infinite_values_become_null():
    result = CIResult(math.inf, -math.inf, 0.5, method="m", confidence=0.95, n=3)
    assert result.estimate is None and result.ci_lower is None


# --- engine input checks from the INF-61 review ------------------------------

def test_bool_n_resamples_is_rejected():
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_binary_metrics([0, 1], [0, 1], n_resamples=True, seed=0)
    with pytest.raises(ValueError, match="chunk_size"):
        bootstrap_binary_metrics([0, 1], [0, 1], n_resamples=5, chunk_size=True, seed=0)


@pytest.mark.parametrize("groups", [["a", None, "b", "a"], [1.0, np.nan, 2.0, 1.0]])
def test_groups_with_missing_values_raise_a_clear_error(groups):
    with pytest.raises(ValueError, match="missing values"):
        bootstrap_binary_metrics([0, 1, 1, 0], [0, 1, 1, 0], n_resamples=5, seed=0,
                                 groups=groups)


def test_groups_with_mixed_types_raise_a_clear_error():
    with pytest.raises(ValueError, match="one comparable type"):
        bootstrap_binary_metrics([0, 1, 1, 0], [0, 1, 1, 0], n_resamples=5, seed=0,
                                 groups=np.array(["a", 1, "b", 2], dtype=object))


def test_empty_input_with_groups_raises_a_clear_error():
    with pytest.raises(ValueError, match="at least one row"):
        bootstrap_weighted(lambda w: w.sum(axis=1), 0, groups=[], n_resamples=5, seed=0)


def test_a_warning_can_be_rebuilt_from_its_arguments():
    """pickle, copy and pytest-xdist rebuild a warning as ``cls(*warning.args)``."""
    import copy
    import pickle

    from infer_ci import InferCIWarning

    for original in (InferCIWarning("ZERO_DENOMINATOR"), InferCIWarning("SMALL_SAMPLE", "custom text")):
        for rebuilt in (type(original)(*original.args), pickle.loads(pickle.dumps(original)),
                        copy.copy(original)):
            assert rebuilt.code == original.code
            assert str(rebuilt) == str(original)
    assert str(InferCIWarning("SMALL_SAMPLE", "custom text")) == "SMALL_SAMPLE: custom text"
    assert str(InferCIWarning("ZERO_DENOMINATOR")).startswith("ZERO_DENOMINATOR: ")
