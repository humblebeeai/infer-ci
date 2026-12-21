"""Acceptance cases (INF-88, A8): expected results, infer-ci against them, compare.py."""

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "handover" / "tests"
EXPECTED = TESTS / "expected"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load("compare", TESTS / "compare.py")
rc = load("run_config", ROOT / "handover" / "run_config.py")
CASES = yaml.safe_load((TESTS / "cases.yaml").read_text())["cases"]


def expected(case_id):
    return json.loads((EXPECTED / f"{case_id}.json").read_text())


@pytest.fixture(scope="module")
def engine_export(tmp_path_factory):
    """infer-ci's export of every case, written by run_config --acceptance."""
    out = tmp_path_factory.mktemp("export")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc.export_acceptance(rc.load_config(ROOT / "handover" / "config.yaml"), out)
    return out


# --- the inputs ---------------------------------------------------------------

def test_every_case_has_its_input_and_expected_file():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) == 12
    assert sorted(p.stem for p in EXPECTED.glob("*.json")) == sorted(ids + ["display_cases"])
    for case in CASES:
        assert case["input"].startswith("inputs/"), case["id"]
        digest = hashlib.sha256((TESTS / case["input"]).read_bytes()).hexdigest()
        assert digest == case["sha256"], case["id"]


@pytest.mark.parametrize("copy, original", [
    ("I1_normal.csv", "industrial/industrial_eval.csv"),
    ("F1_normal.csv", "face/face_pairs.csv"),
])
def test_normal_inputs_are_copies_of_the_real_data(copy, original):
    assert (TESTS / "inputs" / copy).read_bytes() == (ROOT / "handover" / original).read_bytes(), (
        f"handover/{original} changed: copy it to handover/tests/inputs/{copy}, "
        "update its sha256 in cases.yaml and run make_expected.py")


# --- infer-ci against the expected results (done when) ------------------------

def test_infer_ci_export_passes_compare(engine_export, capsys):
    assert compare.main([str(engine_export)]) == 0, capsys.readouterr().out


def test_infer_ci_numbers_equal_the_reference_exactly(engine_export):
    for case in CASES:
        got = json.loads((engine_export / f"{case['id']}.json").read_text())
        assert compare.compare_case(expected(case["id"]), got, tol=0.0) == [], case["id"]


# --- compare.py fails on mistakes ---------------------------------------------

def plant(export, case_id, change):
    path = export / f"{case_id}.json"
    data = json.loads(path.read_text())
    change(data["results"] if "results" in data else data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("case_id, change, message", [
    ("F1_normal", lambda r: r["FMR"].update(ci_upper=r["FMR"]["ci_upper"] + 1e-6), "FMR.ci_upper"),
    ("I3_zero_denominator", lambda r: r["precision"]["model_b"].update(estimate=0.0), "expected null"),
    ("F5_zero_errors", lambda r: r["FMR"].update(warnings=[]), "FMR.warnings"),
    ("F7_no_eligible_pairs", lambda r: r["FMR"].update(n_persons=3), "FMR.n_persons"),
    ("I1_normal", lambda r: r["f1"]["diff"]["display"].update(estimate="0.100"), "display.estimate"),
    ("display_cases", lambda d: d["cases"][8].update(text="1.00%"), "1.01%"),
    ("I2_hand_checked", lambda r: r.pop("recall"), "recall.model_a: missing"),
])
def test_compare_catches_a_planted_mistake(engine_export, tmp_path, capsys, case_id, change, message):
    export = tmp_path / "export"
    shutil.copytree(engine_export, export)
    plant(export, case_id, change)
    assert compare.main([str(export)]) == 1
    out = capsys.readouterr().out
    assert f"FAIL  {case_id}" in out and message in out
    assert out.count("FAIL") == 1  # nothing else fails


def test_compare_catches_a_missing_case(engine_export, tmp_path, capsys):
    export = tmp_path / "export"
    shutil.copytree(engine_export, export)
    (export / "F3_single_person.json").unlink()
    assert compare.main([str(export)]) == 1
    assert "file not found" in capsys.readouterr().out


def test_compare_accepts_plain_warning_codes_and_extra_keys(engine_export, tmp_path):
    export = tmp_path / "export"
    shutil.copytree(engine_export, export)
    plant(export, "F6_all_errors", lambda r: [r[k].update(warnings=["ALL_ERRORS"], note="x") for k in r])
    assert compare.main([str(export)]) == 0


# --- the expected results are the reference's ---------------------------------

def test_make_expected_rebuilds_the_files(tmp_path):
    """Rebuild from the reference; skip only if the output differs and numpy differs."""
    saved = sys.modules.get("infer_ci")
    try:  # make_expected blocks infer_ci while it runs; restore it afterwards
        load("make_expected", TESTS / "make_expected.py").build(tmp_path)
    finally:
        sys.modules["infer_ci"] = saved
    differ = []
    for path in sorted(EXPECTED.glob("*.json")):
        old, new = json.loads(path.read_text()), json.loads((tmp_path / path.name).read_text())
        old.pop("generated_by", None), new.pop("generated_by", None)
        if old != new:
            differ.append(path.name)
    recorded = expected("I1_normal")["generated_by"]["numpy"]
    if differ and recorded != np.__version__:
        pytest.skip(f"output differs and numpy {np.__version__} != recorded {recorded}")
    assert differ == []


def test_make_expected_does_not_use_infer_ci():
    source = (TESTS / "make_expected.py").read_text()
    assert 'sys.modules["infer_ci"] = None' in source
    assert "from infer_ci" not in source and "import infer_ci\n" not in source


# --- the hand checks in handover/tests/HAND_CHECKS.md -------------------------

F = Fraction
LV, ZD, SC = "LOW_VALID_RESAMPLES", "ZERO_DENOMINATOR", "SINGLE_CLASS"
# case -> metric -> (A, B, B - A, codes on A, codes on B, codes on B - A); None = null
INDUSTRIAL_HAND = {
    "I2_hand_checked": {
        "accuracy": (F(2, 3), F(2, 3), 0, [], [], []),
        "precision": (F(2, 3), F(3, 5), F(-1, 15), [], [], []),
        "recall": (F(2, 3), 1, F(1, 3), [], [], []),
        "f1": (F(2, 3), F(3, 4), F(1, 12), [], [], []),
    },
    "I3_zero_denominator": {
        "accuracy": (F(8, 10), F(7, 10), F(-1, 10), [], [], []),
        "precision": (F(2, 3), None, None, [], [ZD, LV], [ZD, LV]),
        "recall": (F(2, 3), 0, F(-2, 3), [], [], []),
        "f1": (F(2, 3), 0, F(-2, 3), [], [], []),
    },
    "I4_single_class": {
        "accuracy": (F(9, 10), F(8, 10), F(-1, 10), [SC], [SC], [SC]),
        "precision": (0, 0, 0, [SC, LV], [SC, LV], [SC, LV]),
        "recall": (None, None, None, [SC, ZD, LV], [SC, ZD, LV], [SC, ZD, LV]),
        "f1": (0, 0, 0, [SC, LV], [SC, LV], [SC, LV]),
    },
    "I5_too_few_valid": {
        "accuracy": (1, F(29, 30), F(-1, 30), [], [], []),
        "precision": (1, F(1, 2), F(-1, 2), [LV], [LV], [LV]),
        "recall": (1, 1, 0, [LV], [LV], [LV]),
        "f1": (1, F(2, 3), F(-1, 3), [LV], [LV], [LV]),
    },
}
# case -> rate -> (estimate, n_pairs, n_errors, n_persons, codes)
FACE_HAND = {
    "F2_score_at_threshold": {"FMR": (F(1, 6), 6, 1, 4, []), "FNMR": (F(1, 4), 4, 1, 4, [])},
    "F3_single_person": {"FMR": (F(1, 3), 6, 2, 4, []), "FNMR": (F(1, 2), 2, 1, 1, ["SINGLE_PERSON"])},
    "F4_persons_both_sides": {"FMR": (F(3, 4), 4, 3, 5, [LV]), "FNMR": (F(2, 4), 4, 2, 4, [])},
    "F5_zero_errors": {"FMR": (0, 6, 0, 4, ["ZERO_ERRORS"]), "FNMR": (0, 4, 0, 4, ["ZERO_ERRORS"])},
    "F6_all_errors": {"FMR": (1, 6, 6, 4, ["ALL_ERRORS"]), "FNMR": (1, 4, 4, 4, ["ALL_ERRORS"])},
    "F7_no_eligible_pairs": {"FMR": (None, 0, 0, 0, [ZD, LV]), "FNMR": (F(1, 3), 3, 1, 3, [])},
}


def same_value(got, hand):
    if hand is None:
        return got is None
    return got is not None and abs(got - float(hand)) <= 1e-15


@pytest.mark.parametrize("case_id", sorted(INDUSTRIAL_HAND))
def test_industrial_expected_equals_the_hand_checks(case_id):
    results = expected(case_id)["results"]
    for metric, (a, b, diff, ca, cb, cd) in INDUSTRIAL_HAND[case_id].items():
        for part, value, codes in (("model_a", a, ca), ("model_b", b, cb), ("diff", diff, cd)):
            got = results[metric][part]
            assert same_value(got["estimate"], value), (case_id, metric, part, got["estimate"])
            assert got["warnings"] == codes, (case_id, metric, part, got["warnings"])
            if LV in codes:
                assert got["ci_lower"] is None and got["ci_upper"] is None


@pytest.mark.parametrize("case_id", sorted(FACE_HAND))
def test_face_expected_equals_the_hand_checks(case_id):
    results = expected(case_id)["results"]
    for rate, (value, n_pairs, n_errors, n_persons, codes) in FACE_HAND[case_id].items():
        got = results[rate]
        assert same_value(got["estimate"], value), (case_id, rate, got["estimate"])
        assert (got["n_pairs"], got["n_errors"], got["n_persons"]) == (n_pairs, n_errors, n_persons)
        assert got["warnings"] == codes, (case_id, rate, got["warnings"])
        if codes == ["ZERO_ERRORS"]:
            assert (got["ci_lower"], got["ci_upper"]) == (0.0, 0.0)
        if codes == ["ALL_ERRORS"]:
            assert (got["ci_lower"], got["ci_upper"]) == (1.0, 1.0)
        if "SINGLE_PERSON" in codes:
            assert got["ci_lower"] is got["n_resamples"] is got["n_valid"] is None
        if LV in codes:
            assert got["ci_lower"] is None and got["ci_upper"] is None


def test_compare_accepts_display_cases_in_any_order(engine_export, tmp_path):
    export = tmp_path / "export"
    shutil.copytree(engine_export, export)
    plant(export, "display_cases", lambda d: d["cases"].reverse())
    assert compare.main([str(export)]) == 0


def test_compare_names_a_missing_display_case(engine_export, tmp_path, capsys):
    export = tmp_path / "export"
    shutil.copytree(engine_export, export)
    plant(export, "display_cases", lambda d: d["cases"].pop(8))  # FMR 0.01005
    assert compare.main([str(export)]) == 1
    assert "rate 0.01005: missing" in capsys.readouterr().out


def test_acceptance_export_prints_no_infer_ci_warnings(tmp_path, recwarn):
    rc.export_acceptance(rc.load_config(ROOT / "handover" / "config.yaml"), tmp_path)
    import infer_ci
    assert not [w for w in recwarn if issubclass(w.category, infer_ci.InferCIWarning)]
    i5 = json.loads((tmp_path / "I5_too_few_valid.json").read_text())
    assert "LOW_VALID_RESAMPLES" in [w["code"] for w in i5["results"]["recall"]["model_a"]["warnings"]]
