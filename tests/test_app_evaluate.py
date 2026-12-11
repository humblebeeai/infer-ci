"""Tests for the prototype app's result record (handover/app/evaluate.py)."""

import copy
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import pytest
import yaml

HANDOVER = Path(__file__).resolve().parents[1] / "handover"
sys.path.insert(0, str(HANDOVER / "app"))
sys.path.insert(0, str(HANDOVER))

import evaluate as ev  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare", HANDOVER / "tests" / "compare.py")


@pytest.fixture(scope="module")
def cfg():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ev.run_config.load_config(HANDOVER / "config.yaml")


@pytest.fixture(scope="module")
def settings():
    return ev.load_settings()


DISPLAY = {"rounding": "half_up", "decimals": 4, "missing": "산출 불가", "keep_negative_sign": True}


@pytest.mark.parametrize("value, text", [
    (None, "산출 불가"),
    (float("nan"), "산출 불가"),
    (0.0, "0.0000"),           # a measured zero
    (-0.0, "0.0000"),
    (1.0, "1.0000"),
    (0.12345, "0.1235"),       # half up from the decimal as written
    (-0.12345, "-0.1235"),     # half away from zero
    (0.00005, "0.0001"),
    (-0.00004, "-0.0000"),     # a negative difference keeps its sign
    (-0.06666666666666665, "-0.0667"),
    (0.0006, "0.0006"),
    (0.1355, "0.1355"),
])
def test_format_number(value, text):
    assert ev.format_number(value, DISPLAY) == text


def test_settings_file_is_the_checklist_rule(settings):
    assert settings["display"] == DISPLAY


CASES = yaml.safe_load((HANDOVER / "tests" / "cases.yaml").read_text(encoding="utf-8"))["cases"]


def _expected_with_app_display(expected, display):
    """The supplied expected values, with the display text the app must show (4 decimals)."""
    expected = copy.deepcopy(expected)

    def redo(r):
        r["display"] = {k: ev.format_number(r[k], display) for k in ("estimate", "ci_lower", "ci_upper")}

    for res in expected["results"].values():
        if "estimate" in res:
            redo(res)
        else:
            for part in res.values():
                redo(part)
    return expected


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_record_matches_the_supplied_expected_values(case, cfg, settings):
    content = (HANDOVER / "tests" / case["input"]).read_bytes()
    validation, record = ev.evaluate(content, case["kind"], Path(case["input"]).name, cfg, settings)
    assert validation.ok and record is not None
    expected = json.loads((HANDOVER / "tests" / "expected" / f"{case['id']}.json")
                          .read_text(encoding="utf-8"))
    expected = _expected_with_app_display(expected, settings["display"])
    assert compare.compare_case(expected, record, 1e-9) == []

    # n_valid is a whole number (or null with no interval), never a float or bool
    results = record["results"].values()
    parts = [r for res in results
             for r in ([res] if "estimate" in res else [res[p] for p in ("model_a", "model_b", "diff")])]
    for r in parts:
        assert r["n_valid"] is None or type(r["n_valid"]) is int
        assert [w["code"] for w in r["warning_messages"]] == [w["code"] for w in r["warnings"]]
        assert all(w["message"] for w in r["warning_messages"])
    json.dumps(record, ensure_ascii=False)  # plain JSON data


def test_record_keeps_what_is_needed_to_repeat_the_run(cfg, settings):
    content = (HANDOVER / "tests" / "inputs" / "I2_hand_checked.csv").read_bytes()
    _, record = ev.evaluate(content, "industrial", "I2.csv", cfg, settings)
    s = record["settings"]
    assert (s["method"], s["n_resamples"], s["seed"], s["confidence"], s["pos_label"]) == \
        ("bootstrap_percentile", 9999, 42, 0.95, 1)
    assert record["models"]["model_a"] == "logistic regression"
    assert record["models"]["model_b"] == "XGBoost"
    assert set(record["versions"]) >= {"infer_ci", "numpy", "scipy", "pandas", "python", "platform"}
    assert len(record["input"]["sha256"]) == 64 and len(s["config_sha256"]) == 64

    face = (HANDOVER / "tests" / "inputs" / "F2_score_at_threshold.csv").read_bytes()
    _, frec = ev.evaluate(face, "face", "F2.csv", cfg, settings)
    assert frec["settings"]["threshold"] == 0.5112017260659496
    assert frec["settings"]["resampling_unit"] == "person"


def test_rejected_rows_stay_out_of_the_calculation(cfg, settings):
    clean = (HANDOVER / "tests" / "inputs" / "I2_hand_checked.csv").read_bytes()
    dirty = clean + b"BAD-1,2,1,1\nBAD-2,1,,1\n"
    _, a = ev.evaluate(clean, "industrial", "x.csv", cfg, settings)
    v, b = ev.evaluate(dirty, "industrial", "x.csv", cfg, settings)
    assert v.n_rejected_rows == 2 and b["input"]["n_used"] == a["input"]["n_used"]
    assert b["results"] == a["results"]


def test_rejected_file_gives_no_record(cfg, settings):
    v, record = ev.evaluate(b"a,b\n1,2\n", "industrial", "x.csv", cfg, settings)
    assert record is None and v.file_error_code == "WRONG_COLUMNS"


def test_every_engine_warning_code_has_korean_text():
    assert set(ev.infer_ci.WARNING_CODES) <= set(ev.WARNING_MESSAGES_KO)
