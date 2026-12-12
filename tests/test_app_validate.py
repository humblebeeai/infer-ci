"""Tests for the prototype app's upload checks (handover/app/validate.py)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

HANDOVER = Path(__file__).resolve().parents[1] / "handover"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v = _load("validate", HANDOVER / "app" / "validate.py")
rc = _load("run_config", HANDOVER / "run_config.py")

IND_HEADER = "sample_id,y_true,pred_a,pred_b\n"
FACE_HEADER = "pair_id,person_a_key,person_b_key,same_person,score\n"


def check(text, kind, encoding="utf-8"):
    return v.validate(text.encode(encoding), kind)


def codes(result):
    return [(e.line, e.column, e.code) for e in result.row_errors]


# --- the delivered files pass unchanged ----------------------------------------

CASES = yaml.safe_load((HANDOVER / "tests" / "cases.yaml").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_every_acceptance_input_passes_and_matches_run_config(case):
    path = HANDOVER / "tests" / case["input"]
    result = v.validate(path.read_bytes(), case["kind"])
    assert result.ok and result.row_errors == []
    floats = ["score"] if case["kind"] == "face" else []
    expected = rc.read_csv(path, float_columns=floats)
    if case["kind"] == "face":
        expected["same_person"] = expected["same_person"].astype(bool)
    expected[expected.columns[0]] = expected[expected.columns[0]].astype(str)
    pd.testing.assert_frame_equal(result.data, expected, check_dtype=False)
    assert result.data["score" if case["kind"] == "face" else "y_true"].dtype.kind in "fi"


def test_real_files_pass():
    ind = v.validate((HANDOVER / "industrial" / "industrial_eval.csv").read_bytes(), "industrial")
    face = v.validate((HANDOVER / "face" / "face_pairs.csv").read_bytes(), "face")
    assert (ind.n_used, face.n_used) == (392, 10_000)
    assert face.data["same_person"].dtype == bool


# --- whole-file errors ---------------------------------------------------------

@pytest.mark.parametrize("content, kind, code", [
    (b"", "industrial", "EMPTY_FILE"),
    (b"  \n", "industrial", "EMPTY_FILE"),
    (IND_HEADER.encode(), "industrial", "NO_ROWS"),
    ("sample_id,y_true,pred_a,pred_b\n불량,1,1,1\n".encode("cp949"), "industrial", "NOT_UTF8"),
    (b"sample_id,y_true,pred_a\nA,1,1\n", "industrial", "WRONG_COLUMNS"),
    (b"sample_id,y_true,pred_a,pred_b,extra\nA,1,1,1,x\n", "industrial", "WRONG_COLUMNS"),
    (b"sample_id,y_true,pred_a,pred_b,pred_b\nA,1,1,1,1\n", "industrial", "REPEATED_COLUMN"),
    (IND_HEADER.encode(), "face", "WRONG_TYPE"),
    (b'sample_id,y_true,pred_a,pred_b\n"A,1,1,1\n', "industrial", None),  # see below
])
def test_file_errors(content, kind, code):
    result = v.validate(content, kind)
    if code is None:  # an unclosed quote swallows the row: then nothing is left
        assert not result.ok
        return
    assert not result.ok and result.file_error_code == code and result.data is None
    assert result.file_error  # a message for the screen


def test_wrong_columns_message_names_them():
    result = check("sample_id,y_true,pred_a,extra\nA,1,1,x\n", "industrial")
    assert "pred_b" in result.file_error and "extra" in result.file_error


def test_row_limit():
    rows = "".join(f"S{i},1,1,1\n" for i in range(v.MAX_ROWS))
    assert check(IND_HEADER + rows, "industrial").ok
    result = check(IND_HEADER + rows + "X,1,1,1\n", "industrial")
    assert result.file_error_code == "TOO_MANY_ROWS"


def test_bom_column_order_and_blank_lines_are_accepted():
    text = "﻿pred_b,pred_a,y_true,sample_id\r\n1,0,1,A\r\n\r\n0,0,0,B\r\n"
    result = check(text, "industrial")
    assert result.ok and result.row_errors == [] and result.n_used == 2
    assert list(result.data.columns) == list(v.INDUSTRIAL_COLUMNS)
    assert result.data.iloc[0].tolist() == ["A", 1, 0, 1]


def test_no_valid_rows_is_a_file_error():
    result = check(IND_HEADER + "A,2,1,1\nB,1,x,1\n", "industrial")
    assert result.file_error_code == "NO_VALID_ROWS"
    assert len(result.row_errors) == 2  # the reasons are still listed


# --- row errors: industrial ----------------------------------------------------

def test_industrial_row_errors():
    text = IND_HEADER + (
        "A,1,1,1\n"        # line 2: fine
        "B,2,1,1\n"        # line 3: y_true not 0/1
        "C,1,0.5,-1\n"     # line 4: two bad values
        ",0,0,0\n"         # line 5: empty id
        "D,1,1\n"          # line 6: wrong field count
        "E,0,0,0\n"        # line 7: fine
        " A ,0,0,0\n"      # line 8: duplicate of line 2 after stripping
    )
    result = check(text, "industrial")
    assert result.ok
    assert codes(result) == [
        (2, "sample_id", "DUPLICATE_ID"),
        (3, "y_true", "NOT_BINARY"),
        (4, "pred_a", "NOT_BINARY"), (4, "pred_b", "NOT_BINARY"),
        (5, "sample_id", "EMPTY_VALUE"),
        (6, "", "WRONG_FIELD_COUNT"),
        (8, "sample_id", "DUPLICATE_ID"),
    ]
    assert result.data["sample_id"].tolist() == ["E"]
    assert (result.n_rows, result.n_used, result.n_rejected_rows) == (7, 1, 6)


def test_duplicate_of_an_invalid_row_removes_both():
    result = check(IND_HEADER + "A,1,1,1\nA,9,1,1\nB,0,0,0\n", "industrial")
    assert result.data["sample_id"].tolist() == ["B"]
    assert (3, "sample_id", "DUPLICATE_ID") in codes(result)


def test_empty_values_are_named():
    result = check(IND_HEADER + "A,,1,\nB,0,0,0\n", "industrial")
    assert codes(result) == [(2, "y_true", "EMPTY_VALUE"), (2, "pred_b", "EMPTY_VALUE")]
    assert result.data["sample_id"].tolist() == ["B"]


# --- row errors: face ----------------------------------------------------------

def test_face_row_errors():
    text = FACE_HEADER + (
        "F1,P1,P2,False,0.25\n"     # 2 fine
        "F2,P1,P1,True,0.9\n"       # 3 fine
        "F3,P1,P1,False,0.9\n"      # 4 same keys but False
        "F4,P1,P2,True,0.9\n"       # 5 different keys but True
        "F5,P1,P2,yes,0.9\n"        # 6 flag not True/False
        "F6,P1,P2,False,nan\n"      # 7 not finite
        "F7,P1,P2,False,inf\n"      # 8 not finite
        "F8,P1,P2,False,abc\n"      # 9 not a number
        "F9,,P2,False,0.1\n"        # 10 empty key
        "F10,P3,P4,FALSE,1\n"       # 11 fine: case-insensitive, integer score
        "F11,P3,P3,1,0.7\n"         # 12 fine: 1/0 accepted like infer-ci
    )
    result = check(text, "face")
    assert result.ok
    assert codes(result) == [
        (4, "same_person", "FLAG_CONFLICT"),
        (5, "same_person", "FLAG_CONFLICT"),
        (6, "same_person", "NOT_BOOLEAN"),
        (7, "score", "BAD_SCORE"),
        (8, "score", "BAD_SCORE"),
        (9, "score", "BAD_SCORE"),
        (10, "person_a_key", "EMPTY_VALUE"),
    ]
    assert result.data["pair_id"].tolist() == ["F1", "F2", "F10", "F11"]
    assert result.data["same_person"].tolist() == [False, True, False, True]
    assert result.data["score"].tolist() == [0.25, 0.9, 1.0, 0.7]


def test_face_scores_are_exact():
    path = HANDOVER / "face" / "face_pairs.csv"
    import csv
    with open(path, newline="") as f:
        exact = [float(r["score"]) for r in csv.DictReader(f)]
    assert v.validate(path.read_bytes(), "face").data["score"].tolist() == exact


def test_face_messages_never_echo_cell_values():
    """A shifted row can put a person key in any column: never repeat face cell text."""
    result = check(FACE_HEADER + "p1,Kim,Lee,Park Soyeon,Choi\nF2,P1,P2,False,0.2\n", "face")
    assert {e.code for e in result.row_errors} == {"NOT_BOOLEAN", "BAD_SCORE", "FLAG_CONFLICT"} - {"FLAG_CONFLICT"}
    text = " ".join(e.message for e in result.row_errors)
    assert "True or False" in text and not any(k in text for k in ("Kim", "Lee", "Park", "Choi"))


def test_industrial_message_names_the_value():
    (err,) = check(IND_HEADER + "A,maybe,1,1\nB,0,0,0\n", "industrial").row_errors
    assert "maybe" in err.message and "0 or 1" in err.message


def test_labels_written_as_floats_are_accepted():
    result = check(IND_HEADER + "A,1.0,0.0,1\nB,0,1,0.0\n", "industrial")
    assert result.row_errors == [] and result.data[["y_true", "pred_a", "pred_b"]].values.tolist() == [[1, 0, 1], [0, 1, 0]]


@pytest.mark.parametrize("score", ["1_0", "\u0663", "inf", "nan", "0x1p-2", "1e", "--1"])
def test_only_plain_numbers_are_scores(score):
    result = check(FACE_HEADER + f"F1,P1,P2,False,{score}\nF2,P1,P2,False,0.2\n", "face")
    assert [e.code for e in result.row_errors] == ["BAD_SCORE"]


@pytest.mark.parametrize("score, value", [("0.42", 0.42), ("-1", -1.0), ("1e-3", 0.001), (".5", 0.5), ("+2.", 2.0)])
def test_plain_numbers_are_read_exactly(score, value):
    result = check(FACE_HEADER + f"F1,P1,P2,False,{score}\n", "face")
    assert result.data["score"].tolist() == [value]


def test_too_large_file_is_refused_before_parsing():
    result = v.validate(b"x" * (v.MAX_BYTES + 1), "industrial")
    assert result.file_error_code == "TOO_LARGE"


def test_wrong_type_is_named():
    result = check(FACE_HEADER + "F1,P1,P2,False,0.1\n", "industrial")
    assert result.file_error_code == "WRONG_TYPE" and "Face verification" in result.file_error
    result = check(IND_HEADER + "A,1,1,1\n", "face")
    assert result.file_error_code == "WRONG_TYPE" and "Industrial AI" in result.file_error


def test_trailing_comma_columns_are_ignored():
    result = check("sample_id,y_true,pred_a,pred_b,\nA,1,1,1,\nB,0,0,0,\n", "industrial")
    assert result.ok and result.row_errors == [] and result.n_used == 2


def test_cp949_message_says_how_to_fix():
    result = v.validate("sample_id,y_true,pred_a,pred_b\n불량,1,1,1\n".encode("cp949"), "industrial")
    assert "CSV UTF-8" in result.file_error


def test_unknown_kind():
    with pytest.raises(ValueError):
        v.validate(b"", "other")
