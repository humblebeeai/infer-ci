"""Tests for the prototype dashboard pages (handover/app/main.py)."""

import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

HANDOVER = Path(__file__).resolve().parents[1] / "handover"
sys.path.insert(0, str(HANDOVER / "app"))
sys.path.insert(0, str(HANDOVER))

import main  # noqa: E402

client = TestClient(main.app)


def upload(kind, content, name="data.csv"):
    return client.post("/evaluate", data={"kind": kind},
                       files={"file": (name, content, "text/csv")})


def results_block(html):
    m = re.search(r"<!-- results:start -->(.*)<!-- results:end -->", html, re.S)
    assert m, "results block missing"
    return m.group(1)


def report_of(page):
    run_id = re.search(r'href="/report/([0-9a-f]{16})\.html"', page).group(1)
    resp = client.get(f"/report/{run_id}.html")
    assert resp.status_code == 200
    assert resp.headers["content-disposition"].startswith("attachment;")
    return resp.text


def test_form_shows_types_and_settings():
    page = client.get("/").text
    for text in ("산업 AI", "얼굴 인증", "9999", "seed 42", "0.5112017260659496",
                 "logistic regression", "XGBoost", "평가 실행"):
        assert text in page


def test_industrial_run_and_report_show_the_same_results():
    content = (HANDOVER / "industrial" / "industrial_eval.csv").read_bytes()
    resp = upload("industrial", content, "industrial_eval.csv")
    assert resp.status_code == 200
    page = resp.text
    # B - A accuracy on the real data, 4 decimals, sign kept
    for text in ("-0.0918", "[-0.1352, -0.0485]", "n_valid: 9999 / 9999", "392 / 392"):
        assert text in page
    report = report_of(page)
    assert results_block(report) == results_block(page)
    assert 'id="result-record"' in report and "<details class=\"card\" open>" in report


def test_face_run_shows_threshold_rates_and_report():
    content = (HANDOVER / "face" / "face_pairs.csv").read_bytes()
    page = upload("face", content, "face_pairs.csv").text
    for text in ("0.5112017260659496", "FMR", "FNMR", "0.1355", "[0.1100, 0.1630]",
                 "[0.0000, 0.0019]", "n_valid: 9999 / 9999"):
        assert text in page
    assert results_block(report_of(page)) == results_block(page)


def test_null_and_warnings_on_screen_and_report():
    content = (HANDOVER / "tests" / "inputs" / "I3_zero_denominator.csv").read_bytes()
    page = upload("industrial", content).text
    block = results_block(page)
    assert "산출 불가" in block and "ZERO_DENOMINATOR" in block
    assert "분모가 0" in block  # the Korean meaning is listed
    assert results_block(report_of(page)) == block


def test_single_person_has_no_interval_and_no_n_valid():
    content = (HANDOVER / "tests" / "inputs" / "F3_single_person.csv").read_bytes()
    block = results_block(upload("face", content).text)
    assert "SINGLE_PERSON" in block
    assert re.search(r"95% CI\s*<span class=\"missing\">산출 불가</span>", block)
    assert "n_valid: <span class=\"missing\">산출 불가</span>" in block


def test_rejected_rows_are_listed_and_left_out():
    content = (HANDOVER / "tests" / "inputs" / "I2_hand_checked.csv").read_bytes()
    page = upload("industrial", content + b"BAD,2,1,1\n").text
    assert "제외한 행 1개" in page and "0 또는 1이어야 합니다" in page
    assert "6 / 7" in page


def test_whole_file_error_says_what_to_fix():
    resp = upload("face", b"pair_id,score\nF1,0.5\n")
    assert resp.status_code == 422
    assert "파일을 처리할 수 없습니다" in resp.text and "person_a_key" in resp.text
    assert "/report/" not in resp.text


def test_face_flag_conflict_reason_is_shown():
    content = b"pair_id,person_a_key,person_b_key,same_person,score\nF1,P1,P1,False,0.4\nF2,P1,P2,False,0.3\n"
    page = upload("face", content).text
    assert "same_person=False이지만 두 사람 키가 같습니다" in page


def test_unknown_report_is_404():
    assert client.get("/report/0000000000000000.html").status_code == 404
