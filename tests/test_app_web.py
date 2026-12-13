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
    for text in ("Industrial AI", "Face verification", "9999", "seed 42", "0.5112017260659496",
                 "logistic regression", "XGBoost", "Run evaluation"):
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
    assert 'id="result-record"' in report and "<details class=\"card flat\" open>" in report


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
    assert "Unavailable" in block and "ZERO_DENOMINATOR" in block
    assert "denominator is zero" in block  # the meaning is listed
    assert results_block(report_of(page)) == block


def test_single_person_has_no_interval_and_no_n_valid():
    content = (HANDOVER / "tests" / "inputs" / "F3_single_person.csv").read_bytes()
    block = results_block(upload("face", content).text)
    assert "SINGLE_PERSON" in block
    assert re.search(r"95% CI\s*<span class=\"missing\">Unavailable</span>", block)
    assert "n_valid: <span class=\"missing\">Unavailable</span>" in block


def test_rejected_rows_are_listed_and_left_out():
    content = (HANDOVER / "tests" / "inputs" / "I2_hand_checked.csv").read_bytes()
    page = upload("industrial", content + b"BAD,2,1,1\n").text
    assert "1 row left out" in page and "it must be 0 or 1" in page
    assert "6 / 7" in page


def test_whole_file_error_says_what_to_fix():
    resp = upload("face", b"pair_id,score\nF1,0.5\n")
    assert resp.status_code == 422
    assert "the file cannot be used" in resp.text and "person_a_key" in resp.text
    assert "/report/" not in resp.text


def test_face_flag_conflict_reason_is_shown():
    content = b"pair_id,person_a_key,person_b_key,same_person,score\nF1,P1,P1,False,0.4\nF2,P1,P2,False,0.3\n"
    page = upload("face", content).text
    assert "same_person is False, but the two person keys are the same" in page


def test_unknown_report_is_404():
    assert client.get("/report/0000000000000000.html").status_code == 404


def test_threshold_field_is_prefilled():
    page = client.get("/").text
    assert re.search(r'name="threshold"[^>]*value="0\.5112017260659496"', page, re.S)


def test_user_threshold_on_screen_and_report():
    content = (HANDOVER / "face" / "face_pairs.csv").read_bytes()
    resp = client.post("/evaluate", data={"kind": "face", "threshold": "0.4"},
                       files={"file": ("f.csv", content, "text/csv")})
    block = results_block(resp.text)
    assert "<strong>0.4</strong>" in block and "changed by the user" in block
    assert results_block(report_of(resp.text)) == block
    assert 'value="0.4"' in resp.text  # the form keeps the entered value


def test_default_threshold_is_not_marked_as_changed():
    content = (HANDOVER / "tests" / "inputs" / "F2_score_at_threshold.csv").read_bytes()
    resp = client.post("/evaluate", data={"kind": "face", "threshold": "0.5112017260659496"},
                       files={"file": ("f.csv", content, "text/csv")})
    assert "changed by the user" not in resp.text and "as configured" in resp.text


def test_invalid_threshold_is_refused():
    content = (HANDOVER / "tests" / "inputs" / "F2_score_at_threshold.csv").read_bytes()
    resp = client.post("/evaluate", data={"kind": "face", "threshold": "abc"},
                       files={"file": ("f.csv", content, "text/csv")})
    assert resp.status_code == 422 and "is not a number" in resp.text
    assert "/report/" not in resp.text and 'value="abc"' in resp.text


def test_threshold_is_ignored_for_industrial():
    content = (HANDOVER / "tests" / "inputs" / "I2_hand_checked.csv").read_bytes()
    resp = client.post("/evaluate", data={"kind": "industrial", "threshold": "abc"},
                       files={"file": ("i.csv", content, "text/csv")})
    assert resp.status_code == 200


def test_sample_file_option_runs_the_supplied_file():
    for kind, n in (("industrial", "392 / 392"), ("face", "10,000 / 10,000")):
        resp = client.post("/evaluate", data={"kind": kind, "use_sample": "1"})
        assert resp.status_code == 200 and n in resp.text


def test_no_file_and_no_sample_says_what_to_do():
    resp = client.post("/evaluate", data={"kind": "industrial"})
    assert resp.status_code == 422 and "Use sample file" in resp.text


def test_branding_and_charts_on_screen_and_report():
    page = client.post("/evaluate", data={"kind": "industrial", "use_sample": "1"}).text
    assert 'class="topbar"' in page and ">Infer<" in page
    block = results_block(page)
    assert block.count('<svg class="chart"') == 2 and "stroke-dasharray" in block  # zero line
    report = report_of(page)
    assert results_block(report) == block and 'class="topbar"' in report
    face = results_block(client.post("/evaluate", data={"kind": "face", "use_sample": "1"}).text)
    assert face.count('<svg class="chart"') == 2  # FMR and FNMR each on their own axis


def test_charts_skip_missing_values():
    content = (HANDOVER / "tests" / "inputs" / "I3_zero_denominator.csv").read_bytes()
    block = results_block(upload("industrial", content).text)
    assert "not computable" in block


def test_distribution_histograms_match_the_intervals():
    page = client.post("/evaluate", data={"kind": "industrial", "use_sample": "1"}).text
    block = results_block(page)
    assert block.count('class="hist"') == 12 and "Bootstrap distribution" in block
    assert "Estimated metric · -0.0918" in block and "LCB: -0.1352" in block
    face = results_block(client.post("/evaluate", data={"kind": "face", "use_sample": "1"}).text)
    assert face.count('class="hist"') == 2 and "LCB: 0.1100" in face


def test_no_histogram_where_no_interval():
    content = (HANDOVER / "tests" / "inputs" / "F3_single_person.csv").read_bytes()
    block = results_block(upload("face", content).text)
    assert block.count('class="hist"') == 1 and "No distribution" in block


def test_model_a_and_b_histograms_share_the_axis():
    block = results_block(client.post("/evaluate", data={"kind": "industrial", "use_sample": "1"}).text)
    acc = block[block.index("Accuracy · Model A"):block.index("Accuracy · Difference")]
    a, b = acc.split("Accuracy · Model B", 1)
    ticks = lambda part: re.findall(r'fill="#71717a">([-0-9.]+)<', part)  # noqa: E731
    assert ticks(a) and ticks(a) == ticks(b)


def test_rerun_with_the_same_file_and_another_threshold():
    content = (HANDOVER / "face" / "face_pairs.csv").read_bytes()
    first = client.post("/evaluate", data={"kind": "face"},
                        files={"file": ("pairs.csv", content, "text/csv")}).text
    upload_id = re.search(r'name="upload_id" id="upload-id" value="([0-9a-f]+)"', first).group(1)
    again = client.post("/evaluate", data={"kind": "face", "upload_id": upload_id, "threshold": "0.45"})
    assert again.status_code == 200 and "pairs.csv" in again.text and "<strong>0.45</strong>" in again.text
    assert "same file as the last run" in again.text  # the page offers it again
    # the kept file can be re-run under the other type, e.g. after a wrong-type error
    other = client.post("/evaluate", data={"kind": "industrial", "upload_id": upload_id})
    assert other.status_code == 422 and "Select “Face verification”" in other.text
    assert "same file as the last run" in other.text


def test_oversized_request_is_refused():
    big = b"sample_id,y_true,pred_a,pred_b\n" + b"S,1,0,1\n" * 1_200_000
    resp = client.post("/evaluate", data={"kind": "industrial"}, files={"file": ("big.csv", big, "text/csv")})
    assert resp.status_code == 413


def test_report_is_standalone():
    page = client.post("/evaluate", data={"kind": "industrial", "use_sample": "1"}).text
    report = report_of(page)
    assert "fonts.googleapis" not in report and 'href="/"' not in report


def test_difference_chart_shows_the_direction():
    block = results_block(client.post("/evaluate", data={"kind": "industrial", "use_sample": "1"}).text)
    assert "model A higher" in block and "model B higher" in block
