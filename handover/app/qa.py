"""End-to-end check of a running dashboard against the acceptance cases.

Usage (inside the image, against the running app, or from a checkout)::

    docker exec app-dashboard-1 python app/qa.py                  # inside the running container
    python handover/app/qa.py http://127.0.0.1:8000 --out qa.json  # from a checkout, with the venv

For every case in ``../tests/cases.yaml`` it uploads the input through the page,
downloads the HTML report, and checks on **both** outputs:

- every estimate and both interval bounds equal the expected value shown with the
  dashboard's display rule (``settings.yaml``: four decimals);
- ``n_valid`` equals the expected count and is an integer;
- the warning codes shown equal the engine's;
- the results part of the report is identical to the screen;
- no sample, pair or person identifier appears.

It then sends invalid inputs (too many rows or pairs, missing columns, empty and
out-of-range values, duplicate keys, both same-person flag conflicts, a bad
threshold) and checks each is rejected with a reason and that rejected rows stay
out of the calculation. Prints a summary and exits with 1 if anything fails.
Standard library only, apart from ``evaluate.py`` for the display rule.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

APP = Path(__file__).resolve().parent
HANDOVER = APP.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(HANDOVER))

import yaml  # noqa: E402

from evaluate import format_number, load_settings  # noqa: E402

RESULTS = re.compile(r"<!-- results:start -->(.*)<!-- results:end -->", re.S)
RECORD = re.compile(r'<script type="application/json" id="result-record">(.*?)</script>', re.S)
BADGE = re.compile(r'class="badge"[^>]*>([A-Z_]+)<')
# Sample, pair and person IDs used in the acceptance inputs (P088, F00001, SECOM-1176, F2-01, I3-01).
IDENTIFIER = re.compile(r"\bP\d{3}\b|\bF\d{5}\b|\bSECOM-\d+\b|\b[FI][1-7]-\d{2}\b")


def post(base, fields, file=None):
    """POST multipart form data; returns (status, html)."""
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    if file:
        name, content = file
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                     f'filename="{name}"\r\nContent-Type: text/csv\r\n\r\n'.encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{base}/evaluate", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode("utf-8")


def parts_of(kind, results):
    """(name, part, result) for every result: model_a/model_b/diff for industrial."""
    for name, res in results.items():
        if kind == "industrial":
            for part in ("model_a", "model_b", "diff"):
                yield name, part, res[part]
        else:
            yield name, None, res


def check_case(base, case, display):
    path = HANDOVER / "tests" / case["input"]
    status, page = post(base, {"kind": case["kind"]}, (path.name, path.read_bytes()))
    problems = []
    if status != 200:
        return {"case": case["id"], "values": 0, "problems": [f"HTTP {status}"]}
    run_id = re.search(r'/report/([0-9a-f]{16})\.html', page).group(1)
    report = get(f"{base}/report/{run_id}.html")
    screen, rep = RESULTS.search(page).group(1), RESULTS.search(report).group(1)
    if screen != rep:
        problems.append("report results differ from the screen")
    record = json.loads(RECORD.search(report).group(1).replace("<\\/", "</"))
    expected = json.loads((HANDOVER / "tests" / "expected" / f"{case['id']}.json")
                          .read_text(encoding="utf-8"))["results"]
    got = {(n, p): r for n, p, r in parts_of(case["kind"], record["results"])}
    n_values = 0
    for name, part, exp in parts_of(case["kind"], expected):
        r = got[(name, part)]
        where = f"{name}.{part}" if part else name
        for key in ("estimate", "ci_lower", "ci_upper"):
            text = format_number(exp[key], display)
            n_values += 1
            if r["display"][key] != text:
                problems.append(f"{where}.{key}: expected {text}, got {r['display'][key]}")
            elif text not in screen:
                problems.append(f"{where}.{key}: {text} not on the screen")
        if r["n_valid"] != exp["n_valid"] or (r["n_valid"] is not None and type(r["n_valid"]) is not int):
            problems.append(f"{where}.n_valid: expected {exp['n_valid']}, got {r['n_valid']}")
        codes = sorted(w["code"] for w in r["warnings"])
        if codes != sorted(exp["warnings"]):
            problems.append(f"{where}.warnings: expected {sorted(exp['warnings'])}, got {codes}")
    expected_codes = sorted({c for _, _, e in parts_of(case["kind"], expected) for c in e["warnings"]})
    if sorted(set(BADGE.findall(screen))) != expected_codes:
        problems.append(f"warning badges {sorted(set(BADGE.findall(screen)))} != {expected_codes}")
    leaked = sorted(set(IDENTIFIER.findall(page + report)))
    if leaked:
        problems.append(f"identifiers in the output: {leaked[:5]}")
    return {"case": case["id"], "kind": case["kind"], "values": n_values,
            "warnings": expected_codes, "problems": problems}


IND = "sample_id,y_true,pred_a,pred_b\n"
FACE = "pair_id,person_a_key,person_b_key,same_person,score\n"
INVALID = [
    # (name, kind, content, text that must appear, rows used after rejection or None)
    ("industrial: 10,001 rows", "industrial", IND + "".join(f"S{i},1,0,1\n" for i in range(10_001)),
     "Too many rows", None),
    ("face: 10,001 pairs", "face", FACE + "".join(f"F{i},A{i},B{i},False,0.1\n" for i in range(10_001)),
     "Too many rows", None),
    ("industrial: missing column", "industrial", "sample_id,y_true,pred_a\nA,1,1\n", "missing: pred_b", None),
    ("industrial: empty value", "industrial", IND + "A,,1,1\nB,0,0,0\n", "y_true is empty", "1 / 2"),
    ("industrial: value out of range", "industrial", IND + "A,2,1,1\nB,0,0,0\n", "it must be 0 or 1", "1 / 2"),
    ("industrial: duplicate key", "industrial", IND + "A,1,1,1\nA,0,0,0\nB,0,0,0\n", "also appears on line", "1 / 3"),
    ("face: same keys labelled different people", "face", FACE + "F1,A,A,False,0.9\nF2,A,B,False,0.1\n",
     "the two person keys are the same", "1 / 2"),
    ("face: different keys labelled the same person", "face", FACE + "F1,A,B,True,0.9\nF2,C,C,True,0.8\n",
     "the two person keys are different", "1 / 2"),
    ("face: wrong evaluation type", "industrial", FACE + "F1,A,B,False,0.1\n", "Select “Face verification”", None),
]


def check_invalid(base):
    out = []
    for name, kind, content, text, used in INVALID:
        status, page = post(base, {"kind": kind}, ("input.csv", content.encode()))
        ok = text in page and (status == 422 if used is None else status == 200 and f"{used}" in page)
        out.append({"check": name, "status": status, "ok": ok})
    status, page = post(base, {"kind": "face", "threshold": "abc"},
                        ("f.csv", (FACE + "F1,A,B,False,0.1\n").encode()))
    out.append({"check": "face: threshold that is not a number", "status": status,
                "ok": status == 422 and "is not a number" in page})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", nargs="?", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, help="write the full result as JSON")
    args = parser.parse_args(argv)
    base = args.base.rstrip("/")
    display = load_settings()["display"]
    cases = yaml.safe_load((HANDOVER / "tests" / "cases.yaml").read_text(encoding="utf-8"))["cases"]
    case_results = [check_case(base, c, display) for c in cases]
    invalid = check_invalid(base)
    for r in case_results:
        print(f"{'PASS' if not r['problems'] else 'FAIL'}  {r['case']:24} {r['values']:3} values"
              + "".join(f"\n      {p}" for p in r["problems"]))
    for r in invalid:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']} (HTTP {r['status']})")
    total = sum(r["values"] for r in case_results)
    failed = sum(bool(r["problems"]) for r in case_results) + sum(not r["ok"] for r in invalid)
    print(f"\n{len(cases)} cases, {total} values on screen and report; "
          f"{len(invalid)} invalid-input checks; {failed} failed")
    if args.out:
        args.out.write_text(json.dumps({"cases": case_results, "invalid_inputs": invalid,
                                        "values_checked": total, "failed": failed},
                                       indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
