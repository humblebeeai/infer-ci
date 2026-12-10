"""Check a prototype's exported results against the acceptance expected results (A8).

    python handover/tests/compare.py EXPORT_DIR
    python handover/tests/compare.py EXPORT_DIR --expected DIR --tolerance 1e-9

EXPORT_DIR holds one ``<case>.json`` per file in ``expected/`` (including
``display_cases.json``), in the same shape: ``{"results": ...}`` with the same
keys. Extra keys are ignored. Rules:

- ``estimate``, ``ci_lower``, ``ci_upper``: within the tolerance (default 1e-9);
  ``null`` must stay ``null``.
- Counts (``n``, ``n_resamples``, ``n_valid``, ``n_pairs``, ``n_errors``,
  ``n_persons``): exactly equal.
- ``warnings``: the same set of codes. Plain codes or infer-ci's
  ``{"code", "message"}`` entries are both accepted; order does not matter.
- ``display`` text and the display cases: exactly equal.

Prints one line per case and every difference found. Exit code 0 when all
cases pass, 1 otherwise. Uses only the Python standard library.
"""

import argparse
import json
import math
import sys
from pathlib import Path

NUMBERS = ("estimate", "ci_lower", "ci_upper")
COUNTS = ("n", "n_resamples", "n_valid", "n_pairs", "n_errors", "n_persons")


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_number(where, expected, got, tol, errors):
    if expected is None or got is None:
        if expected is not got:
            errors.append(f"{where}: expected {json.dumps(expected)}, got {json.dumps(got)}")
    elif not is_number(got) or not math.isfinite(got):
        errors.append(f"{where}: expected a number, got {json.dumps(got)}")
    elif abs(expected - got) > tol:
        errors.append(f"{where}: expected {expected!r}, got {got!r} (difference {abs(expected - got):.3g})")


def codes(warnings):
    return sorted(w["code"] if isinstance(w, dict) else w for w in warnings or [])


def check_result(where, expected, got, tol, errors):
    if not isinstance(got, dict):
        errors.append(f"{where}: missing")
        return
    for key in NUMBERS:
        check_number(f"{where}.{key}", expected[key], got.get(key, "missing"), tol, errors)
    for key in COUNTS:
        if key in expected:
            value = got.get(key, "missing")
            if value != expected[key] or isinstance(value, bool):
                errors.append(f"{where}.{key}: expected {json.dumps(expected[key])}, got {json.dumps(value)}")
    try:
        got_codes = codes(got.get("warnings"))
    except (TypeError, KeyError):
        got_codes = None
    if got_codes != sorted(expected["warnings"]):
        errors.append(f"{where}.warnings: expected {sorted(expected['warnings'])}, got {got_codes}")
    got_display = got.get("display") if isinstance(got.get("display"), dict) else {}
    for key, text in expected["display"].items():
        if got_display.get(key) != text:
            errors.append(f"{where}.display.{key}: expected {text!r}, got {got_display.get(key)!r}")


def compare_case(expected, got, tol):
    errors = []
    results = got.get("results") if isinstance(got, dict) else None
    if not isinstance(results, dict):
        return ["results: missing"]
    for name, exp in expected["results"].items():
        if "estimate" in exp:  # face: {rate: result}
            check_result(name, exp, results.get(name), tol, errors)
        else:  # industrial: {metric: {model_a, model_b, diff}}
            parts = results.get(name) if isinstance(results.get(name), dict) else {}
            for part, exp_part in exp.items():
                check_result(f"{name}.{part}", exp_part, parts.get(part), tol, errors)
    return errors


def compare_display(expected, got):
    """Match each display case on (value, kind), so the export may list them in any order."""
    got_cases = got.get("cases") if isinstance(got, dict) else None
    if not isinstance(got_cases, list):
        return ["cases: expected a list of {value, kind, text} entries"]
    texts = {}
    for case in got_cases:
        if isinstance(case, dict) and "value" in case and "kind" in case:
            texts[(case["value"], case["kind"])] = case.get("text")
    errors = []
    for exp in expected["cases"]:
        key = (exp["value"], exp["kind"])
        if key not in texts:
            errors.append(f"{exp['kind']} {exp['value']!r}: missing")
        elif texts[key] != exp["text"]:
            errors.append(f"{exp['kind']} {exp['value']!r}: expected {exp['text']!r}, got {texts[key]!r}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--expected", type=Path, default=Path(__file__).resolve().parent / "expected")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args(argv)

    failed = 0
    files = sorted(args.expected.glob("*.json"))
    for path in files:
        expected = json.loads(path.read_text(encoding="utf-8"))
        export = args.export_dir / path.name
        if not export.is_file():
            errors = [f"file not found: {export}"]
        else:
            try:
                got = json.loads(export.read_text(encoding="utf-8"))
            except json.JSONDecodeError as err:
                got, errors = None, [f"not valid JSON: {err}"]
            else:
                errors = (compare_display(expected, got) if path.stem == "display_cases"
                          else compare_case(expected, got, args.tolerance))
        failed += bool(errors)
        print(f"{'PASS' if not errors else 'FAIL'}  {path.stem}")
        for line in errors:
            print(f"      {line}")
    print(f"\n{len(files) - failed} of {len(files)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
