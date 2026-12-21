"""Write the acceptance expected results (A8) from the reference implementation.

    python handover/tests/make_expected.py            # writes handover/tests/expected/
    python handover/tests/make_expected.py --out DIR  # or to another folder

Every case in ``cases.yaml`` runs with the settings in ``../config.yaml``. The
numbers come from ``tests/reference/reference.py``, a slow implementation
written from the specification, never from infer-ci: this script blocks
``import infer_ci``, so the expected results cannot copy the library. Inputs
are read with Python's ``float()``, which is exact. Display text follows the
rule in ``handover/README.md``: round the shortest decimal text half up.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import yaml

sys.modules["infer_ci"] = None  # any import of infer_ci now fails
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tests.reference import reference  # noqa: E402

SCHEMA_VERSION = 1
DISPLAY_CASES = [  # (value, kind): ties and edge values of the display rule
    (0.1235, "metric"), (-0.0925, "metric"), (0.1385, "metric"), (0.125, "metric"),
    (-0.0001, "metric"), (0.0, "metric"), (1.0, "metric"), (None, "metric"),
    (0.01005, "rate"), (0.00125, "rate"), (0.000625, "rate"), (0.00005, "rate"),
    (0.1355, "rate"), (0.0, "rate"), (1.0, "rate"), (None, "rate"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def display(value, kind, rule):
    """Display text for one value: shortest decimal text, x100 for a rate, half up."""
    if value is None:
        return rule["missing"]
    number = Decimal(repr(float(value)))
    percent = kind == "rate" and rule["rate_as_percent"]
    if percent:
        number *= 100
    places = rule["rate_percent_decimals"] if percent else rule["metric_decimals"]
    rounded = number.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    if rounded == 0:
        rounded = abs(rounded)
    return f"{rounded:f}" + ("%" if percent else "")


def with_display(result, kind, rule):
    result["display"] = {k: display(result[k], kind, rule)
                         for k in ("estimate", "ci_lower", "ci_upper")}
    return result


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def industrial_results(path, cfg, kwargs):
    rows = read_rows(path)
    y, a, b = ([int(r[c]) for r in rows] for c in ("y_true", "pred_a", "pred_b"))
    pos = cfg["industrial"]["pos_label"]
    out = {}
    for metric in cfg["industrial"]["metrics"]:
        res = reference.compare_models_reference(y, a, b, metric, pos_label=pos, **kwargs)
        out[metric] = {part: with_display({**res[part], "n": len(rows)}, "metric", cfg["display"])
                       for part in ("model_a", "model_b", "diff")}
    return out


def face_results(path, cfg, kwargs):
    flags = {"True": True, "False": False}
    pairs = [(r["person_a_key"], r["person_b_key"], float(r["score"]), flags[r["same_person"]])
             for r in read_rows(path)]
    threshold = cfg["face"]["threshold"]
    return {rate: with_display(reference.verification_reference(pairs, threshold, rate, **kwargs),
                               "rate", cfg["display"])
            for rate in cfg["face"]["rates"]}


def build(out_dir):
    cases = yaml.safe_load((HERE / "cases.yaml").read_text())
    cfg = yaml.safe_load((HERE / cases["settings"]).read_text())
    b = cfg["bootstrap"]
    kwargs = {"n_resamples": b["n_resamples"], "seed": b["seed"],
              "confidence": float(b["confidence"]), "min_valid_ratio": float(b["min_valid_ratio"])}
    generated_by = {"script": "handover/tests/make_expected.py",
                    "reference": "tests/reference/reference.py",
                    "numpy": np.__version__,
                    "python": ".".join(platform.python_version_tuple()[:2])}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases["cases"]:
        path = HERE / case["input"]
        if sha256(path) != case["sha256"]:
            raise SystemExit(f"{case['id']}: {case['input']} does not match its sha256 in cases.yaml")
        if case["kind"] == "industrial":
            settings = {**kwargs, "pos_label": cfg["industrial"]["pos_label"]}
            results = industrial_results(path, cfg, kwargs)
        else:
            settings = {**kwargs, "threshold": cfg["face"]["threshold"]}
            results = face_results(path, cfg, kwargs)
        write(out_dir / f"{case['id']}.json", {
            "schema_version": SCHEMA_VERSION, "case": case["id"], "kind": case["kind"],
            "input": case["input"], "input_sha256": case["sha256"], "tests": case["tests"],
            "settings": {**settings, "method": b["method"], "quantile_method": b["quantile_method"]},
            "generated_by": generated_by, "results": results})
    write(out_dir / "display_cases.json", {
        "schema_version": SCHEMA_VERSION, "rule": cfg["display"],
        "cases": [{"value": v, "kind": k, "text": display(v, k, cfg["display"])}
                  for v, k in DISPLAY_CASES]})


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "expected")
    build(parser.parse_args().out)
