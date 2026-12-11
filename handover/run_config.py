"""Load ``config.yaml`` and run the prototype calculations with infer-ci (A7).

Usage::

    python handover/run_config.py handover/config.yaml          # prints the results as JSON
    python handover/run_config.py --acceptance OUT_DIR          # infer-ci's export of the A8 cases

    from run_config import load_config, run_industrial, run_face, format_value
    cfg = load_config("handover/config.yaml")
    industrial = run_industrial(cfg)   # {metric: ComparisonResult.to_dict() + display}
    face = run_face(cfg)               # {rate: CIResult.to_dict() + display}

Every result carries ``display``: its estimate and bounds as text, by the
display rule, so the screen and the report show them without rounding.

``load_config`` fails with a ``ConfigError`` that names the field when a field
is missing, unknown, of the wrong type or has an unsupported value, and when a
data file's SHA-256 does not match. A package version that differs from
``versions`` gives a ``ConfigVersionWarning``: results may then differ in the
last digits.
"""

import argparse
import hashlib
import json
import math
import platform
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

import infer_ci
from infer_ci import compare_models, verification_rate_ci

METRICS = ("accuracy", "precision", "recall", "f1")
RATES = ("FMR", "FNMR")


class ConfigError(ValueError):
    """The config is incomplete or wrong; the message names the field."""


class ConfigVersionWarning(UserWarning):
    """A package version differs from the one in the config."""


# Field -> type, or a nested schema. Lists are (list, item type).
SCHEMA = {
    "config_version": int,
    "bootstrap": {
        "method": str, "quantile_method": str, "n_resamples": int, "seed": int,
        "confidence": float, "min_valid_ratio": float,
    },
    "industrial": {
        "data_file": str, "data_sha256": str, "models_file": str, "models_sha256": str,
        "model_a": str, "model_b": str, "pos_label": int, "metrics": (list, str),
        "resampling_unit": str,
    },
    "face": {
        "data_file": str, "data_sha256": str, "threshold_file": str,
        "threshold_sha256": str, "threshold": float, "rates": (list, str),
        "resampling_unit": str,
    },
    "display": {
        "rounding": str, "metric_decimals": int, "rate_as_percent": bool,
        "rate_percent_decimals": int, "missing": str,
    },
    "versions": {"infer_ci": str, "numpy": str, "scipy": str, "python": str},
}

# Fields whose value must be one of these (the only settings the handover supports).
ALLOWED = {
    "config_version": {1},
    "bootstrap.method": {"bootstrap_percentile"},
    "bootstrap.quantile_method": {"linear"},
    "industrial.resampling_unit": {"row"},
    "face.resampling_unit": {"person"},
    "display.rounding": {"half_up"},
}


def _type_ok(value, expected):
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:  # YAML reads 1 as int; accept it for a float field
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def _check(data, schema, prefix=""):
    if not isinstance(data, dict):
        raise ConfigError(f"{prefix.rstrip('.') or 'config'}: expected a mapping")
    for key in data:
        if key not in schema:
            raise ConfigError(f"{prefix}{key}: unknown field")
    for key, expected in schema.items():
        name = f"{prefix}{key}"
        if key not in data or data[key] is None:
            raise ConfigError(f"{name}: missing")
        value = data[key]
        if isinstance(expected, dict):
            _check(value, expected, name + ".")
        elif isinstance(expected, tuple):
            if not isinstance(value, list) or not value \
                    or not all(_type_ok(v, expected[1]) for v in value):
                raise ConfigError(f"{name}: expected a non-empty list of "
                                  f"{expected[1].__name__}")
        elif not _type_ok(value, expected):
            raise ConfigError(f"{name}: expected {expected.__name__}, "
                              f"got {type(value).__name__} {value!r}")


def _get(cfg, dotted):
    for part in dotted.split("."):
        cfg = cfg[part]
    return cfg


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_values(cfg):
    for field, allowed in ALLOWED.items():
        if _get(cfg, field) not in allowed:
            raise ConfigError(f"{field}: {_get(cfg, field)!r} is not supported; "
                              f"use {sorted(allowed)}")
    b = cfg["bootstrap"]
    if b["n_resamples"] < 1 or b["seed"] < 0 or b["seed"] >= 2 ** 32:
        raise ConfigError("bootstrap: n_resamples must be >= 1 and seed in [0, 2**32)")
    if not 0 < b["confidence"] < 1 or not 0 <= b["min_valid_ratio"] <= 1:
        raise ConfigError("bootstrap: confidence must be in (0, 1), "
                          "min_valid_ratio in [0, 1]")
    for field, allowed in (("industrial.metrics", METRICS), ("face.rates", RATES)):
        unknown = [v for v in _get(cfg, field) if v not in allowed]
        if unknown:
            raise ConfigError(f"{field}: unknown {unknown}; choose from {list(allowed)}")
    if not math.isfinite(cfg["face"]["threshold"]):
        raise ConfigError("face.threshold: must be a finite number")
    d = cfg["display"]
    if not 0 <= d["metric_decimals"] <= 10 or not 0 <= d["rate_percent_decimals"] <= 10:
        raise ConfigError("display: decimals must be between 0 and 10")


def _check_files(cfg, base):
    for section, file_key, hash_key in (("industrial", "data_file", "data_sha256"),
                                        ("industrial", "models_file", "models_sha256"),
                                        ("face", "data_file", "data_sha256"),
                                        ("face", "threshold_file", "threshold_sha256")):
        path = base / cfg[section][file_key]
        name = f"{section}.{file_key}"
        if not path.is_file():
            raise ConfigError(f"{name}: file not found: {path}")
        digest = _sha256(path)
        if digest != cfg[section][hash_key]:
            raise ConfigError(f"{name}: SHA-256 {digest} does not match "
                              f"{section}.{hash_key}; the data has changed")
    recorded = json.loads((base / cfg["face"]["threshold_file"]).read_text())["threshold"]
    if recorded != cfg["face"]["threshold"]:
        raise ConfigError(f"face.threshold: {cfg['face']['threshold']!r} differs from "
                          f"{recorded!r} in face.threshold_file")


def _check_versions(cfg):
    running = {"infer_ci": infer_ci.__version__, "numpy": np.__version__,
               "scipy": scipy.__version__,
               "python": ".".join(platform.python_version_tuple()[:2])}
    for name, expected in cfg["versions"].items():
        if running[name] != expected:
            warnings.warn(f"versions.{name}: config says {expected}, running {running[name]}; "
                          "results may differ in the last digits", ConfigVersionWarning,
                          stacklevel=3)


def load_config(path):
    """Read and check ``config.yaml``. Returns a dict with ``base_dir`` added."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _check(cfg, SCHEMA)
    _check_values(cfg)
    base = path.resolve().parent
    _check_files(cfg, base)
    _check_versions(cfg)
    return {**cfg, "base_dir": base}


def bootstrap_kwargs(cfg):
    """Arguments shared by every infer-ci call."""
    b = cfg["bootstrap"]
    return {"n_resamples": b["n_resamples"], "seed": b["seed"],
            "confidence": float(b["confidence"]),
            "min_valid_ratio": float(b["min_valid_ratio"])}


def read_csv(path, float_columns=()):
    """Read a data file; ``float_columns`` are parsed exactly with Python's ``float()``.

    pandas 2's default float parser is off in the last digit (about 1e-16) for
    most face scores, and pandas 3 deprecates ``float_precision``. The face
    threshold test ``score >= threshold`` is exact, so read the scores exactly.
    """
    return pd.read_csv(path, converters={c: float for c in float_columns})


def with_display(result, cfg, kind):
    """Add ``display``: estimate and bounds as text, by the display rule."""
    result["display"] = {k: format_value(result[k], cfg, kind)
                         for k in ("estimate", "ci_lower", "ci_upper")}
    return result


def evaluate_industrial(df, cfg):
    """compare_models for every configured metric on a DataFrame with
    ``y_true``, ``pred_a`` and ``pred_b``: {metric: ComparisonResult.to_dict()}."""
    sec = cfg["industrial"]
    out = {}
    for m in sec["metrics"]:
        res = compare_models(df["y_true"], df["pred_a"], df["pred_b"], metric=m,
                             pos_label=sec["pos_label"], **bootstrap_kwargs(cfg)).to_dict()
        for part in ("model_a", "model_b", "diff"):
            with_display(res[part], cfg, "metric")
        out[m] = res
    return out


def evaluate_face(df, cfg):
    """verification_rate_ci for every configured rate on a DataFrame of pairs:
    {rate: CIResult.to_dict()}. Read scores exactly (see ``read_csv``)."""
    sec = cfg["face"]
    return {r: with_display(verification_rate_ci(df, threshold=float(sec["threshold"]), rate=r,
                                                 **bootstrap_kwargs(cfg)).to_dict(), cfg, "rate")
            for r in sec["rates"]}


def run_industrial(cfg, data_file=None):
    """``evaluate_industrial`` on the configured data file.

    ``data_file`` replaces the configured file, for example an acceptance input.
    """
    return evaluate_industrial(
        read_csv(data_file or cfg["base_dir"] / cfg["industrial"]["data_file"]), cfg)


def run_face(cfg, data_file=None):
    """``evaluate_face`` on the configured data file.

    ``data_file`` replaces the configured file, for example an acceptance input.
    """
    return evaluate_face(
        read_csv(data_file or cfg["base_dir"] / cfg["face"]["data_file"],
                 float_columns=["score"]), cfg)


def export_acceptance(cfg, out_dir):
    """Write infer-ci's results for every case in ``tests/cases.yaml`` to ``out_dir``.

    One ``<case>.json`` per case plus ``display_cases.json``: the format that
    ``tests/compare.py`` checks, so this is also a worked example of an export.
    Several cases are built to trigger warning codes; those are recorded in the
    JSON, so infer-ci's printed warnings are not shown here.
    """
    tests = cfg["base_dir"] / "tests"
    cases = yaml.safe_load((tests / "cases.yaml").read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases["cases"]:
        path = tests / case["input"]
        if _sha256(path) != case["sha256"]:
            raise ConfigError(f"{case['id']}: {case['input']} does not match its sha256")
        run = run_industrial if case["kind"] == "industrial" else run_face
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", infer_ci.InferCIWarning)
            results = run(cfg, path)
        _write_json(out_dir / f"{case['id']}.json", {"case": case["id"], "results": results})
    display = json.loads((tests / "expected" / "display_cases.json").read_text(encoding="utf-8"))
    _write_json(out_dir / "display_cases.json", {"cases": [
        {**c, "text": format_value(c["value"], cfg, c["kind"])} for c in display["cases"]]})


def _write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def format_value(value, cfg, kind="metric"):
    """Display text for one value, by the config's rounding rule.

    ``kind="metric"`` for accuracy, precision, recall, F1 and B - A;
    ``kind="rate"`` for FMR and FNMR. ``None`` gives the ``missing`` text.
    Rounding starts from the shortest exact decimal of the float (its repr),
    so 0.1235 rounds to 0.124 as written, not to 0.123 as binary rounding would.
    """
    d = cfg["display"]
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return d["missing"]
    if kind not in ("metric", "rate"):
        raise ValueError("kind must be 'metric' or 'rate'")
    number = Decimal(repr(float(value)))
    percent = kind == "rate" and d["rate_as_percent"]
    if percent:
        number *= 100
    places = d["rate_percent_decimals"] if percent else d["metric_decimals"]
    rounded = number.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    if rounded == 0:
        rounded = abs(rounded)  # -0.0001 shows as 0.000, not -0.000
    return f"{rounded:f}" + ("%" if percent else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the prototype calculations from config.yaml")
    parser.add_argument("config", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "config.yaml")
    parser.add_argument("--acceptance", type=Path, metavar="OUT_DIR",
                        help="write infer-ci's export of the acceptance cases to OUT_DIR")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.acceptance:
        export_acceptance(cfg, args.acceptance)
    else:
        print(json.dumps({"industrial": run_industrial(cfg), "face": run_face(cfg)}, indent=2))
