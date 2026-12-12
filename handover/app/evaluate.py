"""Run one evaluation and build the result record that feeds the screen and the report.

The record is plain JSON data:

- ``input``: file name, SHA-256, row counts and every rejected row with its reason;
- ``settings``: everything needed to repeat the run (bootstrap, positive class or
  threshold, resampling unit, display rule) and the SHA-256 of ``config.yaml``;
- ``models`` / ``threshold_source``: what was compared or which threshold was used;
- ``versions``: infer-ci, numpy, scipy, pandas, Python and the machine;
- ``results``: ``to_dict()`` of every infer-ci result, unchanged, plus ``display``
  (the text shown on both outputs) and ``warning_messages``.

The screen and the HTML report are rendered from this one record, so they show
the same values.
"""

import hashlib
import json
import math
import platform
import sys
import warnings
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

APP_DIR = Path(__file__).resolve().parent
HANDOVER_DIR = APP_DIR.parent
if str(HANDOVER_DIR) not in sys.path:
    sys.path.insert(0, str(HANDOVER_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import infer_ci  # noqa: E402
import run_config  # noqa: E402
import distributions  # noqa: E402
from validate import NUMBER, validate  # noqa: E402

RECORD_VERSION = 1

METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                 "f1": "F1"}
RATE_LABELS = {"FMR": "FMR · false match rate (different people accepted as the same person)",
               "FNMR": "FNMR · false non-match rate (the same person rejected)"}


def load_settings(path=APP_DIR / "settings.yaml"):
    with open(path, encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    d = settings["display"]
    if d["rounding"] != "half_up" or not isinstance(d["decimals"], int) \
            or not 0 <= d["decimals"] <= 10:
        raise ValueError("settings.yaml: display.rounding must be half_up, decimals 0-10")
    return settings


def format_number(value, display):
    """Display text for one value on the 0-1 scale.

    ``None`` (and NaN) gives the missing text. Rounding starts from the float's
    shortest exact decimal (its repr), half away from zero. A measured zero shows
    as 0.0000; a negative value keeps its sign even when it rounds to zero.
    """
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return display["missing"]
    places = display["decimals"]
    if abs(value) < 1e-12:  # floating-point noise of a difference (B - A), not a measurement
        value = 0.0
    number = Decimal(repr(float(value)))
    rounded = number.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    text = f"{abs(rounded):f}"
    negative = number < 0 and (rounded != 0 or display.get("keep_negative_sign", True))
    return ("-" if negative else "") + text


def _add_display(result, display):
    result["display"] = {k: format_number(result[k], display)
                         for k in ("estimate", "ci_lower", "ci_upper")}
    # to_dict() gives {"code", "message"} entries with infer-ci's own text
    result["warning_messages"] = [{"code": w["code"], "message": w["message"]}
                                  for w in result["warnings"]]
    return result


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def versions():
    return {"infer_ci": infer_ci.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__,
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}"}


def settings_record(cfg, kind, display):
    b = cfg["bootstrap"]
    out = {"method": b["method"], "quantile_method": b["quantile_method"],
           "n_resamples": b["n_resamples"], "seed": b["seed"],
           "confidence": b["confidence"], "min_valid_ratio": b["min_valid_ratio"],
           "display": dict(display),
           "config_sha256": _sha256((cfg["base_dir"] / "config.yaml").read_bytes())}
    if kind == "industrial":
        sec = cfg["industrial"]
        out.update(pos_label=sec["pos_label"], metrics=list(sec["metrics"]),
                   resampling_unit=sec["resampling_unit"],
                   difference="model_b - model_a")
    else:
        sec = cfg["face"]
        out.update(threshold=sec["threshold"], rates=list(sec["rates"]),
                   resampling_unit=sec["resampling_unit"],
                   match_rule="score >= threshold")
    return out


def parse_threshold(text):
    """The threshold typed by the user, parsed exactly with ``float()``.

    Returns ``(value, None)``, or ``(None, message)`` when it is not a finite number.
    Empty text means the configured threshold: ``(None, None)``.
    """
    text = (text or "").strip()
    if not text:
        return None, None
    if text.lower().lstrip("+-") in ("inf", "infinity", "nan"):
        return None, f"The threshold '{text[:30]}' must be a finite number"
    if not NUMBER.fullmatch(text):
        return None, f"The threshold '{text[:30]}' is not a number"
    value = float(text)
    if not math.isfinite(value):
        return None, f"The threshold '{text[:30]}' must be a finite number"
    return value, None


def _row_errors(validation):
    return [{"line": e.line, "column": e.column, "code": e.code, "message": e.message}
            for e in validation.row_errors]


def evaluate(content: bytes, kind: str, file_name: str, cfg, settings, threshold=None):
    """Check ``content`` and, if usable, run the evaluation.

    ``threshold`` replaces the configured face threshold for this run; the record
    keeps both values.

    Returns ``(validation, record)``; ``record`` is None when the whole file is
    rejected (``validation.file_error`` says why).
    """
    validation = validate(content, kind)
    if not validation.ok:
        return validation, None
    display = settings["display"]
    configured_threshold = cfg["face"]["threshold"]
    if kind == "face" and threshold is not None:
        cfg = {**cfg, "face": {**cfg["face"], "threshold": float(threshold)}}
    with warnings.catch_warnings(), distributions.capture() as captured:
        # the codes are recorded in each result; the printed warnings add nothing
        warnings.simplefilter("ignore", infer_ci.InferCIWarning)
        if kind == "industrial":
            results = run_config.evaluate_industrial(validation.data, cfg)
            for res in results.values():
                for part in ("model_a", "model_b", "diff"):
                    _add_display(res[part], display)
        else:
            results = run_config.evaluate_face(validation.data, cfg)
            for res in results.values():
                _add_display(res, display)
    record = {
        "record_version": RECORD_VERSION,
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {"file_name": file_name, "sha256": _sha256(content),
                  "n_rows": validation.n_rows, "n_used": validation.n_used,
                  "n_rejected_rows": validation.n_rejected_rows,
                  "row_errors": _row_errors(validation)},
        "settings": settings_record(cfg, kind, display),
        "versions": versions(),
        "results": results,
    }
    if kind == "industrial":
        sec = cfg["industrial"]
        record["models"] = {"model_a": sec["model_a"], "model_b": sec["model_b"],
                            "models_file": sec["models_file"],
                            "models_sha256": sec["models_sha256"]}
    else:
        sec = cfg["face"]
        record["threshold_source"] = {"threshold_file": sec["threshold_file"],
                                      "threshold_sha256": sec["threshold_sha256"],
                                      "configured_threshold": configured_threshold,
                                      "changed_by_user": sec["threshold"] != configured_threshold}
    distributions.attach(record, captured)
    record["record_sha256"] = _sha256(json.dumps(record, sort_keys=True,
                                                 ensure_ascii=False).encode("utf-8"))
    return validation, record


def warning_summary(record):
    """Every warning in the record as (where, code, message), in result order."""
    out = []
    for name, res in record["results"].items():
        parts = ([("model_a", "Model A"), ("model_b", "Model B"), ("diff", "B − A")]
                 if record["kind"] == "industrial" else [(None, None)])
        for key, label in parts:
            r = res[key] if key else res
            title = METRIC_LABELS.get(name, name) if key else RATE_LABELS.get(name, name)
            for w in r["warning_messages"]:
                out.append((f"{title} · {label}" if label else title, w["code"], w["message"]))
    return out
