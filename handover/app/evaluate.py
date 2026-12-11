"""Run one evaluation and build the result record that feeds the screen and the report.

The record is plain JSON data:

- ``input``: file name, SHA-256, row counts and every rejected row with its reason;
- ``settings``: everything needed to repeat the run (bootstrap, positive class or
  threshold, resampling unit, display rule) and the SHA-256 of ``config.yaml``;
- ``models`` / ``threshold_source``: what was compared or which threshold was used;
- ``versions``: infer-ci, numpy, scipy, pandas, Python and the machine;
- ``results``: ``to_dict()`` of every infer-ci result, unchanged, plus ``display``
  (the text shown on both outputs) and ``warning_messages`` in Korean.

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
from validate import validate  # noqa: E402

RECORD_VERSION = 1

# Korean text for every infer-ci warning code (from infer_ci.WARNING_MESSAGES).
WARNING_MESSAGES_KO = {
    "ZERO_DENOMINATOR": "분모가 0이라 이 데이터에서는 지표가 정의되지 않습니다"
                        "(예: 결함 예측이 하나도 없을 때의 정밀도). 0이 아니라 산출 불가로 표시합니다.",
    "LOW_VALID_RESAMPLES": "값이 정의된 재표본이 너무 적어 신뢰구간을 제시하지 않습니다.",
    "ZERO_ERRORS": "오류가 한 건도 관찰되지 않았습니다. [0, 0] 구간이 오류가 불가능하다는 뜻은 아닙니다.",
    "ALL_ERRORS": "모든 시도가 오류였습니다. [1, 1] 구간이 오류가 확실하다는 뜻은 아니며, "
                  "오류율 100%는 보통 임계값이나 라벨이 잘못되었음을 뜻합니다.",
    "SINGLE_PERSON": "사용된 데이터에 사람(그룹)이 한 명뿐이라 사람 단위 신뢰구간을 계산할 수 없습니다.",
    "SINGLE_CLASS": "정답 라벨에 한 클래스만 있어, 다른 클래스가 필요한 지표는 정의되지 않습니다. "
                    "양성 클래스(1)가 라벨과 맞는지 확인하세요.",
}

METRIC_LABELS = {"accuracy": "정확도 (Accuracy)", "precision": "정밀도 (Precision)",
                 "recall": "재현율 (Recall)", "f1": "F1"}
RATE_LABELS = {"FMR": "오수락률 FMR (다른 사람을 같은 사람으로 판정)",
               "FNMR": "오거부율 FNMR (같은 사람을 다른 사람으로 판정)"}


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
    number = Decimal(repr(float(value)))
    rounded = number.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    text = f"{abs(rounded):f}"
    negative = number < 0 and (rounded != 0 or display.get("keep_negative_sign", True))
    return ("-" if negative else "") + text


def _add_display(result, display):
    result["display"] = {k: format_number(result[k], display)
                         for k in ("estimate", "ci_lower", "ci_upper")}
    # to_dict() gives {"code", "message"} entries; add the Korean text beside them
    result["warning_messages"] = [
        {"code": w["code"], "message": WARNING_MESSAGES_KO.get(w["code"], w["message"])}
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


def _row_errors(validation):
    return [{"line": e.line, "column": e.column, "code": e.code, "message": e.message}
            for e in validation.row_errors]


def evaluate(content: bytes, kind: str, file_name: str, cfg, settings):
    """Check ``content`` and, if usable, run the evaluation.

    Returns ``(validation, record)``; ``record`` is None when the whole file is
    rejected (``validation.file_error`` says why).
    """
    validation = validate(content, kind)
    if not validation.ok:
        return validation, None
    display = settings["display"]
    with warnings.catch_warnings():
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
                                      "threshold_sha256": sec["threshold_sha256"]}
    record["record_sha256"] = _sha256(json.dumps(record, sort_keys=True,
                                                 ensure_ascii=False).encode("utf-8"))
    return validation, record


def warning_summary(record):
    """Every warning in the record as (where, code, Korean message), in result order."""
    out = []
    for name, res in record["results"].items():
        parts = ([("model_a", "모델 A"), ("model_b", "모델 B"), ("diff", "B − A")]
                 if record["kind"] == "industrial" else [(None, None)])
        for key, label in parts:
            r = res[key] if key else res
            title = METRIC_LABELS.get(name, name) if key else RATE_LABELS.get(name, name)
            for w in r["warning_messages"]:
                out.append((f"{title} · {label}" if label else title, w["code"], w["message"]))
    return out
