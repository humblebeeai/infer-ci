"""Checks for the industrial handover data (INF-85, A2)."""

import hashlib
import importlib.util
import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

from infer_ci import compare_models

DIR = Path(__file__).resolve().parents[1] / "handover" / "industrial"
FILES = ("industrial_eval.csv", "industrial_eval_synthetic_10k.csv", "industrial_models.json")
COLUMNS = ["sample_id", "y_true", "pred_a", "pred_b"]


@pytest.fixture(scope="module")
def real():
    return pd.read_csv(DIR / "industrial_eval.csv")


@pytest.fixture(scope="module")
def synthetic():
    return pd.read_csv(DIR / "industrial_eval_synthetic_10k.csv")


@pytest.fixture(scope="module")
def info():
    return json.loads((DIR / "industrial_models.json").read_text())


def test_real_file_shape_and_labels(real, info):
    assert list(real.columns) == COLUMNS
    assert len(real) == info["split"]["test_units"] == 392
    assert real["y_true"].sum() == info["split"]["test_defects"] == 24
    assert real["sample_id"].is_unique and real["sample_id"].str.match(r"^SECOM-\d{4}$").all()
    for col in ("y_true", "pred_a", "pred_b"):
        assert set(real[col].unique()) <= {0, 1}


def test_synthetic_file_is_labelled_and_drawn_from_the_real_rows(real, synthetic):
    assert list(synthetic.columns) == COLUMNS and len(synthetic) == 10_000
    assert synthetic["sample_id"].str.match(r"^SYN-\d{5}$").all()
    real_rows = set(map(tuple, real[["y_true", "pred_a", "pred_b"]].to_numpy()))
    assert set(map(tuple, synthetic[["y_true", "pred_a", "pred_b"]].to_numpy())) <= real_rows


def test_split_is_by_time_without_leakage(info):
    split = info["split"]
    assert split["test_first_timestamp"] > split["train_last_timestamp"]
    assert split["rows_in_both_parts"] == 0
    assert split["train_units"] + split["test_units"] == info["dataset"]["units"] == 1567
    assert info["preparation"]["fitted_on"] == "training part only"


def test_compare_models_runs_without_warnings(real):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for metric in ("accuracy", "precision", "recall", "f1"):
            r = compare_models(real["y_true"], real["pred_a"], real["pred_b"],
                               metric=metric, n_resamples=999, seed=42)
            assert r.diff.ci_lower is not None


@pytest.mark.slow
def test_script_rebuilds_the_files_byte_for_byte(tmp_path, info):
    """Downloads SECOM from UCI (about 2 MB). Needs the package versions in the JSON."""
    import numpy, sklearn, xgboost
    used = info["versions"]
    if (numpy.__version__, sklearn.__version__, xgboost.__version__) != \
            (used["numpy"], used["scikit-learn"], used["xgboost"]):
        pytest.skip("package versions differ from the ones the files were made with")
    spec = importlib.util.spec_from_file_location("make_industrial_eval",
                                                  DIR / "make_industrial_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(tmp_path)
    for name in FILES:
        if name.endswith(".json"):
            built = json.loads((tmp_path / name).read_text())
            built["versions"]["python"] = used["python"]
            assert built == info
        else:
            assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == \
                hashlib.sha256((DIR / name).read_bytes()).hexdigest()
