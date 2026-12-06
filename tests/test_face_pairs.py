"""Checks for the synthetic face handover data (INF-69, A4)."""

import hashlib
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from infer_ci import verification_rate_ci

FACE_DIR = Path(__file__).resolve().parents[1] / "handover" / "face"
FILES = ("face_pairs.csv", "face_threshold.json")


def load_generator():
    spec = importlib.util.spec_from_file_location("make_face_pairs",
                                                  FACE_DIR / "make_face_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def pairs():
    return pd.read_csv(FACE_DIR / "face_pairs.csv")


@pytest.fixture(scope="module")
def info():
    return json.loads((FACE_DIR / "face_threshold.json").read_text())


def test_generator_is_deterministic(tmp_path):
    gen = load_generator()
    gen.main(tmp_path / "one")
    gen.main(tmp_path / "two")
    for name in FILES:
        assert sha256(tmp_path / "one" / name) == sha256(tmp_path / "two" / name)


def test_committed_files_are_rebuilt_byte_for_byte(tmp_path, info):
    if np.__version__ != info["versions"]["numpy"]:
        pytest.skip(f"files were made with numpy {info['versions']['numpy']}; "
                    f"random streams can differ in numpy {np.__version__}")
    load_generator().main(tmp_path)
    for name in FILES:
        if name == "face_threshold.json":
            # The Python version is recorded but does not change the data.
            built = json.loads((tmp_path / name).read_text())
            built["versions"]["python"] = info["versions"]["python"]
            assert built == info
        else:
            assert sha256(tmp_path / name) == sha256(FACE_DIR / name)


def test_columns_and_counts(pairs):
    assert list(pairs.columns) == ["pair_id", "person_a_key", "person_b_key",
                                   "same_person", "score"]
    assert len(pairs) == 10_000 and pairs["pair_id"].is_unique
    assert pairs["same_person"].dtype == bool and pairs["score"].dtype == np.float64
    assert pairs["same_person"].sum() == 2_000
    persons = pd.concat([pairs["person_a_key"], pairs["person_b_key"]]).unique()
    assert len(persons) == 200 and all(p.startswith("P") for p in persons)
    assert pairs["score"].between(-1, 1).all()


def test_same_person_matches_the_keys(pairs):
    same_keys = pairs["person_a_key"] == pairs["person_b_key"]
    assert (pairs["same_person"] == same_keys).all()


def test_threshold_was_chosen_on_other_persons(info):
    assert info["chosen_on"]["keys"].startswith("C001")
    assert info["chosen_on"]["fmr"] == info["chosen_on"]["target_fmr"] == 0.001
    assert info["simulation"]["fitted_to_real_data"] is False


def test_library_runs_on_the_data_without_warnings(pairs, info):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fmr = verification_rate_ci(pairs, threshold=info["threshold"], rate="FMR",
                                   n_resamples=999, seed=42)
        fnmr = verification_rate_ci(pairs, threshold=info["threshold"], rate="FNMR",
                                    n_resamples=999, seed=42)
    assert fmr.to_dict()["n_persons"] == 200 and fmr.to_dict()["n_pairs"] == 8_000
    assert fnmr.to_dict()["n_pairs"] == 2_000
    # Threshold set for FMR 0.1% on other persons: evaluation FMR is close, not equal.
    assert 0 < fmr.estimate < 0.005
    assert fmr.ci_upper is not None and fnmr.ci_lower is not None
