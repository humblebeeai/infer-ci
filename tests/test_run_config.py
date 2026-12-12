"""Tests for handover/config.yaml and its loader (INF-70, A7)."""

import copy
import importlib.util
import shutil
import warnings
from pathlib import Path

import pytest
import yaml

HANDOVER = Path(__file__).resolve().parents[1] / "handover"


def load_module():
    spec = importlib.util.spec_from_file_location("run_config", HANDOVER / "run_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = load_module()


def quiet_load(path):
    """load_config without version warnings (the tag's versions are not installed yet)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rc.ConfigVersionWarning)
        return rc.load_config(path)


@pytest.fixture()
def handover_copy(tmp_path):
    """A copy of the handover folder whose config.yaml a test can change."""
    dst = tmp_path / "handover"
    shutil.copytree(HANDOVER, dst, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return dst


def edit_config(folder, change):
    path = folder / "config.yaml"
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


# --- loading ------------------------------------------------------------------

def test_the_handover_config_loads():
    cfg = quiet_load(HANDOVER / "config.yaml")
    assert cfg["bootstrap"]["n_resamples"] == 9999 and cfg["bootstrap"]["seed"] == 42
    assert rc.bootstrap_kwargs(cfg) == {"n_resamples": 9999, "seed": 42,
                                        "confidence": 0.95, "min_valid_ratio": 0.9}


@pytest.mark.parametrize("change, message", [
    (lambda c: c["face"].pop("threshold"), r"face\.threshold: missing"),
    (lambda c: c.pop("display"), r"display: missing"),
    (lambda c: c["bootstrap"].update(n_resampels=10), r"bootstrap\.n_resampels: unknown field"),
    (lambda c: c.update(extra=1), r"extra: unknown field"),
    (lambda c: c["bootstrap"].update(seed="42"), r"bootstrap\.seed: expected int"),
    (lambda c: c["bootstrap"].update(n_resamples=True), r"bootstrap\.n_resamples: expected int"),
    (lambda c: c["bootstrap"].update(method="bca"), r"bootstrap\.method: 'bca' is not supported"),
    (lambda c: c["face"].update(resampling_unit="pair"), r"face\.resampling_unit"),
    (lambda c: c["industrial"].update(metrics=["auc"]), r"industrial\.metrics: unknown"),
    (lambda c: c["industrial"].update(metrics=[]), r"industrial\.metrics: expected a non-empty"),
    (lambda c: c["bootstrap"].update(confidence=1.5), r"confidence must be in"),
    (lambda c: c["display"].update(rounding="half_even"), r"display\.rounding"),
])
def test_bad_fields_fail_with_the_field_name(handover_copy, change, message):
    path = edit_config(handover_copy, change)
    with pytest.raises(rc.ConfigError, match=message):
        quiet_load(path)


def test_changed_data_file_fails(handover_copy):
    csv = handover_copy / "industrial" / "industrial_eval.csv"
    csv.write_text(csv.read_text().replace("SECOM-1176,0", "SECOM-1176,1", 1))
    with pytest.raises(rc.ConfigError, match=r"industrial\.data_file: SHA-256 .* does not match"):
        quiet_load(handover_copy / "config.yaml")


def test_missing_data_file_fails(handover_copy):
    (handover_copy / "face" / "face_pairs.csv").unlink()
    with pytest.raises(rc.ConfigError, match=r"face\.data_file: file not found"):
        quiet_load(handover_copy / "config.yaml")


def test_threshold_must_equal_the_threshold_file(handover_copy):
    path = edit_config(handover_copy, lambda c: c["face"].update(threshold=0.52))
    with pytest.raises(rc.ConfigError, match=r"face\.threshold: 0\.52 differs"):
        quiet_load(path)


def test_version_mismatch_warns_but_loads(handover_copy):
    path = edit_config(handover_copy, lambda c: c["versions"].update(numpy="0.0.1"))
    # Catch every warning: other versions may differ too, and a ConfigVersionWarning
    # that escapes the test crashes pytest-xdist (it cannot import run_config).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = rc.load_config(path)
    assert any(issubclass(w.category, rc.ConfigVersionWarning)
               and "versions.numpy: config says 0.0.1" in str(w.message) for w in caught)
    assert cfg["face"]["rates"] == ["FMR", "FNMR"]


# --- one industrial and one face calculation ---------------------------------

@pytest.fixture(scope="module")
def fast_cfg():
    cfg = copy.deepcopy(quiet_load(HANDOVER / "config.yaml"))
    cfg["bootstrap"]["n_resamples"] = 999  # keeps the test quick; same code path
    return cfg


def test_runs_one_industrial_calculation(fast_cfg):
    cfg = {**fast_cfg, "industrial": {**fast_cfg["industrial"], "metrics": ["f1"]}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = rc.run_industrial(cfg)
    f1 = out["f1"]
    assert set(f1) == {"metric", "pos_label", "difference", "model_a", "model_b", "diff"}
    assert f1["diff"]["seed"] == 42 and f1["diff"]["n_resamples"] == 999
    assert f1["model_a"]["n"] == 392 and f1["diff"]["ci_lower"] is not None


def test_runs_one_face_calculation(fast_cfg):
    cfg = {**fast_cfg, "face": {**fast_cfg["face"], "rates": ["FMR"]}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = rc.run_face(cfg)
    fmr = out["FMR"]
    assert fmr["threshold"] == cfg["face"]["threshold"]
    assert (fmr["n_pairs"], fmr["n_persons"]) == (8000, 200) and fmr["seed"] == 42



def test_evaluators_take_dataframes_and_match_the_file_runs(fast_cfg):
    """The app passes uploaded data as a DataFrame; results must equal the file run."""
    ind = {**fast_cfg, "industrial": {**fast_cfg["industrial"], "metrics": ["precision"]}}
    face = {**fast_cfg, "face": {**fast_cfg["face"], "rates": ["FNMR"]}}
    ind_df = rc.read_csv(HANDOVER / ind["industrial"]["data_file"])
    face_df = rc.read_csv(HANDOVER / face["face"]["data_file"], float_columns=["score"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert rc.evaluate_industrial(ind_df, ind) == rc.run_industrial(ind)
        assert rc.evaluate_face(face_df, face) == rc.run_face(face)

def exact_scores():
    import csv
    with open(HANDOVER / "face" / "face_pairs.csv", newline="") as f:
        return [float(row["score"]) for row in csv.DictReader(f)]


def test_scores_are_read_exactly():
    path = HANDOVER / "face" / "face_pairs.csv"
    assert rc.read_csv(path, float_columns=["score"])["score"].tolist() == exact_scores()


def test_run_face_passes_exact_scores(fast_cfg, monkeypatch):
    seen = []

    class Result:
        def to_dict(self):
            return {"estimate": None, "ci_lower": None, "ci_upper": None}

    def spy(df, **kwargs):
        seen.append(df["score"].tolist())
        return Result()

    monkeypatch.setattr(rc, "verification_rate_ci", spy)
    rc.run_face(fast_cfg)
    assert seen and all(scores == exact_scores() for scores in seen)


# --- display rounding ----------------------------------------------------------

@pytest.mark.parametrize("value, kind, text", [
    (0.1385, "metric", "0.139"),
    (0.1235, "metric", "0.124"),      # round() and toFixed() give 0.123
    (0.125, "metric", "0.125"),
    (-0.0925, "metric", "-0.093"),    # half away from zero; round() and toFixed() give -0.092
    (-0.0001, "metric", "0.000"),     # no "-0.000"
    (1.0, "metric", "1.000"),
    (0.000625, "rate", "0.06%"),
    (0.000625 / 2, "rate", "0.03%"),  # 0.03125% -> 0.03%
    (0.00005, "rate", "0.01%"),       # 0.005% -> 0.01% (half up)
    (0.1355, "rate", "13.55%"),
    (0.01005, "rate", "1.01%"),       # round() and toFixed() give 1.00%
    (0.00125, "rate", "0.13%"),       # round() gives 0.12%
    (0.0, "rate", "0.00%"),
    (None, "metric", "n/a"),
    (None, "rate", "n/a"),
])
def test_display_rounding(fast_cfg, value, kind, text):
    assert rc.format_value(value, fast_cfg, kind) == text
