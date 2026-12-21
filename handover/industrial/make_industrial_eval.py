"""Build the industrial evaluation files for the prototype handover (A2).

Writes, next to this script (or to --out):

- ``industrial_eval.csv``: the test units of SECOM with the true label and the
  predictions of two models, columns ``sample_id, y_true, pred_a, pred_b``
  (normal 0, defect 1).
- ``industrial_eval_synthetic_10k.csv``: 10,000 rows drawn with replacement
  from ``industrial_eval.csv``. **Synthetic, for the performance test only.**
- ``industrial_models.json``: data hashes, split, counts, cut-offs, model
  settings and package versions (for ``config.yaml``).

Steps
-----
1. Download SECOM from UCI (or read it from --data-dir) and check its SHA-256.
2. Labels ``-1`` (pass) -> 0, ``1`` (fail) -> 1.
3. Time split: the earlier 75% of units train, the last 25% test. Units with
   the same timestamp stay on one side, so every test unit is later than every
   training unit.
4. Preparation is fitted on the training part only: drop constant columns and
   columns more than 50% empty, fill gaps with the column median, standardise.
5. Model A: logistic regression. Model B: XGBoost. Both use balanced class
   weights, fixed settings and a fixed seed; neither is tuned.
6. Each model's cut-off is chosen on the training part only: the cut-off with
   the best F1 on 5-fold out-of-fold probabilities. The test set is never used
   for any choice.

Source and licence: McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI
Machine Learning Repository. https://doi.org/10.24432/C54305 (CC BY 4.0).
This script does not import infer_ci, so the data does not depend on the
library it is used to test.
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 20261206
SOURCE_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
SHA256 = {
    "secom.data": "20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c",
    "secom_labels.data": "126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03",
}
TEST_SHARE = 0.25
MAX_MISSING_SHARE = 0.5
N_FOLDS = 5
SYNTHETIC_ROWS = 10_000

LOGREG = dict(class_weight="balanced", C=1.0, max_iter=5000)
XGB = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.5, tree_method="hist", n_jobs=1, random_state=SEED)


class ColumnFilter(BaseEstimator, TransformerMixin):
    """Drop columns that are constant or more than ``max_missing`` empty (learned in fit)."""

    def __init__(self, max_missing=MAX_MISSING_SHARE):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        missing = np.isnan(X).mean(axis=0)
        spread = np.nanmax(np.where(np.isnan(X), -np.inf, X), axis=0) \
            - np.nanmin(np.where(np.isnan(X), np.inf, X), axis=0)
        self.keep_ = (missing <= self.max_missing) & (spread > 0)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


def read_files(data_dir):
    """Return {name: bytes} for the two SECOM files, from data_dir or from UCI."""
    if data_dir is not None:
        files = {name: (Path(data_dir) / name).read_bytes() for name in SHA256}
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        files = {name: archive.read(name) for name in SHA256}
    for name, content in files.items():
        digest = hashlib.sha256(content).hexdigest()
        if digest != SHA256[name]:
            raise ValueError(f"{name}: SHA-256 {digest} does not match {SHA256[name]}")
    return files


def load(files):
    X = pd.read_csv(io.BytesIO(files["secom.data"]), sep=" ", header=None)
    labels = pd.read_csv(io.BytesIO(files["secom_labels.data"]), sep=" ", header=None,
                         names=["label", "timestamp"])
    timestamp = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
    y = (labels["label"] == 1).astype(int).to_numpy()
    sample_id = np.array([f"SECOM-{i + 1:04d}" for i in range(len(y))])
    return X.to_numpy(dtype=float), y, timestamp.to_numpy(), sample_id


def time_split(timestamp):
    """Indices (train, test): the last TEST_SHARE of units by time, ties kept together."""
    order = np.argsort(timestamp, kind="stable")
    k = int(round(len(order) * (1 - TEST_SHARE)))
    while 0 < k < len(order) and timestamp[order[k]] == timestamp[order[k - 1]]:
        k += 1
    return order[:k], order[k:]


def best_f1_cutoff(y, proba):
    """Cut-off with the highest F1 for ``proba >= cutoff`` (midpoints of distinct values)."""
    values = np.unique(proba)
    cutoffs = (values[:-1] + values[1:]) / 2 if values.size > 1 else values
    best, best_f1 = float(cutoffs[0]), -1.0
    for c in cutoffs:
        pred = proba >= c
        tp = int((pred & (y == 1)).sum())
        denom = int(pred.sum()) + int((y == 1).sum())
        f1 = 2 * tp / denom if denom else 0.0
        if f1 > best_f1:
            best, best_f1 = float(c), f1
    return best, best_f1


def make_models(y_train):
    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "a": make_pipeline(ColumnFilter(), SimpleImputer(strategy="median"),
                           StandardScaler(), LogisticRegression(**LOGREG)),
        "b": make_pipeline(ColumnFilter(), SimpleImputer(strategy="median"),
                           XGBClassifier(**XGB, scale_pos_weight=ratio)),
    }, ratio


def write_csv(path, ids, y, pred_a, pred_b):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sample_id", "y_true", "pred_a", "pred_b"])
        for row in zip(ids, y, pred_a, pred_b):
            w.writerow([row[0], int(row[1]), int(row[2]), int(row[3])])


def main(out_dir: Path, data_dir=None) -> dict:
    X, y, timestamp, sample_id = load(read_files(data_dir))
    train, test = time_split(timestamp)
    assert timestamp[test].min() > timestamp[train].max(), "test must be later than train"

    models, ratio = make_models(y[train])
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    cutoffs, oof_f1, pred = {}, {}, {}
    for key, model in models.items():
        oof = cross_val_predict(model, X[train], y[train], cv=folds,
                                method="predict_proba")[:, 1]
        cutoffs[key], oof_f1[key] = best_f1_cutoff(y[train], oof)
        model.fit(X[train], y[train])
        pred[key] = (model.predict_proba(X[test])[:, 1] >= cutoffs[key]).astype(int)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "industrial_eval.csv", sample_id[test], y[test], pred["a"], pred["b"])

    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(test), SYNTHETIC_ROWS)
    syn_ids = [f"SYN-{i + 1:05d}" for i in range(SYNTHETIC_ROWS)]
    write_csv(out_dir / "industrial_eval_synthetic_10k.csv", syn_ids,
              y[test][pick], pred["a"][pick], pred["b"][pick])

    # Leakage check: no sensor row appears in both parts.
    train_rows = {X[i].tobytes() for i in train}
    shared_rows = sum(X[i].tobytes() in train_rows for i in test)
    assert shared_rows == 0, "identical rows in train and test"

    info = {
        "dataset": {
            "name": "SECOM",
            "source": SOURCE_URL,
            "citation": "McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine "
                        "Learning Repository. https://doi.org/10.24432/C54305",
            "license": "CC BY 4.0",
            "sha256": SHA256,
            "units": int(len(y)), "defects": int(y.sum()), "sensors": int(X.shape[1]),
            "labels": "-1 (pass) -> 0, 1 (fail) -> 1",
        },
        "split": {
            "method": "time: earlier units train, later units test",
            "test_share": TEST_SHARE,
            "train_units": int(len(train)), "train_defects": int(y[train].sum()),
            "test_units": int(len(test)), "test_defects": int(y[test].sum()),
            "train_last_timestamp": str(pd.Timestamp(timestamp[train].max())),
            "test_first_timestamp": str(pd.Timestamp(timestamp[test].min())),
            "rows_in_both_parts": shared_rows,
        },
        "preparation": {
            "fitted_on": "training part only",
            "drop_columns": f"constant, or more than {MAX_MISSING_SHARE:.0%} empty",
            "columns_kept": int(models["a"][0].keep_.sum()),
            "fill_missing": "median of the training part",
            "scale": "standardise (model A only)",
        },
        "models": {
            "a": {"name": "logistic regression", "settings": LOGREG,
                  "cutoff": cutoffs["a"], "train_oof_f1": oof_f1["a"]},
            "b": {"name": "XGBoost", "settings": {**XGB, "scale_pos_weight": ratio},
                  "cutoff": cutoffs["b"], "train_oof_f1": oof_f1["b"]},
            "cutoff_rule": f"best F1 on {N_FOLDS}-fold out-of-fold probabilities of the "
                           "training part; predict defect when probability >= cutoff",
        },
        "synthetic_10k": {
            "file": "industrial_eval_synthetic_10k.csv",
            "use": "performance test only; never report its results",
            "how": f"{SYNTHETIC_ROWS} rows drawn with replacement from industrial_eval.csv",
        },
        "seed": SEED,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "python": platform.python_version()},
    }
    with open(out_dir / "industrial_models.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="output folder (default: next to this script)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="folder with secom.data and secom_labels.data (default: download)")
    args = parser.parse_args()
    main(args.out, args.data_dir)
