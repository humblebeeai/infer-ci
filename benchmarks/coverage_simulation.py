"""Coverage of nominal 95% intervals for F1 and FMR (INF-86).

Usage:
    python benchmarks/coverage_simulation.py [--runs 1000] [--n-resamples 1999] [--out coverage_results]

For each pre-registered condition, the script draws ``--runs`` new samples from
a model whose true value is known, computes a 95% interval on each sample, and
reports how often the interval contains the true value (coverage), the mean
interval width, the share of runs with a null interval or a warning, and how
often the true value is below or above the interval.

The conditions were fixed before the first full run and posted on INF-86. Do
not change them after seeing results: add a new condition instead.

Everything is seeded: the same arguments give the same results.
"""

import argparse
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import infer_ci
from infer_ci.classification.grouped import bootstrap_binary_metrics
from infer_ci.verification.rates import verification_rate_ci

BASE_SEED = 86
CONFIDENCE = 0.95

# --- Pre-registered conditions (INF-86) --------------------------------------

# F1: 0/1 labels with fixed prevalence, sensitivity and specificity.
F1_PREVALENCE, F1_SENSITIVITY, F1_SPECIFICITY = 0.3, 0.8, 0.9
_PPV = F1_PREVALENCE * F1_SENSITIVITY / (
    F1_PREVALENCE * F1_SENSITIVITY + (1 - F1_PREVALENCE) * (1 - F1_SPECIFICITY))
TRUE_F1 = 2 * _PPV * F1_SENSITIVITY / (_PPV + F1_SENSITIVITY)

# FMR: each person has IMAGES images and a random effect u ~ N(0, TAU^2).
# An impostor pair of persons a and b scores MU_IMPOSTOR + u_a + u_b + e with
# e ~ N(0, SIGMA^2), so its score has standard deviation sqrt(2 TAU^2 + SIGMA^2).
# A genuine pair scores MU_GENUINE + e (it does not enter the FMR).
TAU, SIGMA, MU_IMPOSTOR, MU_GENUINE, IMAGES = 0.5, 1.0, 0.0, 3.0, 3
TRUE_FMR = 0.05
FMR_THRESHOLD = MU_IMPOSTOR + norm.ppf(1 - TRUE_FMR) * math.sqrt(2 * TAU ** 2 + SIGMA ** 2)


@dataclass(frozen=True)
class Condition:
    name: str
    metric: str       # "F1" or "FMR"
    size: int         # n rows for F1, n persons for FMR
    true_value: float


CONDITIONS = [
    Condition("F1, n = 50", "F1", 50, TRUE_F1),
    Condition("F1, n = 500", "F1", 500, TRUE_F1),
    Condition("FMR, 20 persons", "FMR", 20, TRUE_FMR),
    Condition("FMR, 100 persons", "FMR", 100, TRUE_FMR),
]


# --- Data generators ---------------------------------------------------------

def f1_sample(n: int, rng: np.random.Generator):
    """0/1 labels and predictions with the pre-registered rates."""
    y_true = (rng.random(n) < F1_PREVALENCE).astype(int)
    draw = rng.random(n)
    y_pred = np.where(y_true == 1, draw < F1_SENSITIVITY, draw >= F1_SPECIFICITY).astype(int)
    return y_true, y_pred


def fmr_sample(n_persons: int, rng: np.random.Generator) -> pd.DataFrame:
    """All pairs of IMAGES images per person, with person random effects."""
    effect = rng.normal(0.0, TAU, n_persons)
    person = np.repeat(np.arange(n_persons), IMAGES)
    i, j = np.triu_indices(len(person), k=1)
    a, b = person[i], person[j]
    same = a == b
    mean = np.where(same, MU_GENUINE, MU_IMPOSTOR + effect[a] + effect[b])
    score = mean + rng.normal(0.0, SIGMA, len(a))
    return pd.DataFrame({"person_a_key": a, "person_b_key": b, "score": score, "same_person": same})


# --- One run -----------------------------------------------------------------

def _finite(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def run_once(condition: Condition, run: int, cond_index: int, n_resamples: int) -> dict:
    """Draw one sample, compute its interval and compare it with the true value."""
    data_rng = np.random.default_rng([BASE_SEED, cond_index, run])
    boot_seed = int(np.random.default_rng([BASE_SEED, cond_index, run, 1]).integers(2 ** 32))

    if condition.metric == "F1":
        y_true, y_pred = f1_sample(condition.size, data_rng)
        result = bootstrap_binary_metrics(y_true, y_pred, metrics=("f1",), n_resamples=n_resamples,
                                          confidence=CONFIDENCE, seed=boot_seed)["f1"]
        estimate, lower, upper = result.estimate, result.ci_lower, result.ci_upper
        warnings = [] if result.n_valid == n_resamples else ["SOME_INVALID_RESAMPLES"]
    else:
        pairs = fmr_sample(condition.size, data_rng)
        result = verification_rate_ci(pairs, FMR_THRESHOLD, rate="FMR", n_resamples=n_resamples,
                                      seed=boot_seed, confidence=CONFIDENCE)
        estimate, lower, upper = result.estimate, result.ci_lower, result.ci_upper
        warnings = list(result.warnings)

    is_null = not (_finite(lower) and _finite(upper))
    covered = (not is_null) and lower <= condition.true_value <= upper
    return {
        "condition": condition.name, "run": run, "boot_seed": boot_seed,
        "estimate": estimate, "lower": lower, "upper": upper,
        "covered": covered, "null": is_null,
        "true_below": (not is_null) and condition.true_value < lower,
        "true_above": (not is_null) and condition.true_value > upper,
        "width": None if is_null else upper - lower,
        "warnings": ";".join(warnings),
    }


# --- Summary -----------------------------------------------------------------

def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in CONDITIONS:
        r = runs[runs["condition"] == condition.name]
        n = len(r)
        coverage = r["covered"].mean()
        rows.append({
            "condition": condition.name,
            "true value": round(condition.true_value, 4),
            "runs": n,
            "coverage": coverage,
            "MC SE": math.sqrt(coverage * (1 - coverage) / n),
            "mean width": r["width"].dropna().mean(),
            "null share": r["null"].mean(),
            "warning share": (r["warnings"] != "").mean(),
            "true below interval": int(r["true_below"].sum()),
            "true above interval": int(r["true_above"].sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1000, help="new samples per condition")
    parser.add_argument("--n-resamples", type=int, default=1999, help="bootstrap resamples per interval")
    parser.add_argument("--out", type=Path, default=Path("coverage_results"),
                        help="folder for runs.csv, summary.csv and info.json")
    args = parser.parse_args()

    start = time.perf_counter()
    records = []
    for cond_index, condition in enumerate(CONDITIONS):
        t = time.perf_counter()
        records += [run_once(condition, run, cond_index, args.n_resamples) for run in range(args.runs)]
        print(f"{condition.name}: {args.runs} runs in {time.perf_counter() - t:.1f} s", flush=True)
    runs = pd.DataFrame(records)
    summary = summarize(runs)

    args.out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    info = {
        "runs": args.runs, "n_resamples": args.n_resamples, "confidence": CONFIDENCE,
        "base_seed": BASE_SEED, "true_f1": TRUE_F1, "fmr_threshold": FMR_THRESHOLD,
        "infer_ci": infer_ci.__version__, "numpy": np.__version__, "python": platform.python_version(),
        "seconds": round(time.perf_counter() - start, 1),
    }
    (args.out / "info.json").write_text(json.dumps(info, indent=2))

    print()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {args.out}/ in {info['seconds']} s")


if __name__ == "__main__":
    main()
