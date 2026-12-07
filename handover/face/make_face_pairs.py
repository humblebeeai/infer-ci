"""Generate the synthetic face verification data for the prototype handover (A4).

Writes, next to this script (or to --out):

- ``face_pairs.csv``: 10,000 comparison pairs among 200 simulated persons,
  with columns ``pair_id, person_a_key, person_b_key, same_person, score``.
- ``face_threshold.json``: the decision threshold, chosen on 100 *other*
  simulated persons so that FMR = 0.1% there, plus the settings and versions.

The data is synthetic. The settings below are round values for a
cosine-similarity face model, chosen in advance. They are **not** fitted to
any real or student data. No real images, embeddings or person IDs are used.

Model
-----
Each person ``i`` has one difficulty effect ``h_i ~ Normal(0, 1)`` that applies
to every pair the person appears in, so a hard person makes both kinds of error:

- genuine pair (i, i):   score = 0.65 - 0.08 * h_i           + noise
- impostor pair (i, j):  score = 0.15 + 0.04 * (h_i + h_j)   + noise
- noise ~ Normal(0, 0.10) per pair; scores are clipped to [-1, 1].

Higher score = more similar. A pair is a match when ``score >= threshold``.

Rebuild
-------
``python handover/face/make_face_pairs.py`` re-creates ``face_pairs.csv`` byte
for byte with the same numpy version (numpy guarantees identical random streams
only within a version, NEP 19). ``face_threshold.json`` is the same too, except
its ``versions`` block, which records the numpy and Python versions used.
This script does not import infer_ci, so the data does not depend on the
library it is used to test.
"""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

SEED = 20261206

GENUINE_MEAN, GENUINE_PERSON_EFFECT = 0.65, 0.08
IMPOSTOR_MEAN, IMPOSTOR_PERSON_EFFECT = 0.15, 0.04
NOISE_SD = 0.10

EVAL_PERSONS, CALIB_PERSONS = 200, 100
GENUINE_PER_PERSON = 10          # 200 x 10 = 2,000 genuine pairs
EVAL_IMPOSTOR_PAIRS = 8_000      # total 10,000 pairs
CALIB_IMPOSTOR_PAIRS = 8_000
TARGET_FMR = 0.001

COLUMNS = ["pair_id", "person_a_key", "person_b_key", "same_person", "score"]


def simulate(rng, n_persons, genuine_per_person, n_impostor):
    """Return (a, b, same, score) arrays; a and b are person indices."""
    h = rng.standard_normal(n_persons)

    g = np.repeat(np.arange(n_persons), genuine_per_person)
    g_score = GENUINE_MEAN - GENUINE_PERSON_EFFECT * h[g] + rng.normal(0, NOISE_SD, g.size)

    ia = rng.integers(0, n_persons, n_impostor)
    ib = (ia + rng.integers(1, n_persons, n_impostor)) % n_persons  # always a different person
    i_score = (IMPOSTOR_MEAN + IMPOSTOR_PERSON_EFFECT * (h[ia] + h[ib])
               + rng.normal(0, NOISE_SD, n_impostor))

    a = np.concatenate([g, ia])
    b = np.concatenate([g, ib])
    same = np.concatenate([np.ones(g.size, bool), np.zeros(n_impostor, bool)])
    score = np.clip(np.concatenate([g_score, i_score]), -1.0, 1.0)
    order = rng.permutation(a.size)
    return a[order], b[order], same[order], score[order]


def threshold_for_fmr(impostor_scores, target_fmr):
    """Threshold with exactly floor(target * n) impostor scores at or above it.

    The midpoint between the k-th and (k+1)-th largest impostor score, so the
    calibration FMR equals the target (up to rounding of target * n).
    """
    s = np.sort(impostor_scores)[::-1]
    k = int(np.floor(target_fmr * s.size))
    return float((s[k - 1] + s[k]) / 2) if k > 0 else float(np.nextafter(s[0], np.inf))


def write_pairs(path, a, b, same, score, prefix):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for k in range(a.size):
            # repr gives the shortest text that reads back as the same float64.
            w.writerow([f"F{k + 1:05d}", f"{prefix}{a[k] + 1:03d}", f"{prefix}{b[k] + 1:03d}",
                        "True" if same[k] else "False", repr(float(score[k]))])


def main(out_dir: Path) -> None:
    calib_seq, eval_seq = np.random.SeedSequence(SEED).spawn(2)

    # 1. Threshold, on calibration persons C001-C100 only.
    ca, cb, csame, cscore = simulate(np.random.default_rng(calib_seq), CALIB_PERSONS,
                                     GENUINE_PER_PERSON, CALIB_IMPOSTOR_PAIRS)
    threshold = threshold_for_fmr(cscore[~csame], TARGET_FMR)

    # 2. Evaluation pairs, persons P001-P200 (no overlap with calibration).
    a, b, same, score = simulate(np.random.default_rng(eval_seq), EVAL_PERSONS,
                                 GENUINE_PER_PERSON, EVAL_IMPOSTOR_PAIRS)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_pairs(out_dir / "face_pairs.csv", a, b, same, score, "P")

    info = {
        "threshold": threshold,
        "rule": "match when score >= threshold; higher score = more similar",
        "chosen_on": {
            "persons": CALIB_PERSONS,
            "keys": "C001-C100 (not in face_pairs.csv)",
            "impostor_pairs": int((~csame).sum()),
            "genuine_pairs": int(csame.sum()),
            "target_fmr": TARGET_FMR,
            "fmr": float(np.mean(cscore[~csame] >= threshold)),
            "fnmr": float(np.mean(cscore[csame] < threshold)),
        },
        "face_pairs_csv": {
            "persons": EVAL_PERSONS,
            "pairs": int(a.size),
            "genuine_pairs": int(same.sum()),
            "impostor_pairs": int((~same).sum()),
        },
        "simulation": {
            "seed": SEED,
            "genuine_score": f"{GENUINE_MEAN} - {GENUINE_PERSON_EFFECT} * h_i + noise",
            "impostor_score": f"{IMPOSTOR_MEAN} + {IMPOSTOR_PERSON_EFFECT} * (h_i + h_j) + noise",
            "person_effect": "h_i ~ Normal(0, 1), one per person",
            "noise": f"Normal(0, {NOISE_SD}) per pair",
            "clip": [-1.0, 1.0],
            "fitted_to_real_data": False,
        },
        "versions": {"numpy": np.__version__, "python": platform.python_version()},
    }
    with open(out_dir / "face_threshold.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="output folder (default: next to this script)")
    main(parser.parse_args().out)
