# Synthetic face verification data (A4)

Made-up face comparison scores for building and testing the prototype's face screen. **No real images, embeddings, person IDs or results are used**, and the simulation is not fitted to any real or student data.

## Files

| File | Content |
|---|---|
| `face_pairs.csv` | 10,000 comparison pairs among 200 simulated persons (`P001`–`P200`): 2,000 genuine, 8,000 impostor |
| `face_threshold.json` | The decision threshold, how it was chosen, the simulation settings and the versions used |
| `make_face_pairs.py` | The generator. Re-creates both files byte for byte |

### `face_pairs.csv`

| Column | Meaning |
|---|---|
| `pair_id` | `F00001` … `F10000` |
| `person_a_key`, `person_b_key` | Simulated person keys. A genuine pair has the same key on both sides |
| `same_person` | `True` for a genuine pair, `False` for an impostor pair |
| `score` | Similarity, higher = more alike (between −1 and 1). Full float64 precision, not rounded |

### Threshold

A pair is a **match when `score >= threshold`**. The threshold (`0.5112017260659496`) was chosen on 100 **other** simulated persons (`C001`–`C100`, not in the CSV) so that the false match rate there is 0.1%. Choosing it on separate persons keeps the evaluation honest: a threshold tuned on the evaluation pairs would make FMR look better than it is.

## Use with infer-ci

```python
import json
import pandas as pd
from infer_ci import verification_rate_ci

pairs = pd.read_csv("face_pairs.csv", converters={"score": float})  # exact scores
threshold = json.load(open("face_threshold.json"))["threshold"]

fmr = verification_rate_ci(pairs, threshold=threshold, rate="FMR", seed=42)
fnmr = verification_rate_ci(pairs, threshold=threshold, rate="FNMR", seed=42)
fmr.to_dict()   # estimate, ci_lower, ci_upper, n_valid, n_pairs, n_errors, n_persons, ...
```

Show `n_persons`, `n_pairs` and `n_valid` next to every interval.

Read the scores exactly. A pair matches when `score >= threshold`, with no tolerance, so a score read 1e-16 too low can flip a pair. pandas 2's default parser is off in the last digit for most scores here; `converters={"score": float}` reads them exactly with any pandas version. Python `float()` and JavaScript `Number()` are exact.

## How the scores are simulated

Each person `i` has one difficulty effect `h_i ~ Normal(0, 1)` that applies to every pair the person appears in. A hard person gets lower genuine scores and higher impostor scores, as in real face data:

- genuine pair: `0.65 − 0.08·h_i + noise`
- impostor pair: `0.15 + 0.04·(h_i + h_j) + noise`
- `noise ~ Normal(0, 0.10)` per pair; scores clipped to [−1, 1]

Because pairs of the same person are related, intervals must resample persons, which `verification_rate_ci` does.

## Rebuild

```bash
python handover/face/make_face_pairs.py            # writes next to the script
python handover/face/make_face_pairs.py --out DIR  # or to another folder
```

`face_pairs.csv` is identical byte for byte with the same numpy version (recorded in `face_threshold.json`; numpy keeps random streams the same only within a version). `face_threshold.json` also records the numpy and Python versions, so its `versions` block changes with them; everything else in it stays the same. The test rebuilds both files and compares them on every run. The script does not import infer-ci, so the data does not depend on the library it tests.
