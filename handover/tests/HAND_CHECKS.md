# Hand checks for the acceptance cases (A8)

Point estimates, `null` values and warning codes of every small case, worked out on paper. Intervals come from 9,999 resamples and are not worked by hand. `tests/handover/test_acceptance.py` checks that `expected/*.json` holds exactly these values.

Threshold T = 0.5112017260659496 (from `../config.yaml`). A pair is a match when score ≥ T. Defect = 1.

Formulas: accuracy = (TP + TN) / all, precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2·TP / (2·TP + FP + FN), B − A = B's value minus A's. FMR = impostor pairs with score ≥ T / impostor pairs; FNMR = genuine pairs with score < T / genuine pairs. **null** = undefined, never 0.

## I2. Hand-checked table

The 6 rows of `tests/reference/HAND_CHECKS.md` H1.

| Metric | A | B | B − A |
|---|---|---|---|
| accuracy | 2/3 | 2/3 | 0 |
| precision | 2/3 | 3/5 | −1/15 |
| recall | 2/3 | 1 | 1/3 |
| F1 | 2/3 | 3/4 | 1/12 |

No warnings.

## I3. Zero denominator

y_true 1, 1, 1, 0, 0, 0, 0, 0, 0, 0 · pred_a 1, 1, 0, 1, 0, 0, 0, 0, 0, 0 · pred_b all 0.

A: TP 2, FN 1, FP 1, TN 6. B: TP 0, FN 3, FP 0, TN 7.

| Metric | A | B | B − A | Warnings on B and B − A |
|---|---|---|---|---|
| accuracy | 8/10 | 7/10 | −1/10 | none |
| precision | 2/3 | **null** (0/0) | **null** | `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES` |
| recall | 2/3 | **0** (0/3) | −2/3 | none |
| F1 | 2/3 | 0 (0/3) | −2/3 | none |

B's precision is undefined because B predicts no defects; B's recall is a real 0 because B misses all 3. Every resample of B's precision is undefined too, so its bounds are null with `LOW_VALID_RESAMPLES`.

## I4. Single class

y_true all 0 (10 rows) · pred_a 1 on row 2 only · pred_b 1 on rows 3 and 4.

A: FP 1, TN 9. B: FP 2, TN 8. No TP or FN anywhere.

| Metric | A | B | B − A | Warnings (A, B and B − A) |
|---|---|---|---|---|
| accuracy | 9/10 | 8/10 | −1/10 | `SINGLE_CLASS` |
| precision | 0 (0/1) | 0 (0/2) | 0 | `SINGLE_CLASS`, `LOW_VALID_RESAMPLES` |
| recall | **null** (0/0) | **null** | **null** | `SINGLE_CLASS`, `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES` |
| F1 | 0 (0/1) | 0 (0/2) | 0 | `SINGLE_CLASS`, `LOW_VALID_RESAMPLES` |

Precision and F1 are defined only in resamples that draw a predicted defect: for A (row 2) 1 − 0.9¹⁰ ≈ 65%, for B (rows 3 or 4) 1 − 0.8¹⁰ ≈ 89.3%, just under the 90% cut-off (8,948 of 9,999 resamples, 89.5%). Both are below 90%, so all their bounds are null; B − A needs both, so it is null too.

## I5. Too few valid resamples

30 rows, one defect (row 1) · pred_a 1 on row 1 · pred_b 1 on rows 1 and 6.

A: TP 1, TN 29. B: TP 1, FP 1, TN 28.

| Metric | A | B | B − A | Warnings |
|---|---|---|---|---|
| accuracy | 1 | 29/30 | −1/30 | none |
| precision | 1 | 1/2 | −1/2 | `LOW_VALID_RESAMPLES` |
| recall | 1 | 1 | 0 | `LOW_VALID_RESAMPLES` |
| F1 | 1 | 2/3 | −1/3 | `LOW_VALID_RESAMPLES` |

A resample draws the defect row with probability 1 − (29/30)³⁰ ≈ 64%, below 90%: the estimates stay, the bounds are null. That applies to A's precision, recall and F1, B's recall and every B − A. B's precision and F1 are defined whenever row 1 or 6 is drawn, 1 − (28/30)³⁰ ≈ 87%, also below 90%, so their bounds are null as well.

## F2. Score exactly at the threshold

Persons A, B, C, D. T⁻ = 0.5112017260659495, the next float below T.

- Impostor pairs: A–B **T** (match: error), C–D **T⁻** (no match), A–C, A–D, B–C, B–D 0.1. **FMR = 1/6**; 6 pairs, 1 error, 4 persons.
- Genuine pairs: A–A **T** (match: correct), C–C **T⁻** (no match: error), B–B, D–D 0.9. **FNMR = 1/4**; 4 pairs, 1 error, 4 persons.
- No warnings. Reading T or T⁻ one digit off would change both rates, so scores must be read exactly.

## F3. Single person

- Genuine pairs: A–A 0.9, A–A 0.3. **FNMR = 1/2**, 1 person: `SINGLE_PERSON`; bounds, `n_resamples` and `n_valid` null.
- Impostor pairs among A, B, C, D: A–C 0.7 and B–D 0.6 are errors, A–B 0.2, A–D 0.1, B–C 0.3, C–D 0.2 are not. **FMR = 2/6 = 1/3**; 4 persons, no warnings.

## F4. Persons on both sides

The pairs of `tests/reference/HAND_CHECKS.md` H7 (H4 plus D–D 0.2 and E–F 0.7). Every score is on the same side of T as of 0.5, so H7's working holds.

- **FMR = 3/4**: 4 impostor pairs, 3 errors, 5 persons (A, B, C, E, F; D is not one). Only resamples that draw both persons of an impostor pair are defined (83%), so the bounds are null with `LOW_VALID_RESAMPLES`.
- **FNMR = 2/4**: 4 genuine pairs, 2 errors, 4 persons (A, B, C, D). No warnings.

## F5. Zero errors

Persons A, B, C, D: every impostor pair 0.1, every genuine pair 0.9.

- **FMR = 0/6**, interval [0, 0], `ZERO_ERRORS`. **FNMR = 0/4**, interval [0, 0], `ZERO_ERRORS`.

## F6. All errors

Persons A, B, C, D: every impostor pair 0.9, every genuine pair 0.1.

- **FMR = 6/6 = 1**, interval [1, 1], `ALL_ERRORS`. **FNMR = 4/4 = 1**, interval [1, 1], `ALL_ERRORS`.

## F7. No eligible pairs

Genuine pairs only: A–A 0.8, B–B 0.4, C–C 0.7.

- **FMR = null**: no impostor pairs, so 0 pairs, 0 errors, **0 persons**, and every resample is undefined: `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES`.
- **FNMR = 1/3**: B–B is the error; 3 pairs, 3 persons, no warnings.
