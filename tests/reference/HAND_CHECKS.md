# Hand-checked cases (INF-63)

Each case is small enough to work out on paper. The working is written here; `tests/package/test_reference.py` checks the same numbers against the reference (`reference.py`) and the library. Undefined values are written as **undefined** (`null` in the library's JSON, never 0).

Formulas (defect / same person = positive):

- accuracy = (TP + TN) / all, precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2·TP / (2·TP + FP + FN)
- FMR = impostor pairs with score ≥ threshold / impostor pairs; FNMR = genuine pairs with score < threshold / genuine pairs
- Person drawn m times: a genuine pair weighs m_a, an impostor pair m_a × m_b.

---

## H1. `compare_models` on the full sample

| Row | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| y_true | 1 | 1 | 1 | 0 | 0 | 0 |
| pred_a | 1 | 1 | 0 | 1 | 0 | 0 |
| pred_b | 1 | 1 | 1 | 1 | 1 | 0 |

**A:** rows 0, 1 are TP; row 2 is FN; row 3 is FP; rows 4, 5 are TN. TP 2, FP 1, FN 1, TN 2.

**B:** rows 0, 1, 2 are TP; rows 3, 4 are FP; row 5 is TN. TP 3, FP 2, FN 0, TN 1.

| Metric | A | B | B − A |
|---|---|---|---|
| accuracy | 4/6 = 2/3 | 4/6 = 2/3 | 0 |
| precision | 2/3 | 3/5 | 3/5 − 2/3 = −1/15 |
| recall | 2/3 | 3/3 = 1 | 1/3 |
| F1 | 4/6 = 2/3 | 6/8 = 3/4 | 3/4 − 2/3 = 1/12 |

A negative difference (precision) stays negative.

## H2. One paired resample

Same table as H1. The resample draws rows **0, 0, 2, 3, 5, 5**. Both models are scored on these same rows.

| Drawn row | 0 | 0 | 2 | 3 | 5 | 5 |
|---|---|---|---|---|---|---|
| y_true | 1 | 1 | 1 | 0 | 0 | 0 |
| pred_a | 1 | 1 | 0 | 1 | 0 | 0 |
| pred_b | 1 | 1 | 1 | 1 | 0 | 0 |

**A:** TP 2, FN 1, FP 1, TN 2. **B:** TP 3, FP 1, FN 0, TN 2.

| Metric | A | B | B − A |
|---|---|---|---|
| accuracy | 4/6 = 2/3 | 5/6 | 1/6 |
| precision | 2/3 | 3/4 | 1/12 |
| recall | 2/3 | 1 | 1/3 |
| F1 | 4/6 = 2/3 | 6/7 | 6/7 − 2/3 = 4/21 |

## H3. A resample where one model is undefined

Same table as H1. The resample draws rows **2, 2, 4, 4, 5, 5**: y_true 1, 1, 0, 0, 0, 0.

- A predicts 0 on all six rows, so TP + FP = 0: **A precision is undefined**.
- B predicts 1, 1, 1, 1, 0, 0: TP 2, FP 2, so B precision = 2/4 = 1/2.
- **B − A is undefined.** This resample does not count for the difference's interval (`n_valid` of the difference excludes it), but it does count for B's own interval.

## H4. Impostor pairs in both directions, person weights

Threshold 0.5. Persons A, B, C (sorted, so units 0, 1, 2).

| Pair | person_a_key | person_b_key | same_person | score |
|---|---|---|---|---|
| 1 | A | B | False | 0.6 |
| 2 | B | A | False | 0.3 |
| 3 | A | C | False | 0.9 |
| 4 | A | A | True | 0.8 |
| 5 | B | B | True | 0.4 |
| 6 | C | C | True | 0.7 |

**Full sample** (everyone once):

- FMR: impostor pairs 1, 2, 3; errors (score ≥ 0.5) are pairs 1 and 3. **FMR = 2/3.**
- FNMR: genuine pairs 4, 5, 6; error (score < 0.5) is pair 5. **FNMR = 1/3.**

**Resample drawing units 0, 0, 1**, so A twice, B once, C never (m_A = 2, m_B = 1, m_C = 0):

| Pair | FMR weight | Error? | FNMR weight | Error? |
|---|---|---|---|---|
| 1 A–B | 2 × 1 = 2 | yes | | |
| 2 B–A | 1 × 2 = 2 | no | | |
| 3 A–C | 2 × 0 = 0 | (yes, weight 0) | | |
| 4 A–A | | | 2 | no |
| 5 B–B | | | 1 | yes |
| 6 C–C | | | 0 | no |

- **FMR = 2 / (2 + 2 + 0) = 1/2.** A–B and B–A get the same weight: the order inside a pair does not matter.
- **FNMR = 1 / (2 + 1 + 0) = 1/3.**

## H5. Score exactly at the threshold

Threshold 0.5. Persons A, B.

| Pair | person_a_key | person_b_key | same_person | score |
|---|---|---|---|---|
| 1 | A | B | False | 0.5 |
| 2 | B | A | False | 0.1 |
| 3 | A | A | True | 0.5 |
| 4 | B | B | True | 0.9 |

- Pair 1 scores exactly 0.5, so it is a **match** (score ≥ threshold). For an impostor pair that is an error: **FMR = 1/2**.
- Pair 3 scores exactly 0.5, so it is a **match**, which is correct for a genuine pair. No genuine pair is below 0.5: **FNMR = 0**.
- FNMR in every resample: each resample draws two persons; at least one of A or B is drawn, and each has a genuine pair, so FNMR is defined and has 0 errors. The interval is **[0, 0]** with `ZERO_ERRORS`.

## H6. Expected nulls and warning codes

| Case | Input | Expected |
|---|---|---|
| a. Zero denominator | y_true 1, 0, 1, 0; pred_a 1, 0, 0, 0; pred_b 0, 0, 0, 0; precision | A = 1/1 = 1. B has no positive predictions: B estimate **undefined**, `ZERO_DENOMINATOR`. B − A **undefined**, `ZERO_DENOMINATOR`. |
| b. Single class | y_true 0, 0, 0, 0; pred_a 0, 1, 0, 0; pred_b 0, 0, 0, 0; accuracy | A = 3/4, B = 4/4 = 1, B − A = 1/4. `SINGLE_CLASS` on A, B and B − A. |
| c. Single person | A–A 0.9 (True), A–A 0.3 (True); threshold 0.5; FNMR | 1 error of 2: estimate 1/2. Interval **undefined**, `SINGLE_PERSON`. No resampling (`n_resamples`, `n_valid` undefined). |
| d. Single person, FMR | Same as c, FMR | No impostor pairs: estimate **undefined**. `SINGLE_PERSON`, `ZERO_DENOMINATOR`. |
| e. Zero errors | H5, FNMR | Estimate 0, interval [0, 0], `ZERO_ERRORS`. |
| f. Every pair an error | 40 persons, each one genuine pair scoring 0.1; threshold 0.5; FNMR | 40 errors of 40: estimate 1, interval [1, 1], `ALL_ERRORS`. |
| g. No eligible pairs, several persons | H4's genuine pairs only (A, B, C); FMR | No impostor pairs: estimate **undefined**, every resample undefined. `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES`; `n_persons` 0. |
| h. Too few valid resamples | A–B 0.6 (False); A–A 0.9, B–B 0.2, C–C 0.8 (True); FMR | FMR uses only A–B, so the units are A and B (C is in no impostor pair). Estimate 1/1 = 1, `ALL_ERRORS`. A resample is defined only if it draws both A and B: probability 2/4 = 1/2, below 90%, so the bounds are **undefined**, `LOW_VALID_RESAMPLES`. |

## H7. Persons in only one kind of pair

H4 plus a genuine pair D–D 0.2 (True) and an impostor pair E–F 0.7 (False).

- FMR uses impostor pairs only: persons A, B, C, E, F (**5 units**; D is not one). Full sample: errors A–B, A–C, E–F of 4 pairs: **FMR = 3/4**.
- FNMR uses genuine pairs only: persons A, B, C, D (**4 units**; E and F are not). Full sample: errors B–B and D–D of 4 pairs: **FNMR = 2/4**.
- A person outside the rate's pairs can never change its value, so drawing them would only make the number of persons behind each resample random.
