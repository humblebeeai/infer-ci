# Handover package: work report

What was built for the prototype handover and how it was checked. For an introduction to the package, see [OVERVIEW.md](OVERVIEW.md).

## Summary

The package lets anyone evaluate two AI use cases with 95% confidence intervals and get the same numbers every time:

- **industrial defect detection:** two models compared on the same test units;
- **face verification:** error rates at a threshold, with intervals that resample persons.

It contains:

- the calculation functions, in infer-ci;
- two evaluation datasets;
- one settings file;
- acceptance tests with expected results;
- a pinned environment;
- an evaluation dashboard that shows the results on a screen and saves them as an HTML report.

Everything was checked end to end in a clean Docker container. On all 12 acceptance cases, 222 values agree with the expected results on both the screen and the report.

## 1. Calculation engine (infer-ci)

New functions in the infer-ci library, released together as a tagged version.

| Function | What it does |
|---|---|
| `compare_models` | Paired bootstrap for one binary metric of two models on the same samples: accuracy, precision, recall, F1, specificity, NPV, FPR. Returns model A, model B and the difference B − A, each with a 95% percentile interval. Both models use the same resamples, so the interval of the difference accounts for the shared test set |
| `verification_rate_ci` | FMR or FNMR at a fixed threshold, with an interval that resamples **persons**, not pairs. A genuine pair of person *i* counts *mᵢ* times and an impostor pair of *i* and *j* counts *mᵢ × mⱼ* times when *i* is drawn *mᵢ* times. Only persons in the pairs the rate uses are resampled |
| `binary_metric_ci` | One binary metric with a bootstrap interval. With `groups`, whole groups (for example persons seen on many days) are resampled, so repeated observations don't make the interval too narrow |
| `CIResult` | One result object for every function: estimate, interval, method, confidence level, sample size, `n_resamples`, `n_valid`, seed, warnings and package versions. `to_dict()` gives JSON for screens and reports |
| Bootstrap engine | Vectorized resampling by counts, in memory-bounded chunks. About 0.4 s for 4 metrics on 10,000 rows × 9,999 resamples |

**Rules built into every result:**

- **Undefined values:** a value that is undefined on the data (for example precision with no positive predictions) is `null` with a warning, **never 0**.
- **Binary metrics:** they use defect = 1 as the positive class. No averaging, and no small constant added to denominators.
- **Unreliable intervals:** if fewer than 90% of resamples give a defined value, the interval is `null` with a warning, and the point estimate is kept.
- **The B − A interval:** it uses only resamples where both models are defined, and it keeps negative differences.

**Six warning codes,** each with a plain-language message, returned in every result:

| Code | Meaning |
|---|---|
| `ZERO_DENOMINATOR` | The metric is undefined on this data |
| `LOW_VALID_RESAMPLES` | Too few resamples gave a defined value, so the interval is not reported |
| `ZERO_ERRORS` | No errors were observed; [0, 0] does not mean errors are impossible |
| `ALL_ERRORS` | Every trial was an error; usually the threshold or the labels are wrong |
| `SINGLE_PERSON` | Only one person is in the data, so a person-level interval can't be computed |
| `SINGLE_CLASS` | Only one class is in the true labels |

Each function has unit tests, including:

- hand-worked examples;
- comparisons with independent reference implementations;
- edge cases for every warning;
- a coverage simulation checking that the 95% intervals contain the true value about 95% of the time.

## 2. Evaluation data

### Industrial: `industrial/`

- **Source:** the public SECOM semiconductor dataset (CC BY 4.0): 1,567 production units, 590 sensor values each, 104 defects. It was checked against a SHA-256 hash when downloaded.
- **Split by time:** the earlier 75% trains the models, and the latest 25% is the test set: 392 units, 24 defects. Every test unit is later than every training unit.
- **Models:** model A is a logistic regression and model B is XGBoost, both with fixed settings and a fixed seed.
- **No test-set tuning:** preparation and decision cut-offs were learned from the training part only.
- **Result:** `industrial_eval.csv` with `sample_id, y_true, pred_a, pred_b`, plus `industrial_models.json`, which records every hash, count, setting and version.
- **Rebuild:** a script rebuilds the files byte for byte.

### Face verification: `face/`

- **Simulated, not fitted to real data:** 10,000 comparison scores among 200 simulated persons (2,000 genuine pairs, 8,000 impostor pairs). No real images, embeddings, person IDs or results are used.
- **Person difficulty:** each person has one difficulty effect that applies to all their pairs, as in real face data. That's why intervals must resample persons.
- **Threshold:** 0.5112017260659496, chosen on 100 *other* simulated persons to give FMR 0.1%. That keeps the evaluation honest.
- **Rebuild:** a script rebuilds both files byte for byte.

## 3. Settings: `config.yaml` and `run_config.py`

`config.yaml` fixes every setting a result depends on:

- the interval method (bootstrap percentile, linear quantiles);
- 9,999 resamples, seed 42, 95% level, minimum valid share 0.9;
- the data files with their SHA-256;
- the positive class and the metrics;
- the face threshold and the resampling unit;
- the display rounding;
- the expected package versions.

`run_config.py` loads it and checks it:

- every field and its type;
- the allowed values;
- the file checksums;
- that the threshold matches the threshold file;
- the package versions.

A wrong field gives an error that names it, and a version difference gives a warning. It then runs the calculations and formats values for display. Scores are read exactly, so a score equal to the threshold is never misread by a rounding error.

## 4. Acceptance tests: `tests/`

12 cases, each with an input file, its SHA-256 and the expected results:

| Kind | Cases |
|---|---|
| Industrial | the real test set; 6 rows worked out by hand; model B predicts no defects; no defects in the true labels; one defect in 30 rows |
| Face | the real synthetic set; scores exactly at the threshold; a single person; persons on both sides of pairs; no errors; all errors; no eligible pairs |

Supporting files:

- **`HAND_CHECKS.md`:** works out the small cases on paper.
- **Display cases:** check the rounding rule.
- **`compare.py`:** standard library only. It compares any export with the expected results:
  - estimates and bounds within 1e-9;
  - counts, `null` values and warning codes exactly equal.

## 5. Reproducible environment

- **Release tag:** the package is pinned to a tagged infer-ci release.
- **`requirements.lock`:** pins every dependency with its hash for Python 3.13 on linux/arm64.
- **Dockerfiles:** both images install from the lock files with hash checking. The dashboard image also checks the SHA-256 of the infer-ci release tarball, and pins its base image by digest.
- **Clean re-run:** in Docker on Apple Silicon, including the largest inputs (10,000 rows and 10,000 pairs), all acceptance cases passed.
- **Release workflow:** builds exactly the tagged commit, and checks that the tag matches the package version before publishing.

## 6. Evaluation dashboard: `app/`

A single web page from file selection to the HTML report, running in Docker:

- **One screen:** choose Industrial AI or Face verification, choose a CSV file (or the built-in sample), review the settings, run.
- **Input checks before any calculation:**
  - **Whole file rejected:** wrong or missing columns, a file for the other evaluation type, not UTF-8, no rows, more than 10,000 rows, more than 8 MB.
  - **Single rows rejected, each with line, column and reason:** empty values, labels other than 0/1, duplicate keys, non-numeric or non-finite scores, and same-person flags that contradict the person keys (both ways).
  - Rejected rows stay out of the calculation.
- **Industrial results:** model A, model B and B − A side by side for accuracy, precision, recall and F1. Each has its 95% interval and "n_valid / 9999" as a whole number.
- **Face results:** the threshold used, which the user can change, plus FMR and FNMR with person-level intervals, errors / pairs and the number of persons.
- **Display:** four decimals, rounded half up, on the 0–1 scale. Undefined values show as "Unavailable", a measured zero as 0.0000, and negative differences keep their sign. Engine warnings appear as badges and in a list with their meaning.
- **Charts:**
  - each estimate with its interval;
  - the difference B − A against a zero line, with "A higher / B higher";
  - the bootstrap distribution behind every interval, in the style of the INFER website. Model A and model B share one axis per metric. A histogram is drawn only if its data reproduces the reported interval exactly.
- **HTML report:**
  - built from the same result record and the same template part as the screen, so both show the same values;
  - includes a run record: file and settings checksums, seed, threshold or models, and engine versions;
  - opens offline and prints in full.
- **Re-run:** the last file is kept in memory, so a different threshold can be tried without choosing the file again.
- **Privacy and safety:**
  - messages about face rows never repeat cell values;
  - all user input is escaped;
  - large uploads are refused before they are read;
  - nothing is written to disk.

**Documentation and checks that come with it:**

| File | Content |
|---|---|
| `app/README.md` | Install, start and stop, a step-by-step user guide, sharing on a network, troubleshooting, demo steps |
| `app/docs/design.md` | Screen flow and the layout of every screen, with screenshots |
| `app/docs/test-report.md` | Full test result report |
| `app/samples/` | Sample HTML reports: industrial, face, and a case with warnings and Unavailable values |
| `app/qa.py` | End-to-end check of a running dashboard against every acceptance case |

## 7. Verification

| Check | Result |
|---|---|
| Acceptance cases on the screen and in the HTML report | 12 of 12, 222 values agree to four decimals, `n_valid` equal, warning codes equal, report identical to the screen |
| Invalid inputs | 10 of 10 rejected with the right reason |
| Acceptance export with `compare.py` | 13 of 13 (12 cases + display cases) |
| Automated tests for the dashboard and the package | 200 passed; 672 in the whole repository, on Python 3.10, 3.13 and 3.14 |
| Personal identifiers in either output | None |
| Speed per run | Industrial 0.18 s, face 0.48 s |
| Independent review of the dashboard | No high-severity issues. All 4 medium and 11 low findings were fixed: upload size limits, no echoed cell values, re-run without choosing the file again, separate chart axes for FMR and FNMR, strict number parsing, clearer errors, a standalone report, pinned Docker base image |

**Main results:**

- **Industrial accuracy:** model A 0.8699 [0.8367, 0.9031], model B 0.7781 [0.7372, 0.8189], so B − A = −0.0918 [−0.1352, −0.0485]. Model A is more accurate, and the whole interval is below 0.
- **Recall:** clearly favours model B.
- **F1:** B's is higher, but its B − A interval includes 0.
- **Face:** FMR 0.0006 [0.0000, 0.0019], FNMR 0.1355 [0.1100, 0.1630].

## 8. Decisions that differ from the original specification

| Specification | What was delivered | Why |
|---|---|---|
| Five warning codes | Six: `ALL_ERRORS` added | A [1, 1] interval needs the same caution as [0, 0] |
| `same_person` as 1/0 | `True`/`False` in the data; both are accepted | Clearer in the file; no change for users |
| Proposed names `paired_diff_ci`, `person_level_rate_ci` | `compare_models`, `verification_rate_ci` in infer-ci itself | Part of the library's public API instead of a separate module |
| A plain version release, or a commit ID | A tagged release candidate with a lock file | Pins code and every dependency |
| Display to four decimals | The screen and report show four decimals; the package's own export and `config.yaml` use three decimals and percent for rates | The acceptance check compares within 1e-9, which is stricter than either display |
| Fixed face threshold | Fixed by default, changeable on the screen, with both values recorded | Lets reviewers see how the rates move with the threshold |

## Limits

- **The face data is synthetic.** It tests the method and the screens, not a real system.
- **Wide industrial intervals.** The industrial test set has 24 defects, so its intervals are wide.
- **Local only.** The dashboard runs locally, without login, and keeps results only in memory.
- **The bootstrap histograms use an internal infer-ci function.** If a later version renames it, the histograms disappear and the numbers stay correct.
