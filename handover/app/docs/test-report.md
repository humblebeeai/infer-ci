# Test result report: prototype evaluation dashboard

Deliverable C-1 of the prototype plan (v2): the end-to-end test and its results. Test date: 12 December 2026.

## Summary

The dashboard passes every check. On all 12 acceptance cases, the screen and the HTML report show the expected values: 222 values (estimates and both interval bounds) agree to four decimal places, every `n_valid` is equal and an integer, the warning codes are identical, and the report's results are identical to the screen. Every invalid input is rejected with a reason, and rejected rows stay out of the calculation. No sample, pair or person identifier appears in either output.

| Check | Result |
|---|---|
| Acceptance cases on screen and report (`qa.py`) | 12 of 12 passed, 222 values, 0 differences |
| Invalid inputs (`qa.py`) | 10 of 10 passed |
| Acceptance export (`run_config.py --acceptance` + `tests/compare.py`) | 13 of 13 passed |
| Automated tests for the dashboard and the handover | 200 passed |
| Whole repository test suite | 672 passed |

## Environment

| Item | Value |
|---|---|
| Machine | Apple M1 Pro, macOS 27.0, Docker Desktop (engine 29.10.1) |
| Image | `handover/app/Dockerfile`: Python 3.13.18, linux/arm64 (aarch64), base image pinned by digest |
| Engine | infer-ci 0.3.0rc1 (tag tarball checked by SHA-256), numpy 2.5.4, scipy 1.18.1, pandas 2.3.3 |
| Web | FastAPI 0.168.0, all web dependencies pinned with hashes (`requirements.lock`) |
| Settings | `handover/config.yaml`: bootstrap percentile, 9,999 resamples, seed 42, 95%, min_valid_ratio 0.9, face threshold 0.5112017260659496 |
| Display | `handover/app/settings.yaml`: four decimals, half up, null as "Unavailable" |

## How to repeat

```bash
docker compose -f handover/app/compose.yaml up --build -d
docker exec app-dashboard-1 python app/qa.py      # acceptance cases and invalid inputs on the running app
docker run --rm infer-dashboard check             # acceptance export, 13 of 13
```

`qa.py` uploads every case through the page, downloads the report, and compares both with `tests/expected/`. It exits with 1 if anything differs.

## 1. Acceptance cases (screen and report)

The expected values are the supplied `tests/expected/*.json`, shown with the dashboard's display rule.

| Case | Type | What it tests | Values | Warning codes | Result |
|---|---|---|---|---|---|
| I1_normal | Industrial | Real test set, 392 units | 36 | none | Pass |
| I2_hand_checked | Industrial | 6 rows worked out by hand; negative B − A | 36 | none | Pass |
| I3_zero_denominator | Industrial | Model B predicts no defects: precision Unavailable | 36 | ZERO_DENOMINATOR, LOW_VALID_RESAMPLES | Pass |
| I4_single_class | Industrial | No defects in y_true: recall Unavailable | 36 | SINGLE_CLASS, ZERO_DENOMINATOR, LOW_VALID_RESAMPLES | Pass |
| I5_too_few_valid | Industrial | One defect in 30 rows: intervals Unavailable | 36 | LOW_VALID_RESAMPLES | Pass |
| F1_normal | Face | Real synthetic pairs, 10,000 pairs, 200 persons | 6 | none | Pass |
| F2_score_at_threshold | Face | Scores exactly at the threshold count as matches | 6 | none | Pass |
| F3_single_person | Face | Genuine pairs of one person: FNMR has no interval | 6 | SINGLE_PERSON | Pass |
| F4_persons_both_sides | Face | Persons on both sides and in one kind of pair | 6 | LOW_VALID_RESAMPLES | Pass |
| F5_zero_errors | Face | No errors: [0, 0] | 6 | ZERO_ERRORS | Pass |
| F6_all_errors | Face | Every pair an error: [1, 1] | 6 | ALL_ERRORS | Pass |
| F7_no_eligible_pairs | Face | No eligible pairs: FMR Unavailable | 6 | ZERO_DENOMINATOR, LOW_VALID_RESAMPLES | Pass |

For each case `qa.py` checks that the estimate and both bounds equal the expected text, that `n_valid` equals the expected count and is an integer, that the warning codes equal the engine's, that the results part of the report is identical to the screen, and that no identifier from the input (for example `P088`, `F00001`, `SECOM-1176`) appears.

**Main results.** Industrial accuracy: model A 0.8699 [0.8367, 0.9031], model B 0.7781 [0.7372, 0.8189], B − A −0.0918 [−0.1352, −0.0485], n_valid 9999 / 9999. Face: FMR 0.0006 [0.0000, 0.0019], FNMR 0.1355 [0.1100, 0.1630], n_valid 9999 / 9999.

## 2. Invalid inputs

| Input | Expected | Result |
|---|---|---|
| Industrial file with 10,001 rows | Whole file rejected: "Too many rows" | Pass |
| Face file with 10,001 pairs | Whole file rejected: "Too many rows" | Pass |
| Industrial file without `pred_b` | Whole file rejected, names the missing column | Pass |
| Empty `y_true` | Row rejected ("y_true is empty"); 1 of 2 rows used | Pass |
| `y_true` = 2 | Row rejected ("it must be 0 or 1"); 1 of 2 rows used | Pass |
| Duplicate `sample_id` | Both copies rejected; 1 of 3 rows used | Pass |
| Same person keys labelled different people | Row rejected; 1 of 2 rows used | Pass |
| Different person keys labelled the same person | Row rejected; 1 of 2 rows used | Pass |
| Face file under Industrial AI | Whole file rejected: "Select Face verification" | Pass |
| Threshold "abc" | Not run: "is not a number" | Pass |

That rejected rows stay out of the calculation is also checked directly: a file with extra invalid rows gives exactly the results of the file without them (`test_rejected_rows_stay_out_of_the_calculation`).

## 3. Automated tests

| File | Tests | Covers |
|---|---|---|
| `tests/handover/test_app_validate.py` | 51 | File and row checks, limits, encodings, strict numbers, no echoed face values |
| `tests/handover/test_app_evaluate.py` | 58 | Result record against every expected file, display rule, threshold, captured distributions |
| `tests/handover/test_app_web.py` | 25 | Page, runs, report identical to the screen, re-run, size limit, charts |
| `tests/handover/test_run_config.py` | 37 | `config.yaml` loader and the calculations |
| `tests/handover/test_acceptance.py` | 29 | Expected files against the hand checks |

CI runs the whole suite on Python 3.10, 3.13 and 3.14.

## 4. Other checks

| Check | Result |
|---|---|
| Speed | Industrial file 0.18 s, face file 0.48 s per run in the container |
| Large upload | A 42 MB file is refused in 0.01 s (HTTP 413); a file over the row limit is rejected while the page stays responsive (6 ms) |
| Report as a standalone file | Opens offline: no external fonts or scripts, no links back to the dashboard |
| Layout | Checked in Chrome at desktop width and at narrow width |
| Injection | File names, cell values and the threshold are escaped on the screen and in the report |

## 5. Independent review

An independent review of the code and screens (12 December) found no high-severity issues, 4 medium and 11 low. All were fixed in PR #101 except one decision that is still open: the screen is in English and shows null as "Unavailable", while the checklist uses "산출 불가".

## 6. Discrepancies

None. If a later run differs, record the input, the settings, the expected value and the actual value here.

## Known limits

- Results and uploads are kept in memory only and are lost when the container stops.
- There is no login; the page is meant to run on the user's own computer.
- The bootstrap histograms use an internal infer-ci function; if a later version renames it, the histograms disappear and the numbers stay correct.
