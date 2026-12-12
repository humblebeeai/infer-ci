# Prototype evaluation dashboard

One page from file selection to the HTML report. It checks the uploaded CSV, runs infer-ci 0.3.0rc1 with the settings in `../config.yaml`, shows the results, and saves the same results as an HTML report.

## Run

Docker Desktop on an Apple Silicon Mac (Python 3.13, linux/arm64):

```bash
docker compose -f handover/app/compose.yaml up --build     # open http://localhost:8000
docker compose -f handover/app/compose.yaml down
```

Acceptance check in the same image (prints 13 of 13 passed):

```bash
docker build --platform linux/arm64 -f handover/app/Dockerfile -t infer-dashboard handover/
docker run --rm infer-dashboard check
```

## Files

| File | Role |
|---|---|
| `validate.py` | Checks the upload. Whole-file errors (columns, encoding, no rows, more than 10,000 rows) and row errors with line, column and reason. Rejected rows are left out of the calculation. |
| `evaluate.py` | Runs `compare_models` or `verification_rate_ci` through `../run_config.py` and builds one result record: `to_dict()` of every result, display text, warning text from infer-ci, settings, versions, file SHA-256 and rejected rows. |
| `settings.yaml` | Display rule: 4 decimals, half up, null as “Unavailable”, a negative value keeps its sign. |
| `main.py` | The page (`/`), the run (`POST /evaluate`) and the report download (`/report/<id>.html`). |
| `templates/` | `_results.html` is used by both the page and the report, so both show the same values. |
| `requirements.lock` | Web dependencies with linux/arm64 hashes, installed after `../requirements.lock`. |

Results are kept in memory only (the last 50 runs, and the last 10 uploads so a file can be run again with another threshold or type without choosing it again). Nothing is written to disk.

Uploads over 8 MB are refused before they are read; 10,000 rows are well under 1 MB. Labels may be written `0`/`1` or `0.0`/`1.0`; scores must be plain decimal numbers. Messages about face rows never repeat the cell value, because a shifted row could put a person key in any column.

The page shows four decimals on the 0–1 scale (`settings.yaml`), as the prototype checklist asks. `../config.yaml` still holds the handover's own display rule (three decimals, rates in percent), which `run_config.format_value` and the acceptance export use; the calculations are the same.

## Interim demo

**Industrial AI.** Choose Industrial AI and upload `handover/industrial/industrial_eval.csv` (392 units).

1. Accuracy: model A (logistic regression) 0.8699 [0.8367, 0.9031], model B (XGBoost) 0.7781 [0.7372, 0.8189].
2. B − A = −0.0918 [−0.1352, −0.0485]. The difference is negative, so model A is more accurate. The whole interval is below 0, so the data supports that direction.
3. n_valid 9999 / 9999 beside each interval.
4. Click Save as HTML report, open the file: the same values.

**Face verification.** Choose Face verification and upload `handover/face/face_pairs.csv` (10,000 synthetic pairs, 200 persons).

1. Threshold 0.5112017260659496 (the configured value, prefilled): a pair is a match when score ≥ threshold. The user can change it before a run; the screen and the report then show the value used and the configured one.
2. FMR (false match: two different people accepted as the same) 0.0006 [0.0000, 0.0019].
3. FNMR (false non-match: the same person rejected) 0.1355 [0.1100, 0.1630].
4. n_valid 9999 / 9999 for each. Save the HTML report and open it: the same values.

Edge cases for questions: any file in `handover/tests/inputs/` (for example `I3_zero_denominator.csv` gives Unavailable with ZERO_DENOMINATOR).
