# Prototype evaluation dashboard

One page from file selection to the HTML report. It checks the uploaded CSV, runs infer-ci 0.3.0rc1 with the settings in `../config.yaml`, shows the results, and saves the same results as an HTML report.

It runs on your own computer in Docker. Nothing is sent anywhere: uploads and results stay in the container's memory and are gone when it stops.

## Install

Target: a Mac with Apple Silicon (M1 or later) and Docker Desktop. The image is Python 3.13 on linux/arm64.

1. Install [Docker Desktop for Mac (Apple silicon)](https://docs.docker.com/desktop/setup/install/mac-install/) and start it. Wait until it says "Engine running".
2. Get the code:

   ```bash
   git clone https://github.com/humblebeeai/infer-ci.git
   cd infer-ci
   git checkout dev
   ```

3. Build and start the dashboard. The first build downloads the base image and the pinned packages and takes a few minutes; later starts take seconds.

   ```bash
   docker compose -f handover/app/compose.yaml up --build -d
   ```

4. Open <http://localhost:8000>.

To stop it:

```bash
docker compose -f handover/app/compose.yaml down
```

To update to the latest version, run `git pull` in the `infer-ci` folder and repeat step 3.

## Check the installation

The image also contains the acceptance check: it runs the 12 acceptance cases and compares them with the expected results.

```bash
docker build --platform linux/arm64 -f handover/app/Dockerfile -t infer-dashboard handover/
docker run --rm infer-dashboard check
```

The last line must read `13 of 13 passed` (12 cases plus the display cases).

## Use the dashboard

### 1. Choose the evaluation type

| Type | What it computes |
|---|---|
| **Industrial AI** · compare two models | Accuracy, precision, recall and F1 of model A and model B on the same samples, and the difference B − A, each with a 95% confidence interval. Defect = 1 is the positive class. |
| **Face verification** · error rates | FMR (different people accepted as the same person) and FNMR (the same person rejected) at a threshold, each with a 95% confidence interval that resamples persons. |

### 2. Choose the CSV file

Click **Choose file**, or tick **Use sample file** to run the supplied data (`industrial/industrial_eval.csv` or `face/face_pairs.csv`).

| Type | Columns (any order) | Values |
|---|---|---|
| Industrial AI | `sample_id, y_true, pred_a, pred_b` | `y_true`, `pred_a`, `pred_b`: `0` or `1` (`0.0`/`1.0` also accepted); 1 = defect. `sample_id` unique |
| Face verification | `pair_id, person_a_key, person_b_key, same_person, score` | `same_person`: `True`/`False` (or `1`/`0`), and it must agree with the keys: the same key on both sides means the same person. `score`: a number, higher = more similar. `pair_id` unique. Synthetic data only |

Both: UTF-8 (in Excel, save as "CSV UTF-8"), up to 10,000 rows and 8 MB.

### 3. Check the settings and run

The settings box shows the confidence interval method (95% bootstrap percentile, 9,999 resamples, seed 42) and the models or the threshold. These come from `../config.yaml`. For face verification the **threshold** can be changed before a run; **Reset** puts the configured value back. Click **Run evaluation**.

To run the same file again, for example with another threshold, change the setting and click **Run evaluation**: the last uploaded file is kept, and its name is shown with "(same file as the last run)".

### 4. Read the results

- **Each value** shows the estimate, its 95% confidence interval, and *Valid resamples n_valid*: how many of the 9,999 resamples gave a defined value.
- **B − A**: positive means model B is higher, negative means model A is higher. If the interval contains 0, the data cannot tell which model is better.
- **Unavailable**: the value is not defined on this data (for example precision when a model predicts no defects). It is never shown as 0.
- **Warnings**: codes from the engine (for example `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES`, `ZERO_ERRORS`, `SINGLE_PERSON`), with their meaning, listed under the results.
- **Rows left out**: every rejected row with its line, column and reason. These rows are not in the calculation; fix them in the file and run again.
- **Charts**: each estimate with its interval, and the bootstrap distribution behind each interval. Model A and model B share one axis per metric.
- **Run record**: what is needed to repeat the run: the file and settings checksums, the seed, the threshold or models, and the engine versions.

If the whole file cannot be used (wrong columns, wrong evaluation type, not UTF-8, too many rows), a yellow box says what to fix.

### 5. Save the report

Click **Save as HTML report**. The file has the same results, intervals, valid resample counts and warnings as the screen, plus the run record. It opens in any browser without the dashboard, and can be printed or saved as PDF from the browser.

## Share on a network

By default only your own computer can open the dashboard (`127.0.0.1`). To let others on the same network or VPN open it for a review, start it on your computer's address instead, for example `100.100.1.150`:

```bash
docker compose -f handover/app/compose.yaml down
docker run -d --rm --name infer-dashboard-shared -p 100.100.1.150:8000:8000 infer-dashboard
```

Others open `http://100.100.1.150:8000`. There is no login: anyone who can reach the address can upload files, so share it only on a trusted network, only for as long as needed, and only with synthetic or public data. To make it private again:

```bash
docker stop infer-dashboard-shared
docker compose -f handover/app/compose.yaml up -d
```

## Troubleshooting

| Problem | What to do |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait for "Engine running". |
| `port is already allocated` (8000 in use) | Stop what uses port 8000, or run on another port: `docker run -d --rm -p 127.0.0.1:8080:8000 infer-dashboard` and open <http://localhost:8080>. |
| The page does not open right after starting | The server needs a few seconds. `docker compose -f handover/app/compose.yaml logs` shows `Uvicorn running on http://0.0.0.0:8000` when it is ready. |
| Intel Mac, Windows or Linux on x86 | Not the target platform and not tested. Docker runs the linux/arm64 image under emulation, which is slower. |
| "Result not found" when saving the report | Results are kept in memory for the last 50 runs and are lost when the container restarts. Run the evaluation again. |
| A row you expect is missing from the results | See **Rows left out** under the results: it lists every rejected row and why. |

## Files

| File | Role |
|---|---|
| `validate.py` | Checks the upload. Whole-file errors (columns, encoding, no rows, more than 10,000 rows) and row errors with line, column and reason. Rejected rows are left out of the calculation. |
| `evaluate.py` | Runs `compare_models` or `verification_rate_ci` through `../run_config.py` and builds one result record: `to_dict()` of every result, display text, warning text from infer-ci, settings, versions, file SHA-256 and rejected rows. |
| `settings.yaml` | Display rule: 4 decimals, half up, null as “Unavailable”, a negative value keeps its sign. |
| `main.py` | The page (`/`), the run (`POST /evaluate`) and the report download (`/report/<id>.html`). |
| `templates/` | `_results.html` is used by both the page and the report, so both show the same values. |
| `requirements.lock` | Web dependencies with linux/arm64 hashes, installed after `../requirements.lock`. |
| `qa.py` | End-to-end check of a running dashboard: every acceptance case on the screen and in the report, and the invalid inputs. `docker exec app-dashboard-1 python app/qa.py` |
| `docs/design.md` | Screen design: flow, layout of each screen, display rules (A-1) |
| `docs/test-report.md` | Test result report (C-1) |
| `samples/` | Sample HTML reports: industrial, face, and a case with warnings and Unavailable values (B-3) |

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
