# Prototype handover

Everything the prototype needs from the infer-ci team: the data, the settings, and the code that turns settings into results.

New to this package? Start with [OVERVIEW.md](OVERVIEW.md). What was built and how it was checked: [REPORT.md](REPORT.md).

| Path | Content |
|---|---|
| `config.yaml` | The run settings: bootstrap, data files and their SHA-256, face threshold, display rounding, versions |
| `run_config.py` | Loads and checks `config.yaml`, runs the calculations with infer-ci, formats values for display |
| `requirements.lock` | Exact dependency versions and hashes for Python 3.13 on linux/arm64 |
| `Dockerfile` | Reference linux/arm64 image that installs the lock file and infer-ci, then runs the acceptance check |
| `industrial/` | Model A vs model B on SECOM (A2), see its README |
| `face/` | Synthetic face verification pairs and threshold (A4), see its README |
| `OVERVIEW.md` | Start here: what the package is for, what is inside, where to begin, the terms used |
| `REPORT.md` | What was built and how it was checked |
| `tests/` | Acceptance cases, expected results and the comparison script (A8), see [Acceptance tests](#acceptance-tests) |
| `app/` | The evaluation dashboard: upload a CSV, see the results with intervals and charts, save an HTML report. See [Dashboard](#dashboard) |

## Dashboard

`app/` is a web page built on this package: choose the evaluation type and a CSV file, run it with the settings in `config.yaml`, see the results, and save them as an HTML report. It runs in Docker on linux/arm64:

```bash
docker compose -f handover/app/compose.yaml up --build     # open http://localhost:8000
```

The page shows null as “Unavailable” and every value with four decimals (`app/settings.yaml`); the display rule below is the one `run_config.py` exports. See [app/README.md](app/README.md) for the files, the checks on uploads and the demo steps.

## Install

Python 3.13. On linux/arm64 the lock file pins every dependency with its hash:

```bash
pip install --require-hashes -r handover/requirements.lock
pip install --no-deps --no-build-isolation "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc1.tar.gz"
```

The lock file also pins the `setuptools` that builds infer-ci, so `--no-build-isolation` keeps every install step pinned. The tag's commit SHA is in the [v0.3.0rc1 release notes](https://github.com/humblebeeai/infer-ci/releases/tag/v0.3.0rc1); a file inside the tag cannot name its own commit. On another platform, install the same versions without `--require-hashes`. `Dockerfile` builds a reference linux/arm64 image that runs the acceptance check:

```bash
docker build --platform linux/arm64 -t infer-ci-handover handover/
docker run --rm infer-ci-handover
```

## Run

```bash
python handover/run_config.py                 # uses handover/config.yaml, prints all results as JSON
```

```python
from run_config import load_config, run_industrial, run_face, format_value

cfg = load_config("handover/config.yaml")     # fails with ConfigError naming the field if anything is wrong
industrial = run_industrial(cfg)              # {"accuracy": {...}, "precision": {...}, ...}: compare_models(...).to_dict()
face = run_face(cfg)                          # {"FMR": {...}, "FNMR": {...}}: verification_rate_ci(...).to_dict()

industrial["f1"]["diff"]["display"]           # {"estimate": "0.101", "ci_lower": "-0.024", "ci_upper": "0.214"}
face["FMR"]["display"]                        # {"estimate": "0.06%", "ci_lower": "0.00%", "ci_upper": "0.19%"}
```

Every result carries `display`: its estimate and bounds as text by the display rule below. Show that text as it is, on the screen and in the HTML report, and neither needs its own rounding.

## What `load_config` checks

| Problem | Result |
|---|---|
| A field is missing, unknown, or has the wrong type | `ConfigError`, for example `face.threshold: missing` |
| An unsupported setting (method, quantile method, resampling unit, rounding) | `ConfigError` naming the field and the allowed values |
| A data file is missing or its SHA-256 differs | `ConfigError`: the data has changed |
| `face.threshold` differs from `face/face_threshold.json` | `ConfigError` |
| A package version differs from `versions` | `ConfigVersionWarning`: results may differ in the last digits |

## Display rule

Show values **only** through this rule, on the screen and in the HTML report, so both show the same digits:

- Start from the full-precision value in the JSON. Never round twice.
- Round **half up** (half away from zero): 0.1235 → 0.124, −0.0925 → −0.093.
- Round the decimal text, not the binary float. Take the shortest text of the number (Python `repr`, JavaScript `String`), multiply by 100 for a rate in decimal arithmetic, then round. Python's `round()` and f-strings and JavaScript's `toFixed()` and `Math.round` round the binary float and get these wrong:

  | Value | Rule | `round()` / `toFixed()` |
  |---|---|---|
  | 0.1235 | 0.124 | 0.123 |
  | −0.0925 | −0.093 | −0.092 |
  | FMR 0.01005 | 1.01% | 1.00% |

- Accuracy, precision, recall, F1 and B − A: 3 decimals (`0.139`).
- FMR and FNMR: percent with 2 decimals (`0.06%`, `13.55%`).
- `null` (undefined) shows as `n/a`, never as 0.
- Show `n_valid` next to every interval, and for face results also `n_persons` and `n_pairs`.
- Show every warning next to its result. Each result (`model_a`, `model_b`, `diff`, `FMR`, `FNMR`) has a `warnings` list of `{"code", "message"}`; show each `message` as it is. Base any screen logic on `code`, never on the message text, which may be reworded. An empty list shows nothing. The six codes are in `infer_ci.WARNING_CODES`, explained in [error codes](../docs/getting-started/error-codes.md). The current data gives no warnings.

`format_value` implements the rule. In JavaScript, `Intl.NumberFormat` gives the same text on every display case in `tests/expected/display_cases.json`, with these options:

```js
const metric = new Intl.NumberFormat("en-US", {minimumFractionDigits: 3, maximumFractionDigits: 3,
  roundingMode: "halfExpand", signDisplay: "negative", useGrouping: false});
const rate = new Intl.NumberFormat("en-US", {style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2,
  roundingMode: "halfExpand", signDisplay: "negative", useGrouping: false});
```

`signDisplay: "negative"` turns −0.0001 into `0.000`, not `-0.000`. `roundingMode` needs a 2023 or later browser or Node 20+.

## Acceptance tests

The prototype passes when its exported results match `tests/expected/`. The cases are listed in `tests/cases.yaml`; every case uses the settings in `config.yaml`, and only the input file changes.

| Case | Input | What it checks |
|---|---|---|
| I1, F1 | copies of the real `industrial/` and `face/` data | the numbers the screen shows |
| I2 | 6 rows | values you can check on paper |
| I3 | model B predicts no defects | precision `null` with `ZERO_DENOMINATOR`, recall a real 0 |
| I4 | no defects at all | `SINGLE_CLASS` on every result |
| I5 | 1 defect in 30 rows | estimates kept, bounds `null` with `LOW_VALID_RESAMPLES` |
| F2 | scores exactly at the threshold, and the next float below | a score equal to the threshold is a match |
| F3 | genuine pairs of one person | FNMR has `SINGLE_PERSON` and no interval |
| F4 | persons in both columns and in one kind of pair only | person counts and weights |
| F5, F6 | no errors, every pair an error | [0, 0] with `ZERO_ERRORS`, [1, 1] with `ALL_ERRORS` |
| F7 | genuine pairs only | FMR `null`, 0 persons, `ZERO_DENOMINATOR` |

1. Run each input with the prototype.
2. Export one `<case id>.json` per case, shaped like `tests/expected/<case id>.json`: `{"results": ...}` with the same keys, the numbers at full precision, the counts, the warnings and the `display` text. Add `display_cases.json`: `{"cases": [{"value", "kind", "text"}, ...]}` with your display text for each value in `tests/expected/display_cases.json`, in any order.
3. Check:

```bash
python handover/tests/compare.py EXPORT_DIR
```

| Field | Rule |
|---|---|
| `estimate`, `ci_lower`, `ci_upper` | within 1e-9; `null` stays `null` |
| counts (`n`, `n_resamples`, `n_valid`, `n_pairs`, `n_errors`, `n_persons`) | exactly equal |
| `warnings` | the same codes, in any order; plain codes or `{"code", "message"}` |
| `display` and the display cases | exactly equal |

`compare.py` needs only Python 3. It prints PASS or FAIL per case with every difference, and exits with 1 if any case fails. `python handover/run_config.py --acceptance OUT_DIR` writes infer-ci's own export of every case: a worked example of the format, and it passes.

The expected results come from `tests/make_expected.py`, which runs the independent reference implementation (`tests/reference/`), never infer-ci. infer-ci matches them exactly. The small cases are worked out by hand in `tests/HAND_CHECKS.md`.
