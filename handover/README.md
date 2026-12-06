# Prototype handover

Everything the prototype needs from the infer-ci team: the data, the settings, and the code that turns settings into results.

| Path | Content |
|---|---|
| `config.yaml` | The run settings: bootstrap, data files and their SHA-256, face threshold, display rounding, versions |
| `run_config.py` | Loads and checks `config.yaml`, runs the calculations with infer-ci, formats values for display |
| `industrial/` | Model A vs model B on SECOM (A2), see its README |
| `face/` | Synthetic face verification pairs and threshold (A4), see its README |

## Run

```bash
python handover/run_config.py                 # uses handover/config.yaml, prints all results as JSON
```

```python
from run_config import load_config, run_industrial, run_face, format_value

cfg = load_config("handover/config.yaml")     # fails with ConfigError naming the field if anything is wrong
industrial = run_industrial(cfg)              # {"accuracy": {...}, "precision": {...}, ...}: compare_models(...).to_dict()
face = run_face(cfg)                          # {"FMR": {...}, "FNMR": {...}}: verification_rate_ci(...).to_dict()

format_value(industrial["f1"]["diff"]["estimate"], cfg)        # "0.101"
format_value(face["FMR"]["estimate"], cfg, kind="rate")        # "0.06%"
```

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
- Accuracy, precision, recall, F1 and B − A: 3 decimals (`0.139`).
- FMR and FNMR: percent with 2 decimals (`0.06%`, `13.55%`).
- `null` (undefined) shows as `n/a`, never as 0.
- Show `n_valid` next to every interval, and for face results also `n_persons` and `n_pairs`.

`format_value` implements the rule; the tests list examples.
