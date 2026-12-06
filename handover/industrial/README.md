# Industrial evaluation data (A2)

Predictions of two defect-detection models on the SECOM semiconductor production data, for the prototype's model comparison screen.

## Files

| File | Content |
|---|---|
| `industrial_eval.csv` | 392 test units: true label and the predictions of model A and model B. **Use this for all reported results.** |
| `industrial_eval_synthetic_10k.csv` | ⚠️ **Synthetic. For the performance (speed) test only. Never report its results.** 10,000 rows drawn with replacement from `industrial_eval.csv`; `sample_id` starts with `SYN-`. |
| `industrial_models.json` | Data hashes, split, counts, model settings, cut-offs and package versions (for `config.yaml`) |
| `make_industrial_eval.py` | The script that builds all three files |

### Columns

| Column | Meaning |
|---|---|
| `sample_id` | `SECOM-0001` … (row number in the original file), or `SYN-00001` … in the synthetic file |
| `y_true` | `0` normal (passed the line test), `1` defect (failed) |
| `pred_a` | Model A (logistic regression): `0` or `1` |
| `pred_b` | Model B (XGBoost): `0` or `1` |

The positive class is **defect = 1** (`pos_label=1`).

## Use with infer-ci

```python
import pandas as pd
from infer_ci import compare_models

df = pd.read_csv("industrial_eval.csv")
r = compare_models(df.y_true, df.pred_a, df.pred_b, metric="f1", pos_label=1, seed=42)
r.to_dict()   # model_a, model_b and diff (B - A), each with estimate, interval and n_valid
```

## How it was built

1. **Data:** SECOM, 1,567 units from a semiconductor line (July–October 2008), 590 sensor values each, 104 defects. Downloaded from UCI and checked against a SHA-256 hash.
2. **Split by time:** the earlier 75% of units train the models (1,175 units, 80 defects); the last 25% are the test set (392 units, 24 defects). Every test unit is later than every training unit, as when a model trained on past production is used on new production.
3. **Preparation, learned from the training part only:** drop constant columns and columns more than 50% empty (444 of 590 kept), fill gaps with the training median, standardise for model A.
4. **Models:** A is a logistic regression, B is XGBoost. Both weight the rare defect class up, use fixed settings and a fixed seed, and are not tuned.
5. **Cut-off:** a unit is predicted as defect when the model's probability is at or above a cut-off. Each model's cut-off is the one with the best F1 on 5-fold cross-validation **within the training part**. The test set is never used to choose anything.

### What the results look like

With only 24 defects in the test set, the intervals are wide. Model A finds very few defects. Model B finds more, at the cost of more false alarms. This is the honest result for this dataset and its size, and it is what the confidence intervals are meant to show.

## Rebuild

```bash
python handover/industrial/make_industrial_eval.py                 # downloads SECOM (~2 MB)
python handover/industrial/make_industrial_eval.py --data-dir DIR  # offline: DIR holds secom.data, secom_labels.data
```

Takes about 10 seconds. The output is identical byte for byte with the package versions in `industrial_models.json`. The script does not import infer-ci, so the data does not depend on the library it tests.

## Credit (CC BY 4.0)

McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305

The raw sensor data is not included here; only the labels and predictions are.
