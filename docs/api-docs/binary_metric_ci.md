---
title: binary_metric_ci
---

# binary_metric_ci

A binary metric with a percentile bootstrap confidence interval. Pass `groups` when the same person, patient, machine or image appears in several rows: the interval then resamples **groups**, not rows.

Rows from the same group are not independent. If you resample rows one by one, the interval comes out too narrow.

```python
import numpy as np
from infer_ci import binary_metric_ci

# 10 people, 20 observations each; the last 2 people are wrong every time.
y_true = np.tile([0, 1], 100)
y_pred = y_true.copy()
y_pred[-40:] = 1 - y_true[-40:]
people = np.repeat(np.arange(10), 20)

rows = binary_metric_ci(y_true, y_pred, "accuracy", n_resamples=2000, seed=82)
rows.estimate                      # 0.8
rows.ci_lower, rows.ci_upper       # 0.745, 0.850: rows treated as independent
rows.resampling_unit               # "row"

by_person = binary_metric_ci(y_true, y_pred, "accuracy", groups=people,
                             n_resamples=2000, seed=82)
by_person.estimate                 # 0.8
by_person.ci_lower, by_person.ci_upper  # 0.5, 1.0
by_person.resampling_unit, by_person.n_groups  # "group", 10
```

The estimate is the same. The interval with `groups` is much wider, because the errors come from 2 of only 10 people: a new sample of 10 people could hold none of them, or several.

## Parameters

| Parameter | Meaning |
|---|---|
| `y_true`, `y_pred` | True and predicted labels, one per row. |
| `metric` | `"accuracy"`, `"precision"`, `"recall"`, `"f1"`, `"specificity"`, `"npv"` or `"fpr"`. |
| `groups` | Optional. One group ID per row (for example a person ID). Without it, each row is resampled on its own. |
| `n_resamples` | Number of bootstrap resamples. Default 9,999. |
| `seed` | Seed for the resampling. The seed actually used is recorded in the result. |
| `confidence` | Confidence level. Default 0.95. |
| `min_valid_ratio` | If fewer than this share of resamples define the metric, the interval is not reported (`LOW_VALID_RESAMPLES`). Default 0.9. |
| `pos_label` | The positive class. Default 1. |

## Result

A `CIResult` with `estimate`, `ci_lower`, `ci_upper`, `n`, `n_resamples`, `n_valid`, `seed` and `warnings`. It also records how it was resampled: `resampling_unit` is `"row"` or `"group"`, and `n_groups` is the number of groups (or `None` without `groups`). `to_dict()` includes both.

| Situation | Result | Warning |
|---|---|---|
| Only one group | Estimate only; `ci_lower`, `ci_upper`, `n_resamples` and `n_valid` are `None` | `SINGLE_PERSON` |
| Too few resamples define the metric | Estimate kept; interval `None` | `LOW_VALID_RESAMPLES` |
| The metric is undefined on the data (for example precision with no positive predictions) | Estimate `None` | `ZERO_DENOMINATOR` |
| Only one class in `y_true` | Computed as usual | `SINGLE_CLASS` |

See [Warning codes](../getting-started/error-codes.md) for what to do in each case.

## Notes

- **Report the number of groups next to the interval.** With few groups, the interval is wide, and even then it can be slightly too narrow: in our [coverage study](../research/benchmarks.md), a person-level interval with about 20 persons covered the true value in about 90% of runs, not 95%.
- `compare_models(..., groups=...)` uses the same resampling for both models, so the B − A difference is paired by group.
