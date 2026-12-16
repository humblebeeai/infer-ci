---
title: binary_metric_ci
---

# binary_metric_ci

A binary metric (accuracy, precision, recall, F1, specificity, NPV, FPR or Jaccard) with a confidence interval:

- **without `groups`**: the Wilson interval, which treats every event as independent. Right for one day of data.
- **with `groups`**: a person-level bootstrap, which resamples whole people. Right when the same people appear many times, for example over a week or a month.

```python
from infer_ci import binary_metric_ci

day = binary_metric_ci(y_true, y_pred, "jaccard")                          # Wilson
week = binary_metric_ci(y_true, y_pred, "jaccard", groups=person_id, seed=7)  # person-level
```

## Example: attendance accuracy

Attendance accuracy as a Jaccard score is matches ÷ (matches + late + early + missed + extra). Code one row per expected or recorded event:

| Status | `y_true` | `y_pred` | Counts as |
|---|---|---|---|
| match (right person, on time) | 1 | 1 | TP |
| late, early or missed | 1 | 0 | FN |
| extra (recorded, but not expected) | 0 | 1 | FP |

Absent people produce no row. Jaccard is then the share of rows that are matches.

The data below has 30 people with an entry and an exit each day for 5 days, plus one extra record a day. The camera never recognises 2 people, and records 3 people late every morning; everyone else is matched.

```python
import pandas as pd
from infer_ci import binary_metric_ci

CODING = {"match": (1, 1), "late": (1, 0), "early": (1, 0), "missed": (1, 0), "extra": (0, 1)}
rows = []
for day in range(1, 6):
    for p in range(30):
        for event in ("in", "out"):
            if p < 2:
                status = "missed"
            elif p < 5:
                status = "late" if event == "in" else "match"
            else:
                status = "match"
            rows.append((day, f"P{p:02d}", event, status))
    rows.append((day, "P10", "in", "extra"))
df = pd.DataFrame(rows, columns=["day", "person_id", "event", "status"])
df["y_true"], df["y_pred"] = zip(*df["status"].map(CODING))
```

**One day: Wilson.** Each person appears once or twice, so the events are close to independent.

```python
day1 = df[df["day"] == 1]
r = binary_metric_ci(day1["y_true"], day1["y_pred"], "jaccard")
r.method                      # "wilson"
r.estimate                    # 0.869 (53 matches of 61 rows)
r.ci_lower, r.ci_upper        # 0.762, 0.932
```

**A week: pass `groups`.** The same 30 people appear 10 times each, and the errors come from the same 5 people every day.

```python
w = binary_metric_ci(df["y_true"], df["y_pred"], "jaccard", groups=df["person_id"], seed=7)
w.method                      # "bootstrap_percentile"
w.estimate                    # 0.869
w.ci_lower, w.ci_upper        # 0.762, 0.967
w.resampling_unit, w.n_groups # "group", 30
```

Wilson on the whole week would report **[0.826, 0.902]**, as if the 305 rows were 305 independent people. That interval is too narrow: a different 30 people could have fewer or more people the camera can't recognise.

## Parameters

| Parameter | Meaning |
|---|---|
| `y_true`, `y_pred` | True and predicted labels, one per row. |
| `metric` | `"accuracy"`, `"precision"`, `"recall"`, `"f1"`, `"specificity"`, `"npv"`, `"fpr"` or `"jaccard"` (TP ÷ (TP + FP + FN)). |
| `groups` | Optional. One group ID per row, for example the person. Each bootstrap draw samples whole groups with replacement. |
| `method` | `"wilson"` or `"bootstrap_percentile"`. Default: Wilson without `groups`, the bootstrap with `groups` and for F1. |
| `n_resamples` | Bootstrap resamples. Default 9,999. Not used by Wilson. |
| `seed` | Seed for the bootstrap. The seed actually used is recorded in the result. |
| `confidence` | Confidence level. Default 0.95. |
| `min_valid_ratio` | If fewer than this share of resamples define the metric, the interval is not reported (`LOW_VALID_RESAMPLES`). Default 0.9. |
| `pos_label` | The positive class. Default 1. |
| `return_distribution` | `True` keeps the bootstrap's resampled values in `result.distribution`, for example to draw a histogram. Default `False`. Needs the bootstrap: with Wilson it raises a `ValueError`. |

`groups` with `method="wilson"` gives the Wilson interval and ignores the groups, with the `GROUPS_IGNORED` warning. F1 with `method="wilson"` raises a `ValueError`, because F1 is not a share of events.

## Result

A `CIResult` with `estimate`, `ci_lower`, `ci_upper`, `method`, `n` and `warnings`.

- **Wilson:** `to_dict()` adds `successes` and `events` (for Jaccard: matches, and the rows that count). `n_resamples`, `n_valid` and `seed` are `None`.
- **Bootstrap:** `n_resamples`, `n_valid` and `seed` are set. `resampling_unit` is `"row"` or `"group"`, and `n_groups` is the number of groups.

| Situation | Result | Warning |
|---|---|---|
| No events (for Jaccard: no TP, FP or FN) | Estimate `None`, never 0 | `ZERO_DENOMINATOR` |
| Only one group | Estimate only; interval, `n_resamples` and `n_valid` are `None` | `SINGLE_PERSON` |
| Too few resamples define the metric | Estimate kept; interval `None` | `LOW_VALID_RESAMPLES` |
| Only one class in `y_true` (not for Jaccard, which never uses true negatives) | Computed as usual | `SINGLE_CLASS` |
| `groups` with `method="wilson"` | Wilson interval; the groups are ignored | `GROUPS_IGNORED` |

See [Warning codes](../getting-started/error-codes.md) for what to do in each case.

## Draw the bootstrap distribution

With `return_distribution=True`, `result.distribution` holds one value per resample (9,999 by default): the values the interval is taken from. The 2.5th and 97.5th percentiles of its finite values are `ci_lower` and `ci_upper`. A resample in which the metric is undefined is `NaN`; the finite values are `n_valid`. The array is not part of `to_dict()` or `to_json()`. With one group (`SINGLE_PERSON`) it is `None`.

```python
import matplotlib.pyplot as plt     # pip install "infer-ci[plot]"
import numpy as np

w = binary_metric_ci(df["y_true"], df["y_pred"], "jaccard", groups=df["person_id"],
                     seed=7, return_distribution=True)
values = w.distribution[np.isfinite(w.distribution)]
plt.hist(values, bins=40)
plt.axvline(w.estimate, color="black", label="estimate")
plt.axvline(w.ci_lower, linestyle="--", label="95% CI")
plt.axvline(w.ci_upper, linestyle="--")
plt.legend()
```

The line in the middle is the estimate on the real data, not the mean of the resamples. The two can differ, especially for skewed metrics near 0 or 1.

## How well the intervals hold

In a simulation of 30 people over 10 days (an entry and an exit each), where each person has their own match rate, the 95% intervals contained the true attendance accuracy in:

| Interval | Share of 1,000 runs |
|---|---|
| Person-level (`groups`) | 94.3% |
| Wilson | 85.7% |

With fewer people, even the person-level interval can be slightly too narrow: with about 20 persons it covered about 90% in our [coverage study](../research/benchmarks.md). Report the number of people next to the interval.

`compare_models(..., groups=...)` uses the same resampling for both models, so the B − A difference is paired by person.

## Jaccard rows without groups

The row-level bootstrap here (`method="bootstrap_percentile"` without `groups`) resamples every row, also true negatives (0, 0). `jaccard_score` with a bootstrap method resamples only the rows that count (TP, FP, FN). With true-negative rows the two intervals can differ: the estimate is the same, but each resample here has a different number of rows that count. Attendance rows have no true negatives (absent people produce no row), so both give the same interval there, up to the random draws.
