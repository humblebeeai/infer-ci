---
title: continuous_stat_ci
---

# continuous_stat_ci

A statistic of one numeric value per row (mean, mean of absolute values, median, or 95th percentile) with a bootstrap confidence interval:

- **without `groups`:** every row is resampled on its own. Right when the rows are independent, for example one value per person.
- **with `groups`:** whole groups are resampled. Right when the same person, machine or site appears in many rows, for example over a week or a month.

```python
from infer_ci import continuous_stat_ci

r = continuous_stat_ci(values, "mean_abs", groups=person_id, seed=7)
r.estimate, r.ci_lower, r.ci_upper, r.n_groups
```

## Example: attendance timing error

The timing error of an attendance event is the system time minus the real time, in minutes: plus means the system logged the event later. Only events that the system recorded and that really happened have a timing error.

The data below has 30 people over 10 days, one event each per day.
- 3 people are often logged late, by 10 to 60 minutes.
- 5 people have small timing noise.
- Everyone else is logged on time.

79% of the errors are exactly 0.

```python
import numpy as np
import pandas as pd
from infer_ci import continuous_stat_ci

rng = np.random.default_rng(1)
rows = []
for p in range(30):
    for day in range(10):
        if p < 3:
            gap = rng.integers(10, 60) if rng.random() < 0.7 else 0
        elif p < 8:
            gap = rng.integers(-2, 3)
        else:
            gap = 0
        rows.append((f"P{p:02d}", day, int(gap)))
df = pd.DataFrame(rows, columns=["person_id", "day", "gap"])
```

**A month: pass `groups`.** The large errors come from the same 3 people every day.

```python
continuous_stat_ci(df.gap, "mean_abs", groups=df.person_id, seed=7)   # 2.71 [0.24, 5.40]
continuous_stat_ci(df.gap, "mean", groups=df.person_id, seed=7)       # 2.56 [0.07, 5.17]
continuous_stat_ci(df.gap, "p95_abs", groups=df.person_id, seed=7)    # 23.4 [2.0, 46.05]
```

Resampling rows would report the average error as 2.71 [1.66, 3.86], as if the 300 rows were 300 independent people. That interval is too narrow: a different set of people could include more or fewer of those who are logged late.

**One day: no `groups`.** Each person has one event a day, so the rows are already independent:

```python
day1 = df[df.day == 0]
continuous_stat_ci(day1.gap, "mean_abs", seed=7)    # 4.90 [0.20, 10.00]
```

## Parameters

| Parameter | Meaning |
|---|---|
| `values` | One number per row. Missing or infinite values, booleans and text raise a `ValueError`. |
| `statistic` | `"mean"`, `"mean_abs"`, `"median"`, `"median_abs"` or `"p95_abs"` (see below). Default `"mean"`. |
| `groups` | Optional. One group ID per row, for example the person. Each bootstrap draw samples whole groups with replacement. |
| `n_resamples` | Bootstrap resamples. Default 9,999. |
| `seed` | Seed for the bootstrap. The seed actually used is recorded in the result. |
| `confidence` | Confidence level. Default 0.95. |
| `min_valid_ratio` | If fewer than this share of resamples give a value, the interval is not reported (`LOW_VALID_RESAMPLES`). Default 0.9. |
| `chunk_size` | How many resamples are computed at once. Smaller uses less memory; the result is the same. Default: chosen from the data size. |
| `return_distribution` | `True` keeps the resampled values in `result.distribution`, for example to draw a histogram. Default `False`. |

| `statistic` | Value | Timing-error name |
|---|---|---|
| `"mean"` | Mean of the values | Average offset |
| `"mean_abs"` | Mean of the absolute values | Average difference |
| `"median"` | Median of the values | |
| `"median_abs"` | Median of the absolute values | |
| `"p95_abs"` | 95th percentile of the absolute values: 95% of the values are this close to 0 or closer | |

The quantiles use numpy's `"linear"` method.

**Large data.** `"mean"` and `"mean_abs"` are fast at any size. `"median"`, `"median_abs"` and `"p95_abs"` work on every row of every resample, so they take longer: on 200,000 rows with the default 9,999 resamples, about 30 seconds (the mean takes 0.1 s). A month of attendance (a few thousand rows) takes well under a second. On large data, try `n_resamples=999` first (ten times faster), and use the default for the final numbers.

## Result

A `CIResult` with:
- `estimate`, `ci_lower`, `ci_upper`, `method` (`"bootstrap_percentile"`);
- `n`, `n_resamples`, `n_valid`, `seed` and `warnings`;
- `resampling_unit`: `"row"` or `"group"`;
- `n_groups`: the number of groups.

`to_dict()` gives the JSON. With `return_distribution=True`, `distribution` holds one value per resample: the values the interval is taken from (their 2.5th and 97.5th percentiles are `ci_lower` and `ci_upper`). It is not part of `to_dict()`, and it is `None` with one group. [binary_metric_ci](binary_metric_ci.md#draw-the-bootstrap-distribution) shows how to draw it.

| Situation | Result | Warning |
|---|---|---|
| Only one group | Estimate only; interval, `n_resamples` and `n_valid` are `None` | `SINGLE_PERSON` |
| Too few resamples give a value | Estimate kept; interval `None` | `LOW_VALID_RESAMPLES` |

`"mean"` and `"mean_abs"` give the same estimate as `mean_bia_dev` and [`mae`](regression/mae.md) on the real and the system values. Those functions resample rows only and default to a BCa interval. Use `continuous_stat_ci` when the same people repeat.

**Through `evaluate()`.** With a real and a predicted value per row, the same statistics of `y_pred - y_true` are regression metrics of [`MetricEvaluator.evaluate()`](MetricEvaluator.md), with and without `groups`:

| Statistic | Metric in `evaluate()` |
|---|---|
| `"mean"` | `mean_bia_dev` |
| `"mean_abs"` | `mae` |
| `"median"` | `median_err` |
| `"median_abs"` | `med_abs_err` |
| `"p95_abs"` | `p95_abs_err` |

`median_err` and `p95_abs_err` always give the same result as `continuous_stat_ci`. The other three do so with `groups`; without it they keep their own default, a BCa interval.

See [Repeated people](../getting-started/repeated-people.md) for when to pass `groups`.
