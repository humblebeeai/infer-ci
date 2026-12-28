---
title: Repeated people
---

# Repeated people: use `groups`

If the same person, patient, machine or image appears in many rows, pass `groups` with one ID per row. Otherwise the interval treats every row as a new, independent case, and it comes out too narrow.

## When it matters

| Data | Rows | Independent units | Use |
|---|---|---|---|
| One day of attendance, one entry and one exit per person | 60 | about 60 | Wilson (the default) |
| A week of attendance for the same 30 people | 300 | **30** | `groups=person_id` |
| Face verification pairs | thousands | the persons in the pairs | `verification_rate_ci` (resamples persons already) |
| Several images per patient | many | the patients | `groups=patient_id` |

Errors often stick to people: someone the camera recognises badly is missed most days, not at random. Then 300 rows carry much less information than 300 independent people.

## What changes

```python
from infer_ci import binary_metric_ci

binary_metric_ci(y_true, y_pred, "jaccard")                          # every row independent
binary_metric_ci(y_true, y_pred, "jaccard", groups=person_id, seed=7)  # resamples people
```

The estimate stays the same; only the interval changes. In the [attendance example](../api-docs/binary_metric_ci.md), a week of data from 30 people gives 0.869 either way, but [0.826, 0.902] when every row counts as independent and [0.762, 0.967] when people are resampled.

## Through `evaluate()`

`MetricEvaluator.evaluate()` takes the same `groups` argument, so you do not need a different function when people repeat:

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()
evaluator.evaluate(y_true, y_pred, task="classification", metric="jaccard", groups=person_id, seed=7)
evaluator.evaluate(y_true, y_pred, task="regression", metric="mae", groups=person_id, seed=7)
```

It works for `accuracy`, `precision`, `recall`, `specificity`, `npv`, `fpr`, `f1` and `jaccard`, and for `mae`, `mean_bia_dev`, `med_abs_err`, `p95_abs_err` and `median_err`. Any other metric raises an error with `groups`. See [MetricEvaluator](../api-docs/MetricEvaluator.md#repeated-observations-groups).

## How many groups you need

The interval resamples groups, so it needs several of them:

- **One group:** no interval, with the `SINGLE_PERSON` warning.
- **Fewer than about 20–30 groups:** the interval is wide, and it can still be slightly too narrow (about 90% coverage with 20 persons in our [coverage study](../research/benchmarks.md)).

Always report the number of groups (`n_groups` in the result) next to the interval.

## Numbers per row: `continuous_stat_ci`

The same applies to a number per row, such as the timing error of each attendance event in minutes. [`continuous_stat_ci`](../api-docs/continuous_stat_ci.md) gives the mean, the mean of absolute values, the median or the 95th percentile, and resamples whole people with `groups`:

```python
from infer_ci import continuous_stat_ci

continuous_stat_ci(gap_minutes, "mean_abs", groups=person_id, seed=7)
```
