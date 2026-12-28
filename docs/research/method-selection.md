---
title: Method selection
---

# 🧭 Choosing a confidence-interval method

infer-ci does **not** choose a confidence-interval method for you based on your
data. Each function has a fixed default method, and you pick another one with the
`method` argument. This page lists the defaults as they are in the code, explains
when each method fits, and shows what to do for small samples, class imbalance and
repeated observations.

## Default method per metric

The default depends on **how you call the metric**. `MetricEvaluator.evaluate()`
uses one default for every metric; the metric functions each have their own.

!!! warning "`evaluate()` always defaults to `bootstrap_bca`"
    `MetricEvaluator.evaluate()` uses `method='bootstrap_bca'` with
    `n_resamples=9999` for every classification and regression metric, unless you
    pass `method`. It does not switch to Wilson, Takahashi or DeLong on its own.

    For classification, `evaluate()` accepts the proportion methods and the
    bootstrap methods, plus `method='takahashi'` for `f1`, `precision_takahashi`
    and `recall_takahashi`, and `method='delong'` for `auc`. `auc` accepts only
    `delong` and the bootstrap methods.

| Metric | Function | Default `method` | Other choices |
|---|---|---|---|
| accuracy, precision, recall, specificity, NPV, FPR, Jaccard | `accuracy_score`, `ppv_score`, `tpr_score`, `tnr_score`, `npv_score`, `fpr_score`, `jaccard_score` | `wilson` | `normal`, `agresti_coull`, `beta` (Clopper-Pearson), `jeffreys`, `binom_test`, bootstrap |
| F1 | `f1_score` | `takahashi` | bootstrap |
| precision, recall (macro/micro) | `precision_score`, `recall_score` | `takahashi` | bootstrap |
| ROC AUC | `roc_auc_score` | `delong` | bootstrap |
| All regression metrics | `mae`, `rmse`, `r2_score`, … | `bootstrap_bca` | `bootstrap_percentile`, `bootstrap_basic`, `jackknife` |
| Detection (mAP, mAP50, precision, recall) | `map`, `map50`, `precision`, `recall` | `bootstrap_percentile` | other bootstrap methods |
| Binary metrics (accuracy, precision, recall, F1, specificity, NPV, FPR, Jaccard), with or without `groups=` | `binary_metric_ci` | `wilson` without `groups`; `bootstrap_percentile` with `groups` and for F1 | the other of the two (F1 has no Wilson interval) |
| Mean, median or p95 of a number per row | `continuous_stat_ci` | percentile bootstrap (only); person-level with `groups` | — |
| Difference between two models | `compare_models` | paired percentile bootstrap (only) | — |
| FMR / FNMR | `verification_rate_ci` | person-level percentile bootstrap (only) | — |

Two defaults change with the data:

- **Binary precision and recall.** With 0/1 labels, `precision_score` and
  `recall_score` compute a single proportion, and `method='takahashi'` is replaced
  by `wilson`. The delta method would give the normal (Wald) interval, which covers
  badly for small samples and values near 0 or 1.
- **F1, and micro or macro averages.** `f1_score`, and `precision_score` and
  `recall_score` with a micro or macro average, use a delta-method interval. A method
  other than `takahashi` or a bootstrap method is ignored with a warning, and
  `result.method` is `takahashi`.

Labels are treated as binary only when they contain nothing but 0 and 1. Labels
such as `{1, 2}` or `"yes"/"no"` use micro averaging, unless you pass
`average=`, or pass `pos_label=` to `MetricEvaluator.evaluate()`, which maps the
positive class to 1 first.

All bootstrap functions use `n_resamples=9999` by default.

## When to use each method

| Method | What it is | Use it when | Avoid it when |
|---|---|---|---|
| **Wilson** (`wilson`) | Closed-form interval for one proportion (successes / trials) | The metric is a single proportion: accuracy, precision, recall, specificity, NPV, FPR, Jaccard. Good default, also for small samples and values near 0 or 1 [1] | The rows are not independent (see [repeated observations](#repeated-observations-groups)) |
| **Clopper-Pearson** (`beta`) | "Exact" interval from the binomial distribution | You need the coverage to be **at least** the nominal level, for example for a safety claim | You want the shortest interval: it is conservative and usually wider than Wilson [1] |
| **Takahashi** (`takahashi`) | Delta-method interval for F1, precision and recall with micro or macro averaging over several classes [2] | Multi-class F1/precision/recall and a fast, closed-form interval is enough | Very small samples or rare classes: a delta-method interval is symmetric and can be poor there; prefer bootstrap |
| **DeLong** (`delong`) | Closed-form variance of the ROC AUC [3] | ROC AUC with independent rows; fast even for large data | Repeated observations, or AUC very close to 1 with few positives |
| **Bootstrap** (`bootstrap_bca`, `bootstrap_percentile`, `bootstrap_basic`) | Resamples the data many times and reads the interval off the resampled values [4] | Metrics with no closed form (regression, detection, F1 differences between models); grouped data with `groups=` | Very small samples: the resamples can only reuse the few rows you have, and many resamples may leave the metric undefined |
| **Jackknife** (`jackknife`, regression only) | Leave-one-out estimate of the standard error | A quick check of a regression metric | As the main interval for non-smooth metrics such as the median absolute error |

The proportion methods (`normal`, `agresti_coull`, `jeffreys`, `binom_test`) are
also available. `normal` is the Wald interval, which is known to cover badly for
small samples and values near 0 or 1 [1]; it is kept for comparison only.

**Rule of thumb**

1. Is the metric a single proportion, and are the rows independent? → Wilson
   (Clopper-Pearson if you need a guaranteed minimum coverage).
2. Is it ROC AUC with independent rows? → DeLong.
3. Is it multi-class F1, precision or recall? → Takahashi, or bootstrap for small
   samples.
4. Do several rows come from the same person, patient or camera? → a function with
   `groups=` (see [repeated observations](#repeated-observations-groups)).
5. Anything else (regression, detection, model comparison) → bootstrap.

## Worked examples

Each example below runs as written on the current `dev` branch. The outputs are
checked by `tests/package/test_method_selection_examples.py`, so a code change that alters
them makes that test fail.

### Small samples

A model finds 9 of 10 positives. Recall is 0.90, but with only 10 positives the
interval must be wide.

```python
from infer_ci import tpr_score

y_true = [1] * 10
y_pred = [1] * 9 + [0]

for method in ["wilson", "beta", "normal"]:
    value, (lower, upper) = tpr_score(y_true, y_pred, method=method)
    print(f"{method:7s} recall={value:.2f}  95% CI=[{lower:.3f}, {upper:.3f}]")
```

```text
wilson  recall=0.90  95% CI=[0.596, 0.982]
beta    recall=0.90  95% CI=[0.555, 0.997]
normal  recall=0.90  95% CI=[0.714, 1.000]
```

- **Wilson** (the default) gives a wide, asymmetric interval: the data are
  compatible with a recall as low as about 0.6.
- **Clopper-Pearson** (`beta`) is wider still, because it guarantees at least 95%
  coverage.
- **Normal** (Wald) is too narrow at the bottom and runs past 1, so it is cut at
  1.000. Do not use it for small samples.

Test: `test_small_sample_recall` in `tests/package/test_method_selection_examples.py`.
Related: `tests/intervals/test_ci_bounds.py` checks that intervals stay inside [0, 1] for
small counts (`test_small_event_window_regression`, `test_clip_near_one`).

### Class imbalance

1,000 rows with only 20 positives. The model finds 15 of them and raises 10 false
alarms.

```python
import numpy as np
from infer_ci import accuracy_score, tpr_score

y_true = np.r_[np.ones(20, int), np.zeros(980, int)]
y_pred = np.r_[np.ones(15, int), np.zeros(5, int),     # 15 found, 5 missed
               np.ones(10, int), np.zeros(970, int)]   # 10 false alarms

acc, (lower, upper) = accuracy_score(y_true, y_pred)
print(f"accuracy {acc:.3f}  95% CI=[{lower:.3f}, {upper:.3f}]")
rec, (lower, upper) = tpr_score(y_true, y_pred)
print(f"recall   {rec:.3f}  95% CI=[{lower:.3f}, {upper:.3f}]")
```

```text
accuracy 0.985  95% CI=[0.975, 0.991]
recall   0.750  95% CI=[0.531, 0.888]
```

Accuracy uses all 1,000 rows, so its interval is narrow, but it mostly measures
the 980 negatives. Recall uses only the 20 positives, so its interval is much
wider. With imbalanced data, report the metric for the rare class and its
interval; a narrow accuracy interval does not mean the rare class is handled well.

When the rare class is never predicted, precision is undefined. infer-ci reports
this instead of returning 0:

```python
from infer_ci import binary_metric_ci

never_positive = np.zeros(1000, int)
result = binary_metric_ci(y_true, never_positive, "precision", seed=0)
print(result.estimate, result.ci_lower, result.ci_upper, result.warnings)
```

```text
None None None ['ZERO_DENOMINATOR']
```

Tests: `test_class_imbalance` and `test_never_positive_precision_is_undefined` in
`tests/package/test_method_selection_examples.py`. Related:
`test_rare_positives_give_low_valid_resamples_but_keep_estimates` in
`tests/package/test_compare_models.py`.

### Repeated observations (`groups=`)

Every method above assumes that the rows are **independent**. This fails when one
person, patient or camera gives several rows: rows from the same person tend to be
right or wrong together. Treating them as independent makes the interval too
narrow.

The fix is to resample whole persons (a cluster bootstrap). Pass one group ID per
row with `groups=`.

**Comparing two models.** 40 persons with 10 images each. Model B is worse than
model A, by a different amount for each person.

```python
import numpy as np
from infer_ci import compare_models

rng = np.random.default_rng(67)
persons = np.repeat(np.arange(40), 10)          # 40 persons, 10 images each
y_true = rng.integers(0, 2, 400)
gap = rng.normal(0.10, 0.20, 40)[persons]       # how much worse B is, per person
p_a = np.full(400, 0.85)
p_b = np.clip(p_a - gap, 0, 1)
u = rng.random(400)
pred_a = np.where(u < p_a, y_true, 1 - y_true)
pred_b = np.where(u < p_b, y_true, 1 - y_true)

for groups in (None, persons):
    d = compare_models(y_true, pred_a, pred_b, metric="accuracy",
                       seed=0, groups=groups).diff
    label = "persons" if groups is not None else "None"
    print(f"groups={label:7s}  B - A = {d.estimate:+.3f}  "
          f"95% CI=[{d.ci_lower:+.3f}, {d.ci_upper:+.3f}]")
```

```text
groups=None     B - A = -0.093  95% CI=[-0.130, -0.055]
groups=persons  B - A = -0.093  95% CI=[-0.157, -0.030]
```

The estimate is the same; only the interval changes. Resampling persons gives an
interval about 1.7 times wider, because the 400 images carry less information than
400 independent rows would.

**Face verification (FMR).** `verification_rate_ci` always resamples persons. 20
persons with 3 images each give 1,710 impostor pairs, but every person appears in
many of them.

```python
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint
from infer_ci import verification_rate_ci

rng = np.random.default_rng(67)
n_persons, images = 20, 3
person_effect = rng.normal(0, 0.5, n_persons)
rows = []
for a in range(n_persons):
    for b in range(a, n_persons):
        for i in range(images):
            for j in range(images):
                if a == b and i >= j:
                    continue
                if a == b:
                    score = 3 + rng.normal()                       # genuine pair
                else:
                    score = person_effect[a] + person_effect[b] + rng.normal()
                rows.append((a, b, score, a == b))
pairs = pd.DataFrame(rows, columns=["person_a_key", "person_b_key", "score", "same_person"])

r = verification_rate_ci(pairs, threshold=2.0, rate="FMR", seed=0)
info = r.to_dict()
print(f"FMR {r.estimate:.4f}  person-level 95% CI=[{r.ci_lower:.4f}, {r.ci_upper:.4f}]")
lower, upper = proportion_confint(info["n_errors"], info["n_pairs"], method="wilson")
print(f"pairs treated as independent (Wilson): [{lower:.4f}, {upper:.4f}]")
```

```text
FMR 0.0550  person-level 95% CI=[0.0182, 0.1080]
pairs treated as independent (Wilson): [0.0451, 0.0668]
```

The pair-level Wilson interval is about four times narrower and too optimistic: it
counts 1,710 pairs as 1,710 independent trials, although they come from only 20
persons.

For a single metric with repeated observations, pass `groups=` to
`MetricEvaluator.evaluate()`. It works for accuracy, precision, recall,
specificity, NPV, FPR, F1 and Jaccard, and for the regression metrics `mae`,
`mean_bia_dev`, `med_abs_err`, `p95_abs_err` and `median_err`; any other metric
raises a `ValueError`. The
call is passed on to `binary_metric_ci(..., groups=...)` or
`continuous_stat_ci(y_pred - y_true, ..., groups=...)`, which you can also call
directly. Leave `method` unset: with `groups`, `method='wilson'` ignores the
groups and adds `GROUPS_IGNORED`. For any other number per row (for example a
timing error in minutes), use `continuous_stat_ci(values, "mean", groups=...)`. To get several metrics from the same
resamples, use `bootstrap_binary_metrics(..., groups=...)` from
`infer_ci.classification.grouped`; it returns the intervals without warning codes.

Tests: `test_compare_models_groups_widen_interval` and
`test_verification_person_level_is_wider` in
`tests/package/test_method_selection_examples.py`. Related:
`test_groups_resample_whole_groups_and_stay_reproducible` in
`tests/package/test_compare_models.py`,
`test_person_level_interval_is_wider_than_pair_level` in
`tests/verification/test_verification.py` and
`test_grouped_binary_interval_reflects_repeated_observations` in
`tests/classification/test_grouped_binary_ci.py`.

## Limitations

- **No automatic choice.** infer-ci does not look at your sample size, class
  balance or grouping to pick a method. You choose the method; this page and the
  defaults table are the guide.
- **Independent rows are assumed** by Wilson, Clopper-Pearson, Takahashi, DeLong
  and the bootstrap without `groups=`. For repeated observations pass `groups=`
  to `MetricEvaluator.evaluate()` (8 classification and 5 regression metrics),
  `compare_models`, `binary_metric_ci` or `continuous_stat_ci`, or use
  `verification_rate_ci` for FMR and FNMR. AUC, the Takahashi metrics and the
  other regression metrics have no interval for repeated observations.
- **Coverage has been checked only for a few settings.** In the
  [coverage study](benchmarks.md#coverage-of-95-intervals-inf-86) (1,000 simulated
  samples per condition), 95% bootstrap intervals for F1 covered the true value in
  94.7% (n = 50) and 95.0% (n = 500) of samples. Person-level FMR intervals from
  `verification_rate_ci` covered it in only **90.1% with 20 persons** and 92.7%
  with 100 persons. With few persons, the interval was too low more often than too
  high (86 vs 13 misses with 20 persons), so the upper bound of a small FMR study
  should be read with care. Other metrics, methods and sample sizes have not been
  checked yet. See the [Benchmarks](benchmarks.md#results) page for the full
  results and limits of that study.
- **Delta-method intervals are symmetric.** Takahashi, binary F1 and DeLong
  intervals are symmetric around the estimate and are cut at 0 and 1. A bound of
  exactly 0 or 1 usually means the approximation is poor for these data; use a
  bootstrap or a proportion method instead.
- **Bootstrap with very small samples.** Many resamples can leave the metric
  undefined (for example a resample with no positives, or for R² a resample in
  which every `y_true` is the same). Then the grouped functions, AUC, R², adjusted
  R² and explained variance return no interval with `LOW_VALID_RESAMPLES`.
  `bootstrap_bca` also runs a jackknife over all rows, which is slow for large
  data.
- **Some regression metrics are undefined on some data.** `mape` raises an error
  when `y_true` contains 0, and R², adjusted R² and explained variance raise one
  when every `y_true` is the same.
- **A zero denominator differs between the direct functions.** `ppv_score` and
  `tpr_score` raise a `ValueError`. `npv_score`, `fpr_score` and `tnr_score`
  return a result with no value (`estimate` is `None`, NaN in the tuple) and the
  code `ZERO_DENOMINATOR`. Other direct functions (`f1_score`, `mae`, …) return a
  plain tuple without warning codes; call them through `evaluate()` to get the
  codes.

## Warning codes

`evaluate()` and the newer functions (`binary_metric_ci`, `continuous_stat_ci`,
`compare_models`, `verification_rate_ci`) return a result with a `warnings` list
and also emit an `InferCIWarning`. A code means the number needs care when you read
it.

| Code | Short meaning |
|---|---|
| `ZERO_DENOMINATOR` | The metric is undefined on these data (denominator 0); reported as `None`, not 0 |
| `LOW_VALID_RESAMPLES` | Too few resamples gave a defined value; no interval is reported |
| `ZERO_ERRORS` | No errors observed; the [0, 0] interval does not mean errors are impossible |
| `ALL_ERRORS` | Every trial was an error; usually a wrong threshold or wrong labels |
| `SINGLE_PERSON` | Only one person or group; a person-level interval cannot be computed |
| `SINGLE_CLASS` | Only one class in the true labels; check `pos_label` |
| `GROUPS_IGNORED` | `groups` was given with `method='wilson'`, so every row was treated as independent |
| `INTERVAL_UNDEFINED` | The value was computed, but the method gave no interval (for example `bootstrap_bca` on many equal values) |
| `VALUE_UNDEFINED` | The value could not be computed (for example missing values in the input) |
| `EMPTY_CLASS` | A class counts as 0 in a macro average because its denominator is zero (for example it is never predicted) |
| `JACKKNIFE_MEDIAN` | `med_abs_err` was called with `method='jackknife'`, whose interval is not reliable for a median; use a bootstrap method |

What to do for each code is on the
[Warning codes](../getting-started/error-codes.md) page.

## References

1. L. D. Brown, T. T. Cai and A. DasGupta (2001). Interval estimation for a
   binomial proportion. *Statistical Science* 16(2), 101–133.
2. K. Takahashi, K. Yamamoto, A. Kuchiba and T. Koyama (2022). Confidence interval
   for micro-averaged F1 and macro-averaged F1 scores. *Applied Intelligence* 52,
   4961–4972.
3. E. R. DeLong, D. M. DeLong and D. L. Clarke-Pearson (1988). Comparing the areas
   under two or more correlated receiver operating characteristic curves: a
   nonparametric approach. *Biometrics* 44(3), 837–845.
4. B. Efron and R. J. Tibshirani (1993). *An Introduction to the Bootstrap*.
   Chapman & Hall.
