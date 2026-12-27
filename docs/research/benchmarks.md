---
title: Benchmarks
---

# 📊 Benchmarks

## Coverage of 95% intervals (INF-86)

A 95% confidence interval should contain the true value in about 95% of repeated
experiments. This share is called **coverage**. This study checks coverage by
simulation: it draws many new samples from a model whose true value is known,
computes an interval on each sample with infer-ci, and counts how often the
interval contains the true value.

The conditions were **pre-registered** on INF-86 before the first full run, and
they were not changed after seeing the results. The 92–98% band below is a
check, not a target: results outside it are reported as they came out.

### Pre-registered conditions

| | F1 | FMR |
|---|---|---|
| Function | `bootstrap_binary_metrics` (percentile bootstrap) | `verification_rate_ci` (person-level percentile bootstrap) |
| Model | 0/1 labels with prevalence 0.3, sensitivity 0.8, specificity 0.9 | 3 images per person; an impostor pair of persons *a* and *b* scores u<sub>a</sub> + u<sub>b</sub> + e, with person effects u ~ N(0, 0.5²) and noise e ~ N(0, 1) |
| True value | F1 = 0.7869 | FMR = 0.05 at threshold 2.0145 |
| Small sample | n = 50 | 20 persons (1,710 impostor pairs) |
| Moderate sample | n = 500 | 100 persons (44,550 impostor pairs) |

For every condition: 1,000 new samples, and on each sample a 95% interval with
`n_resamples = 1999`. This is fewer than the default of 9,999 for a single
interval, to keep the study fast. A null interval counts as not covering.
With 1,000 runs, the Monte Carlo standard error (MC SE) of a coverage near 95%
is about 0.7 percentage points.

### Results

| Condition | Coverage | MC SE | Mean width | Null | Warnings | True value below / above the interval |
|---|---|---|---|---|---|---|
| F1, n = 50 | **94.7%** | 0.7 | 0.341 | 0% | 0% | 28 / 25 |
| F1, n = 500 | **95.0%** | 0.7 | 0.102 | 0% | 0% | 26 / 24 |
| FMR, 20 persons | **90.1%** | 0.9 | 0.077 | 0% | 0% | 13 / 86 |
| FMR, 100 persons | **92.7%** | 0.8 | 0.036 | 0% | 0% | 15 / 58 |

| Condition | Mean estimate | Median estimate | Skewness |
|---|---|---|---|
| F1, n = 50 | 0.7770 | 0.7857 | −0.71 |
| F1, n = 500 | 0.7856 | 0.7873 | −0.20 |
| FMR, 20 persons | 0.0497 | 0.0462 | 1.03 |
| FMR, 100 persons | 0.0498 | 0.0494 | 0.30 |

### Interpretation

- **F1:** coverage is close to 95% at both sample sizes, and the misses are
  balanced on both sides. The F1 intervals can be read at face value in these
  settings.
- **FMR:** coverage is below the check band with 20 persons (90.1%) and at its
  lower edge with 100 persons (92.7%). The misses are mostly on one side: the
  true FMR is above the interval in 86 of 99 misses with 20 persons. So with
  few persons, the FMR interval tends to be **too narrow and too low**.
- The FMR estimate itself is unbiased (mean 0.0497 for a true 0.05), but with
  20 persons its distribution is right-skewed. A likely reason for the low
  coverage is that the person-level percentile bootstrap does not capture this
  skew with few persons. This is a hypothesis, not tested in this study.

**In practice:** with fewer than about 100 persons, treat an FMR interval as a
lower bound on the uncertainty, and report the number of persons with it.

### Limitations

- One model per metric, two sample sizes, and one confidence level (95%).
- `n_resamples = 1999` per interval, not the default 9,999.
- Only the percentile bootstrap. Other methods (for example BCa) were not
  compared here.

### Reproduce

```bash
python benchmarks/coverage_simulation.py --runs 1000 --n-resamples 1999 --out coverage_results
```

The script is seeded (base seed 86), so the same arguments give the same
results. It writes `runs.csv` (one row per run), `summary.csv` and `info.json`
(versions, seeds and run time). `tests/package/test_coverage_simulation.py` checks that
the data generators give the pre-registered true values.

Environment of the results above: infer-ci 0.3.0rc1 (`dev` at `cb379d0`),
NumPy 2.5.5, Python 3.13.18, Linux x86_64; 96 s in total.
