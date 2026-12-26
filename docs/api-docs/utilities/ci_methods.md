# Confidence Interval Methods

infer-ci provides resampling methods for calculating confidence intervals.

## Bootstrap methods

The following bootstrap methods are supported by `bootstrap_ci`:

- `bootstrap_bca`: Bias-corrected and accelerated bootstrap.
- `bootstrap_percentile`: Percentile bootstrap.
- `bootstrap_basic`: Basic bootstrap.

The default method is `bootstrap_bca`.

## Jackknife method

The `jackknife_ci` function calculates an interval using leave-one-out
resampling and a t-distribution.

## API Reference

::: infer_ci.intervals.bootstrap.bootstrap_ci

::: infer_ci.intervals.bootstrap.jackknife_ci
