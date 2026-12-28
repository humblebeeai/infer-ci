# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-29

One way to call every metric: `MetricEvaluator().evaluate()` covers all classification, regression and object detection metrics. For classification and regression it returns a result with named fields, which still works as the tuple of 0.3.0, and `groups=` handles data in which the same people repeat (13 metrics). Install it with `pip install -U infer-ci`.

Compared with 0.4.0rc2 it has the three fixes under "Fixed". The two release candidates below have the full list of the other changes.

### Upgrading from 0.3.0
These are the changes most likely to affect existing code. The sections "Upgrading from 0.3.0" of the release candidates below have the details and the smaller changes.

- **Imports:** the old module paths, such as `infer_ci.methods` and `infer_ci.binary_metrics`, are gone. Import from the package: `from infer_ci import bootstrap_ci, accuracy_score`.
- **Object detection:** `map` and `map50` are lower, and now agree with the official COCO tool. Do not compare them with values from an older version.
- **`compute_ci=False` in `evaluate()`** returns a result without an interval, not a plain number. Use `result.estimate`.
- **NPV, FPR and specificity** have no value when their denominator is 0: `result.estimate` is `None` (NaN in the tuple), with the warning `ZERO_DENOMINATOR`. Before, the value was 0.0.
- **MAPE** raises an error when `y_true` contains 0. **R², adjusted R² and explained variance** raise an error when every `y_true` is the same. Before, they returned a meaningless number.
- **F1, precision and recall with `average="micro"` or `"macro"`** are corrected for labels that are not 0, 1, ..., K-1.
- **Wrong input** raises a `ValueError`: `y_true` and `y_pred` of different lengths, a `confidence_level` that is not between 0 and 1, and an unknown `method`. Before, some of these returned a wrong number, and others raised an `AssertionError`.
- **Unknown arguments**, such as the misspelled `n_resample=`, give a `FutureWarning`. The next release will raise a `TypeError`.

### Fixed
- `roc_auc_score` raises a `ValueError` when a score in `y_pred` is missing (NaN). With `method="delong"`, its default, it never finished.
- AUC with a bootstrap method, the default in `evaluate()`, has an interval when one class is rare. A resample that holds only one class has no AUC and is now left out; one such resample was enough to lose the whole interval. If fewer than 90% of the resamples are usable, there is still no interval, and the warning is `LOW_VALID_RESAMPLES`. Intervals that existed before do not change.
- The detection metrics raise a `ValueError` for a label file that does not have 5 columns. A file with outlines (segmentation labels) could be read as false boxes, which gave a wrong score without an error.

## [0.4.0rc2] - 2026-12-28

Second release candidate of 0.4.0. Install it from the GitHub tag: `pip install "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.4.0rc2.tar.gz"`. PyPI 0.4.0 follows (INF-118).

It corrects the mAP of object detection. Everything else is as in 0.4.0rc1, below.

### Upgrading from 0.3.0
- **BREAKING: `map` and `map50` for object detection are lower, and now correct.** Up to 0.4.0rc1 (0.3.0 included) they also counted objects that the model never found. With YOLOv8n on COCO128, compared with the official COCO tool:

  | `conf` in `model.predict()` | Old mAP | New mAP | Official COCO tool |
  |---|---|---|---|
  | 0.25 (the default) | 0.494 | 0.376 | 0.376 |
  | 0.1 | 0.487 | 0.414 | 0.414 |
  | 0.001 | 0.446 | 0.444 | 0.444 |

  The intervals move with the values. Do not compare a new mAP with one from an older version: compute the old one again. Use a low `conf`, such as 0.001, for mAP. `precision` and `recall` do not change.

### Fixed
- `map` and `map50` use the average precision as COCO defines it: a recall level that the detections never reach counts as 0. The old formula drew a straight line from the last detection to 0. A perfect result is now 1.0, not 0.995.
- `notebooks/example_detection.ipynb` runs from start to end. It looked for the images in the wrong folder and unpacked two values where `plot=True` returns three.
- The first example of the object detection guide unpacks the three values that `plot=True` returns.

## [0.4.0rc1] - 2026-12-27

First release candidate of 0.4.0. Install it from the GitHub tag: `pip install "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.4.0rc1.tar.gz"`. PyPI 0.4.0 follows (INF-118).

In short: every classification and regression metric is called through `evaluate()`, which returns a result with named fields and takes `groups=` for data in which the same people repeat. Read "Upgrading from 0.3.0" first if you use 0.3.0.

### Upgrading from 0.3.0
- **BREAKING: the modules were reorganised, and the old module paths are gone.** `from infer_ci import ...` works as before for every function, and is the import to use: it is the public interface, and it will not change when files move. An import from an old module path raises `ModuleNotFoundError`; change it to the top-level import, or to the new path (INF-121):

  | Old module | Functions | New module |
  |---|---|---|
  | `infer_ci.binary_metrics` | `accuracy_score`, `ppv_score`, `npv_score`, `tpr_score`, `fpr_score`, `tnr_score`, `jaccard_score` | `infer_ci.classification` |
  | `infer_ci.takahashi_methods` | `precision_score`, `recall_score`, `f1_score` | `infer_ci.classification` |
  | `infer_ci.auc` | `roc_auc_score` | `infer_ci.classification` |
  | `infer_ci.classification_report` | `classification_report_with_ci` | `infer_ci.classification` |
  | `infer_ci.grouped_metrics` | `binary_metric_ci` | `infer_ci.classification` |
  | `infer_ci.regression_metrics` | `mae`, `mse`, `rmse`, `r2_score` and the other regression functions | `infer_ci.regression` |
  | `infer_ci.continuous_stats` | `continuous_stat_ci` | `infer_ci.regression` |
  | `infer_ci.object_detection_metrics` | `map`, `map50`, `precision`, `recall` | `infer_ci.detection` |
  | `infer_ci.verification` | `verification_rate_ci` | `infer_ci.verification` (unchanged) |
  | `infer_ci.comparison` | `compare_models` | `infer_ci.comparison` (unchanged) |
  | `infer_ci.methods` | `bootstrap_ci`, `jackknife_ci` | `infer_ci.intervals.bootstrap`, or `from infer_ci import bootstrap_ci` |
  | `infer_ci.bootstrap_engine` | the vectorized bootstrap | `infer_ci.intervals.bootstrap` |
  | `infer_ci.delong` | the DeLong variance | `infer_ci.intervals.delong` |
  | `infer_ci.utils` | `binarize_labels`, `get_positive_negative_counts` | `from infer_ci import binarize_labels, get_positive_negative_counts` |

  The names `methods` and `utils` are no longer exported from `infer_ci`; they were modules, not functions. Modules whose name starts with an underscore (`infer_ci._validation`, `infer_ci._registry`, `_formulas`, `_shared`) are internal and can change in any release.
- `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()` return a `CIResult` for classification and regression. A `CIResult` is a tuple with named fields: it is the tuple `(value, (lower, upper))` that 0.3.0 returned, so code that unpacks it, indexes it, compares it, sorts it, hashes it, checks `isinstance(result, tuple)` or passes it to `json.dumps()` keeps working. The numbers in the tuple are `numpy.float64` (in 0.3.0 the value was, and the bounds were for the bootstrap methods).
- **BREAKING**: with `compute_ci=False` these three calls return a `CIResult` without an interval, and nothing is resampled. Read `result.estimate` or call `float(result)`. What 0.3.0 returned for this call depended on the metric and the method:
  - a plain number, for the regression metrics, `auc` and `jaccard`, and for any classification metric with a formula method such as `wilson`. `f"{result:.3f}"`, `round(result, 3)`, `float(result)` and comparison with a number (`result > 0.5`) still work, on the estimate. Arithmetic (`result + 1`, `result * 100`), `np.mean([result, ...])` and `isinstance(result, float)` do not; use `result.estimate`.
  - the value **and an interval**, for `accuracy`, `precision`, `recall`, `specificity`, `npv`, `fpr`, `f1`, `precision_takahashi` and `recall_takahashi` with a bootstrap method, which is the default: 0.3.0 ignored `compute_ci=False` there and ran the bootstrap. Now the bounds are `None` (NaN in the tuple), and with `plot=True` no plot is drawn and a `UserWarning` says so. Drop `compute_ci=False` to get the interval.
  - The metric functions, such as `accuracy_score(..., compute_ci=False)`, are unchanged.
- An `evaluate()` call without a seed is still repeatable after `np.random.seed(...)`, but its interval is not the one 0.3.0 gave for the same global seed: the seed of the run is now drawn from numpy's global generator and recorded in `result.seed`, where 0.3.0 used the global generator directly. A call with `seed=` or `random_state=` gives the same interval as in 0.3.0.
- `get_available_metrics("regression")` has two new names, `p95_abs_err` and `median_err`, which take only `method="bootstrap_percentile"` and no `plot=True`. A loop over every regression metric that passes another `method`, `plot=True` or a random generator as `random_state` now raises a `ValueError` at these two; skip them in such a loop. A loop with the default method, with or without an integer seed, needs no change.
- **BREAKING**: `mape` raises a `ValueError` when `y_true` contains 0, and `r2_score`, `adjusted_r2_score` and `exp_var_score` raise a `ValueError` when every value in `y_true` is the same. The metrics are undefined there. Up to 0.3.0 they returned a number made by a `1e-15` in the denominator: `8333333333333334.0` for a MAPE, about `-7e15` for an R² (INF-105). Through `evaluate()` the error is the usual `RuntimeError("Error computing mape with method ...")`. Check the data before the call, or use `sym_mean_abs_per_error` or `mae` for data with zeros.
  - R² on constant `y_true` with a perfect prediction returned 1.0 and now raises too: the value is 0 divided by 0.
- A regression value that could not be computed (NaN or infinite, for example from missing values in the input) is `None` in the result and NaN in the tuple, with the warning `VALUE_UNDEFINED`. In 0.3.0 it was `nan` or `inf` without a warning.
- Results of `binary_metric_ci()`, `continuous_stat_ci()`, `verification_rate_ci()` and `compare_models()` are tuples too. Libraries that treat a tuple as a row of values now do so with these results: `np.array([result_a, result_b])` raises a `ValueError` (it made an array of two objects in 0.3.0), and `pd.DataFrame([result_a, result_b])` can give the two tuple items as columns, depending on the pandas version, where 0.3.0 gave one column per field. Use `pd.DataFrame([r.to_dict() for r in results])`, which gives the named columns in every version.
- `result.estimate`, `result.ci_lower`, `result.ci_upper` and `result.extra` cannot be assigned on a `CIResult`; use `dataclasses.replace(result, estimate=...)`.
- **BREAKING**: `npv_score`, `fpr_score` and `tnr_score`, and `evaluate()` with `metric="npv"`, `"fpr"` or `"specificity"`, return no value when the denominator is 0 on the full data (no negative predictions for NPV, no negative labels for FPR and specificity). 0.3.0 returned 0.0 with a `FutureWarning` that announced this change. Now the result is a `CIResult` with `estimate`, `ci_lower` and `ci_upper` set to `None` and `warnings == ["ZERO_DENOMINATOR"]`, and a `ZERO_DENOMINATOR` warning (an `InferCIWarning`) is emitted in place of the `FutureWarning` (INF-108).
  - `value, (lower, upper) = npv_score(...)` still unpacks; the three numbers are NaN. Code that tested `value == 0.0` for this case must test `result.estimate is None` or `math.isnan(value)`.
  - A direct call with `compute_ci=False` returns NaN, a plain number as before.
  - With a bootstrap method nothing is resampled; 0.3.0 returned the interval `[0.0, 0.0]` there.
  - `ppv_score` and `tpr_score` raise a `ValueError` for a zero denominator, as before.
- Precision, NPV, recall, FPR and specificity (`ppv_score`, `npv_score`, `tpr_score`, `fpr_score`, `tnr_score`, and the same metrics in `evaluate()`) are exact, so their values change after about the 8th digit: 25 of 25 is `1.0`, not `0.999999996`. Wilson and the other formula intervals do not change. Bootstrap intervals change in the same late digits, with two exceptions for `bootstrap_bca`: an interval can move by more (in our check, one bound of 15 moved in the 4th digit), and a perfect score has no interval. See "Changed" below.
- **BREAKING**: `confidence_level` must be a number between 0 and 1, both excluded, in every function; anything else raises a `ValueError` (a `TypeError` if it is not a number). In 0.3.0 `confidence_level=95` gave no interval or an `AssertionError`, depending on the function, and 0 and 1 gave an interval of no width, the whole range, or none. `evaluate()` raises this error directly, not as a `RuntimeError` (INF-122).
- Wrong input that raised an `AssertionError` raises a `ValueError`: an unknown `method` or `average`, labels outside 0 and 1, and AUC labels that are not 0 and 1. Change `except AssertionError` to `except ValueError`. Through `evaluate()` these stay a `RuntimeError` (INF-122).
- **BREAKING**: `y_true` and `y_pred` with a different number of rows raise a `ValueError` in every classification and regression function. Up to 0.3.0 an input with one row was compared with every row of the other, and some functions returned a number: `accuracy_score([1, 1, 0], [1])` gave 2.0. For a constant baseline pass a plain number, which still works (`mae(y, y.mean(), compute_ci=False)`), or `np.full(len(y), value)` (INF-124).
- **BREAKING**: `f1_score`, and `precision_score` and `recall_score` with a micro or macro average, raise a `ValueError` for a `method` that does not exist, as the other metrics do. Up to 0.3.0 a misspelled name was ignored and the delta method was used. A method that exists but is not used there, such as `wilson`, still gives the delta-method interval, now with a `UserWarning` (binary F1 already warned) (INF-124).
- `classification_report_with_ci()` can have more rows and NaN cells: see "Fixed" (INF-124).
- A `bootstrap_bca` interval for `mape` and `sym_mean_abs_per_error` can move on very small data, because the `1e-15` in the denominator is gone. In our checks one MAPE bound moved from 3.18 to 3.13 on 5 rows, and one SMAPE bound from 5.46 to 5.79 on 4 rows.

### Changed
- The library is organised by task, with one file per metric: `classification/`, `regression/`, `detection/` and `verification/` hold the metrics; `intervals/` holds the interval methods (`proportion`, `takahashi`, `delong`, `bootstrap`); `_validation` holds the input checks; `_registry` is one table that describes every metric of `evaluate()`. Each metric formula is written once: the eight binary metrics are one table (`BINARY_FORMULAS`) that the metric functions, `binary_metric_ci()`, `groups=` and `compare_models()` all use, and the mean, median and 95th-percentile statistics behind `mae`, `mean_bia_dev`, `med_abs_err`, `p95_abs_err`, `median_err` and `continuous_stat_ci()` are one function. Up to 0.3.0 eleven metrics were written twice. Function names, arguments and results do not change (INF-121).
- `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()` return a `CIResult` for classification and regression tasks, with `estimate`, `ci_lower`, `ci_upper`, `method`, `confidence`, `n`, `n_resamples`, `seed`, `warnings` and `metric`, and `to_dict()` / `to_json()`. Detection tasks return what they returned before. With `compute_ci=False` the result holds the estimate only (`ci_lower`, `ci_upper` and `method` are `None`) and nothing is resampled, whatever the method (INF-113, INF-120).
- A `CIResult` is a subclass of `tuple`: it is `(estimate, (ci_lower, ci_upper))` and also has the named fields. Everything a tuple does works (unpacking, indexing, `len()`, `==`, `<`, `sorted()`, `hash()`, `+`, `%` formatting, `match`, `isinstance(result, tuple)`, `json.dumps()`), and where a tuple has no meaning of its own the result acts as its estimate: `float(result)`, `round(result, 3)`, a format specification such as `f"{result:.3f}"`, and comparison with a number such as `result > 0.5`. The numbers in the tuple are `numpy.float64`, so a bound printed on its own shows as `np.float64(0.65)` with numpy 2, as bootstrap bounds did in 0.3.0; format it or call `float()` for a plain number. Two results are equal when all their fields are equal. `pickle`, `copy` and `dataclasses.replace()` keep both parts. The tuple is fixed when the result is created, so the fields it is built from cannot be assigned afterwards (INF-120). This applies to every `CIResult`, also from `binary_metric_ci()`, `continuous_stat_ci()`, `verification_rate_ci()` and the three results of `compare_models()`. In this tuple form an undefined value is NaN, so code written for the tuple can still format and test it as a number; the named fields, `to_dict()` and `to_json()` keep `None` / `null`, while `json.dumps(result)` writes the tuple and so writes `NaN`, as it did in 0.3.0. With `plot=True` and a saved plot the tuple form has the plot path as a third item, as before, and the path is also in `result.extra["plot_path"]` (INF-113).
- `CIResult.method` can be `None`, for a result without an interval.
- The default of `method` in `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()` is `None`, not the text `'bootstrap_bca'`. Without `groups=` it still means `bootstrap_bca`, so results do not change (INF-114).
- `ppv_score`, `npv_score`, `tpr_score`, `fpr_score` and `tnr_score` divide by the real denominator. Up to 0.3.0 they added `1e-7` to it, so 25 of 25 gave `0.999999996` and 2 of 3 gave `0.66666664`; now they give `1.0` and `2/3`, the same values as `binary_metric_ci()`. This is the change announced under "Deprecated" in 0.3.0. What it means for intervals (INF-109):
  - Wilson and the other formula intervals are computed from the counts and do not change.
  - `bootstrap_percentile` and `bootstrap_basic` intervals change after about the 8th digit.
  - `bootstrap_bca` intervals can change by more. Resamples with the same ratio but different counts (10 of 20 and 12 of 24) were unequal by a hair and are now equal, which changes the BCa correction. In our check on 60 rows, one of 15 BCa bounds moved in the 4th digit (0.86458 to 0.86486).
  - `bootstrap_bca` on a perfect score (every resample equal) has no interval: `evaluate()` returns `None` bounds with `INTERVAL_UNDEFINED`, and a direct call returns NaN bounds. Up to 0.3.0 it returned an interval about two billionths wide, such as `[0.9999999944, 0.9999999969]`, which the `1e-7` produced. This is what `accuracy` already does on all-correct data. Use `wilson` or `bootstrap_percentile` there.
  - On the full data, `ppv_score` and `tpr_score` still raise a `ValueError` for a zero denominator; `npv_score`, `fpr_score` and `tnr_score` return no value (see "Upgrading from 0.3.0"). A bootstrap resample with a zero denominator scores 0.0, now as a written rule and not as a side effect of the `1e-7`.
- An unknown keyword argument, such as the misspelled `n_resample=`, gives a `FutureWarning` where it was silently ignored, and **will raise a `TypeError` in the next release**. Where it already raised a `TypeError`, it still does. An argument that another metric uses is accepted without a warning (INF-122).

### Added
- `seed=` in every metric function, with the same meaning as `random_state=`. In 0.3.0 `f1_score` and the regression functions ignored it, and the other classification functions raised a `TypeError` with a bootstrap method. Passing both raises a `ValueError` (INF-122).
- `bootstrap_ci(..., drop_undefined=True)` leaves out resamples on which the metric is NaN and computes the interval from the others, with `min_valid_ratio` (default 0.9) as the share that must be defined. The regression metrics use it. The default (`False`) is the behaviour of 0.3.0.
- `pos_label=` in `f1_score`, `precision_score`, `recall_score` and `roc_auc_score`. Up to 0.3.0 `f1_score` accepted it and ignored it (so `pos_label=0` returned the F1 of class 1), `precision_score` and `recall_score` raised a `TypeError` with a bootstrap method, and `roc_auc_score` ignored it or raised. Now the labels are mapped to 0 and 1 first, as `ppv_score` and `tpr_score` do, and `evaluate(..., metric="auc", pos_label=...)` works.
- Warning code `EMPTY_CLASS`: in macro precision or recall a class has a zero denominator and counts as 0 (see Fixed). `evaluate()` records the code in `result.warnings`.
- Warning code `JACKKNIFE_MEDIAN`: `med_abs_err` with `method="jackknife"` warns that the interval is not reliable. The result is the same as in 0.3.0. In our simulations that 95% interval contained the true value in 72% of the runs with 200 rows and in 15% with 201 rows; the default `bootstrap_bca` is not affected.
- `groups=` in `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()`: one group ID per row, for example the person. The bootstrap draws whole groups, and the result records `resampling_unit="group"` and `n_groups`. It works for `accuracy`, `precision`, `recall`, `specificity`, `npv`, `fpr`, `f1` and `jaccard` with binary labels, and for `mae`, `mean_bia_dev`, `med_abs_err`, `p95_abs_err` and `median_err`; the result equals `binary_metric_ci(..., groups=...)` and `continuous_stat_ci(y_pred - y_true, ..., groups=...)`. Any other metric, and detection, raises a `ValueError`: `evaluate()` never returns an interval that ignores the groups without saying so. The method is `bootstrap_percentile`; `wilson` is accepted for the classification metrics except `f1` and adds `GROUPS_IGNORED`. `plot=True`, a random generator as `random_state`, and other extra arguments raise a `ValueError` with `groups=`. An undefined value (for example precision with no positive predictions) is `None` with `ZERO_DENOMINATOR` when `groups=` is given; without `groups=` it still raises an error, as in 0.3.0 (INF-114).
- Regression metrics `"p95_abs_err"` and `"median_err"` in `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()`, with and without `groups=`. `p95_abs_err` is the 95th percentile of the absolute error: 95% of the errors are this size or smaller. `median_err` is the median error with its sign. The error is `y_pred - y_true`. They are the statistics `"p95_abs"` and `"median"` of `continuous_stat_ci()`, which was the only way to get them up to 0.3.0, and give the same result as it. Their only method is `bootstrap_percentile`, which is also their default; another method, `plot=True` and a random generator as `random_state` raise a `ValueError`. Both are in `get_available_metrics("regression")` and `info()`. No new direct function is added (INF-117).
- `seed=` in `MetricEvaluator.evaluate()`, `evaluate_multiple()` and `evaluate_metric()`. With a bootstrap method the result records the seed that was used in `result.seed`; without a seed one is drawn from numpy's global generator, so the result can be repeated either with `np.random.seed(...)` before the call, as in 0.3.0, or by passing `result.seed` back. `random_state=` keeps working, and an integer `random_state` is recorded the same way; a random generator object as `random_state` is used but cannot be recorded, so `result.seed` is `None` then. Passing both `seed` and `random_state` raises a `ValueError`. A seed must be an integer from 0 to 2**32 - 1 (INF-113, INF-120).
- Warning code `INTERVAL_UNDEFINED`: `evaluate()` computed the value but the method gave no interval, for example `bootstrap_bca` on data with many equal values. Up to 0.3.0 such an interval was `(nan, nan)` with no explanation. The bounds are `None` in the result and NaN in the tuple form. This does not fix the missing interval itself (INF-106).
- Warning code `VALUE_UNDEFINED`: `evaluate()` could not compute the value itself, for example because the input holds missing or infinite values, is empty, or has one class for `auc`. The estimate is `None` (NaN in the tuple). `ZERO_DENOMINATOR` keeps its meaning: the denominator of the metric is zero (INF-120).
- `num_features` and `delta` are ignored by the regression metrics that do not use them when `groups=` is given and for `p95_abs_err` and `median_err`, as the other regression metrics already ignore them. One `evaluate_multiple()` call can so cover every regression metric (INF-120).

### Fixed
- Micro and macro `f1_score`, `precision_score` and `recall_score` use the labels that are in the data. Up to 0.3.0 the classes were taken as 0, 1, ..., the largest label, which gave wrong values for other labels (INF-107):
  - macro F1 was averaged over classes that do not exist: labels `{1, 2, 3}` gave three quarters of the right value, and labels `{5, 10, 20}` about a seventh of it;
  - rows with a negative label were dropped, so labels `{-1, 0, 1}` gave a wrong micro and macro value;
  - text labels raised an error with `average="micro"` or `"macro"`.

  The values now equal scikit-learn's. Results for labels `0..K-1` do not change, except macro F1 after about the 8th digit (next point).
- `f1_score(..., average="binary")` with labels other than 0 and 1 and no `pos_label` raises the same `ValueError` as `precision_score` and `recall_score` ("Labels must be binary values (0 or 1), or pass pos_label..."). Up to 0.3.0 it returned a wrong number without a warning: 1.0 for the labels `{-1, 1}` or `{1, 2}` on data whose F1 is 0.75 (INF-107).
- Macro F1 divides by the real denominator; the `1e-7` that was added to it is gone, as for the binary metrics. Macro F1 values and intervals change after about the 8th digit.
- Macro `precision_score` with a class that is never predicted, and macro `recall_score` with a class that is predicted but not in `y_true`, return a number: that class counts as 0, as in scikit-learn, with an `EMPTY_CLASS` warning. Up to 0.3.0 the value and the interval were NaN.
- A bootstrap interval for a macro average uses the classes of the full data in every resample. Before, a resample that missed a class was averaged over fewer classes, or returned NaN and made the whole interval NaN.
- `evaluate()` records in `result.warnings` the infer-ci warning codes that the metric function itself emits, and emits them again for the caller.
- `InferCIWarning` can be rebuilt from its arguments, so `pickle`, `copy` and test runners that pass warnings between processes (pytest-xdist) work with it. Before, this raised a `KeyError`. `warning.args` is now `(code, message)`, where `message` is `None` unless the warning was created with its own text; `str(warning)` and `warning.code` are unchanged.
- `evaluate()` with `groups=`, and for `p95_abs_err` and `median_err`, checks its input like the functions it calls: text and booleans as regression values, missing or infinite values, a `groups` array of the wrong length (also with `method="wilson"` and `compute_ci=False`) and a seed outside 0 to 2**32 - 1 each raise a `ValueError` or `TypeError` that names the problem. `SINGLE_CLASS` is reported with `compute_ci=False` too (INF-120).
- Warnings from `evaluate_metric()` and `evaluate_multiple()` point at the line that called them, not at a line inside the library (INF-120).
- `evaluate_multiple(..., groups=...)` with an unknown task says that the task is unknown; it named the metric as unknown (INF-120).
- The `1e-15` in the denominators of `mape`, `r2_score`, `adjusted_r2_score`, `exp_var_score` and `sym_mean_abs_per_error` is gone. Values on ordinary data change after about the 15th digit. `sym_mean_abs_per_error` still counts a row in which both values are 0 as a 0% error.
- A bootstrap interval for `r2_score`, `adjusted_r2_score` and `exp_var_score` leaves out the resamples in which every `y_true` is the same, where the metric is undefined. Up to 0.3.0 such a resample scored about `-1e14`, which gave bounds like `(-139999999999998.94, 0.925)` on small data. `evaluate()` reports the number of resamples used in `result.n_valid`; a direct call returns a tuple that also has `n_resamples` and `n_valid`. If fewer than 90% of the resamples are defined, there is no interval and the warning code is `LOW_VALID_RESAMPLES`. With `method="jackknife"` there is no interval (`INTERVAL_UNDEFINED`) when leaving one row out makes the metric undefined.
- Regression metrics read a column of shape `(n, 1)` as `n` values. Up to 0.3.0 a column for one input and a flat array for the other paired every row with every row and returned a wrong number without an error (an MAE of 1.90 for 0.96 in our check).
- Regression metrics convert integer input to float before computing. Up to 0.3.0 small integer types wrapped around: `uint8` input gave an MAE of 150.8 for 14.8, and `int8` input an MSE of 23.2 for 34020.
- Labels given as one column, shape `(n, 1)` (for example `df[["label"]].values`), are read as `n` labels by every classification metric, the same as a flat array. Up to 0.3.0 only `accuracy_score` and `f1_score` accepted a column; `precision_score`, `recall_score`, `ppv_score`, `npv_score`, `tpr_score`, `fpr_score`, `tnr_score` and `jaccard_score` raised `TypeError: unhashable type: 'list'`, `roc_auc_score` with `method="delong"` raised a shape error, and `binary_metric_ci` refused it. Input with more than one column raises a `ValueError` that names the shape; class scores with one column per class in `roc_auc_score` are unchanged.
- `accuracy_score` with a column for one input and a flat array for the other returns the accuracy. Up to 0.3.0 every row was compared with every row, which gave a value above 1 (30.67 on 60 rows) and no interval, without an error.
- Labels with three or more classes passed to a binary metric raise "Labels must be binary values, but there are 3 classes"; the message no longer suggests `pos_label`, which cannot help there (INF-120).
- The detection metrics with `plot_per_class=True` use `random_state`; it was ignored and the seed was always 42 (INF-122).
- Input checks no longer depend on `assert`, which `python -O` removes (INF-122).
- Documentation examples print what the page shows: the wrong outputs in the README, Quick Start, `MetricEvaluator`, `accuracy_score` and `mae` pages are corrected, and examples that raised an error run. The object detection guide imports `infer_ci`, not `confidenceinterval`.
- `scripts/bump-version.sh` writes to `src/infer_ci/__version__.py`; it used a folder that does not exist. It stops with a message for a release candidate version.
- The release workflow can be run again for a version that is already on TestPyPI: the upload skips it (INF-110).
- Detection metrics match images and labels by file name. A label file without an image is skipped, but it shifted the labels of the images after it, which gave a wrong score or an `IndexError` (INF-123).
- Detection metrics do not depend on the order of the predicted boxes. Boxes that were not sorted by confidence gave a score that was too low; the results of `model.predict()` that are already sorted do not change (INF-123).
- `classification_report_with_ci()` (INF-124):
  - uses `confidence_level` for every interval. It was used only for the F1 of each class; all other intervals were always 95%.
  - returns a report when a class is never predicted, where it raised a `ValueError`. The precision of that class is NaN, because it is undefined.
  - has a row for a class that is predicted but not in `y_true`, with recall NaN and support 0. The macro average already counted that class.
- `result.method` of `f1`, `precision_takahashi` and `recall_takahashi` is the method that made the interval, not the one that was asked for: `takahashi` when another formula method was ignored, and `wilson` for `method="takahashi"` on binary precision and recall (INF-124).
- `npv_score`, `fpr_score` and `tnr_score` check `method` and the bootstrap arguments also when the denominator is 0 (INF-124).
- `p95_abs_err`, `median_err`, regression metrics with `groups=`, and `groups` itself accept one column of shape `(n, 1)` (INF-124).
- `r2_score`, `adjusted_r2_score` and `exp_var_score` on constant data of dtype `object` raise the `ValueError` that explains the problem, not an `AttributeError` (INF-124).
- Warnings point at the line of your code that called infer-ci, whichever function you called, and warnings from other libraries keep their module, so `warnings.filterwarnings("ignore", module="scipy")` works with `evaluate()` (INF-124).
- Bootstrap plots show the confidence level that was used; the title always said 95%. Seven regression metrics saved their plot under the name `metric`, and two plots made in the same second overwrote each other. Now each plot has the name of its metric, and an existing file is never overwritten (INF-124).
- `evaluate()` checks `seed` for detection metrics as for the others (INF-124).

## [0.3.0] - 2026-12-21

The first release on PyPI since 0.2.1: `pip install -U infer-ci`. It contains everything in the three release candidates below, plus the changes in this section.

### Upgrading from 0.2.1
- `f1_score`, `precision_score`, `recall_score` and `evaluate(metric='f1')` return the binary score (class 1) for 0/1 labels. Before, the default was `average='micro'`, which equals accuracy for 0/1 labels, so these numbers change. Pass `average='micro'` to keep the old result.
- Binary precision, recall and F1 raise a `ValueError` when they are undefined (no positive predictions, no positive labels, or neither), instead of returning 0.0 with a NaN interval.
- matplotlib is no longer installed by default. For `plot=True`, install `pip install "infer-ci[plot]"`.
- The dependencies are version ranges (for example `scipy>=1.15`) instead of exact pins, so infer-ci installs next to newer versions of numpy, scipy, scikit-learn, statsmodels and pandas.
- `npv_score`, `fpr_score` and `tnr_score` emit a `FutureWarning` when their denominator is 0; the next minor release returns `None` with a warning code instead of 0.0.

### Changed
- `pip install infer-ci` installs only what the metrics need: numpy, scipy, scikit-learn, statsmodels, pandas, pillow (image sizes for detection), tqdm and PyYAML. matplotlib moved to the `plot` extra (`pip install "infer-ci[plot]"`), and is imported only when a plot is drawn; `plot=True` without it raises an `ImportError` that names the extra. seaborn and xgboost moved to the `examples` extra, for the notebooks. python-dotenv was removed; nothing used it (INF-64).

### Added
- `return_distribution=True` in `binary_metric_ci()` and `continuous_stat_ci()` keeps the bootstrap's resampled values in `result.distribution` (NaN where a resample is undefined), for example to draw a histogram of the values an interval is taken from. Off by default; not part of `to_dict()`, `to_json()`, `repr()` or `==`; `None` with one group. With the Wilson interval it raises a `ValueError`.
- `notebooks/attendance_evaluation.ipynb`: section 8 charts every result as an estimate with its 95% interval, by group, with the number of people; section 9 draws the bootstrap distribution of any one result. They need the `plot` extra.
- Method Selection docs page (`docs/research/method-selection.md`): the default confidence-interval method of each metric, taken from the code; when to use Wilson, Clopper-Pearson, Takahashi, DeLong and bootstrap; worked examples for small samples, class imbalance and repeated observations (`groups=`), checked by `tests/test_method_selection_examples.py`; limitations, including the INF-86 coverage result; and the warning codes (K1).

### Fixed
- `MetricEvaluator.evaluate()` accepts `method='takahashi'` for `f1`, `precision_takahashi` and `recall_takahashi`, and `method='delong'` for `auc`; before, both raised a `ValueError`, so the Takahashi example in `MetricEvaluator.md` failed. `metric='auc'` works again with the bootstrap methods, and `precision_takahashi` and `recall_takahashi` with three or more classes work with the bootstrap methods; both failed with an unexpected keyword argument (`plot` or `compute_ci`). A method a metric does not support raises a `ValueError` that lists the methods it does. `plot=True` for a metric that cannot plot gives a warning instead of an error or nothing (INF-65).
- The docs no longer claim that infer-ci selects the CI method automatically (`general_blog.md`, `blog.md`, `MetricEvaluator.md`); it uses a fixed default per function. `MetricEvaluator.md` now lists the methods `evaluate()` accepts and the `n_resamples` default of 9999 (K1).

## [0.3.0rc3] - 2026-12-14

Third release candidate. Install it from the GitHub tag: `pip install "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc3.tar.gz"`. PyPI 0.3.0 follows (INF-56).

### Added
- `jaccard` in the bootstrap engine, and a "Repeated people: use groups" docs page.
- `continuous_stat_ci(values, statistic, groups=None)`: the mean, mean of absolute values, median, median of absolute values or 95th percentile of absolute values of one number per row, with a percentile bootstrap interval. With `groups`, whole groups (for example persons) are resampled, so repeated values of the same person no longer make the interval too narrow; for example the average difference and average offset of attendance timing errors over a week or a month. Results record `resampling_unit` and `n_groups`; one group gives the estimate only with `SINGLE_PERSON`.

### Changed
- `binary_metric_ci(y_true, y_pred, metric, groups=None, method=None)`: a binary metric (accuracy, precision, recall, F1, specificity, NPV, FPR or Jaccard) with a confidence interval. Without `groups` the default is the Wilson interval from the event counts; with `groups` (for example a person ID per row) it is a percentile bootstrap that resamples whole groups, so repeated observations of the same person no longer make the interval too narrow. `groups` with `method="wilson"` gives the Wilson interval with the new `GROUPS_IGNORED` warning; F1 with Wilson raises a `ValueError`. `compare_models()` also takes `groups`. Results record `resampling_unit` (`"row"` or `"group"`) and `n_groups`. With one group, the interval, `n_resamples` and `n_valid` are `None` with `SINGLE_PERSON`; with no events, the estimate is `None` with `ZERO_DENOMINATOR` (A6, K4a, INF-97).

### Fixed
- `jaccard_score` with a bootstrap method resamples only the rows that count (TP, FP, FN). Before, resamples without such rows scored 0, so with rare positives the interval went down to 0 (for example [0, 1] for 3 TP, 1 FP and 1 FN among 40 rows; the basic method even gave [1, 2]). With only one such row, the interval is NaN with a warning.

## [0.3.0rc2] - 2026-12-12

Second release candidate. Install it from the GitHub tag: `pip install "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc2.tar.gz"`. PyPI 0.3.0 follows (INF-56).

### Added
- `binary_metric_ci(y_true, y_pred, metric, groups=None)`: a binary metric (accuracy, precision, recall, F1, specificity, NPV or FPR) with a percentile bootstrap interval. With `groups`, whole groups (for example persons) are resampled instead of rows, so repeated observations of the same person no longer make the interval too narrow. `compare_models()` also takes `groups`. Results record `resampling_unit` (`"row"` or `"group"`) and `n_groups`. With one group, the interval, `n_resamples` and `n_valid` are `None` with `SINGLE_PERSON` (A6, K4a).
- `pos_label` for the binary metrics `ppv_score`, `npv_score`, `tpr_score`, `fpr_score`, `tnr_score` and `jaccard_score`, and for `MetricEvaluator.evaluate()`. Labels can be strings, booleans or any two values, for example `ppv_score(y_true, y_pred, pos_label="yes")` or `pos_label=0`. More than two labels, or two labels without `pos_label` among them, raise a `ValueError`. In `evaluate()`, `f1`, `precision_takahashi` and `recall_takahashi` have their labels mapped to 0/1 first; `accuracy` ignores `pos_label`; `auc`, regression and detection raise. The default (`None`) keeps the current behaviour: only 0/1 labels, with class 1 positive. Other labels such as strings or `{1, 2}` need an explicit `pos_label`, so they are never treated as binary by accident; before, string labels gave a misleading `TP + FP is 0` error in `ppv_score` (K1, K8).
### Deprecated
- `npv_score`, `fpr_score` and `tnr_score` (and `evaluate(metric='npv' / 'fpr' / 'specificity')`) return 0.0 with a NaN interval when the denominator is 0 (TN + FN for npv, the negative labels for fpr and specificity). They now emit a `FutureWarning`; in the next minor release they will return `None` with a `ZERO_DENOMINATOR` warning. `ppv_score` and `tpr_score` already raise a `ValueError` in this case (#60) (K8).
- The `1e-7` added to the denominators of `ppv`, `npv`, `tpr`, `fpr` and `tnr` (so that, for example, 25/25 gives 0.999999996) will be removed together with the zero-denominator change. The values do not change in this release (K8).

## [0.3.0rc1] - 2026-12-08

Release candidate for the prototype handover. Install it from the GitHub tag: `pip install "infer-ci @ https://github.com/humblebeeai/infer-ci/archive/refs/tags/v0.3.0rc1.tar.gz"`. PyPI 0.3.0 follows (INF-56).

### Added
- `jaccard_score()`: the Jaccard index TP / (TP + FP + FN) of class 1 for 0/1 labels, with a binomial interval (Wilson by default) or a bootstrap interval. Known issue: its bootstrap methods score a resample with TP + FP + FN = 0 as 0, which widens the interval when positives are rare; use a binomial method until INF-97 (INF-45).
- `verification_rate_ci()` (`infer_ci.verification`): FMR or FNMR at a fixed threshold with a percentile bootstrap that resamples persons, not pairs. A genuine pair of person i counts m_i times and an impostor pair of i and j counts m_i x m_j times when i is drawn m_i times. Returns a `CIResult` whose `to_dict()` adds `threshold`, `n_pairs`, `n_errors` and `n_persons`; no eligible pairs give `null` with `ZERO_DENOMINATOR`, zero errors give [0, 0] with `ZERO_ERRORS`, every pair an error gives [1, 1] with the new `ALL_ERRORS`. Only persons in the pairs the rate uses (impostor pairs for FMR, genuine pairs for FNMR) are counted and resampled; one such person gives the estimate only with `SINGLE_PERSON`. Rows whose `same_person` contradicts the keys raise (INF-84).
- `compare_models()` (`infer_ci.comparison`): paired percentile bootstrap for one binary metric of two models on the same samples (accuracy, precision, recall, F1, specificity, NPV, FPR). Returns a `ComparisonResult` with `model_a`, `model_b` and `diff` (B - A), each a `CIResult`; both models use the same resamples and seed, a resample counts for `diff` only if the metric is defined for both, `groups=` resamples whole units, and `to_dict()` gives the JSON for screens and reports. About 4 s for 4 metrics on 10,000 rows x 9,999 resamples (INF-83).
- `CIResult` (`infer_ci.result`): a result object with the estimate, interval, method, confidence level, sample size, resample counts (`n_resamples`, `n_valid`), seed, warning codes and package versions. `to_dict()` / `to_json()` give a JSON-ready dictionary in which undefined values are `null`, never 0; `from_dict()` rebuilds it (INF-62).
- Warning codes (`infer_ci.ci_warnings`): `ZERO_DENOMINATOR`, `LOW_VALID_RESAMPLES`, `ZERO_ERRORS`, `SINGLE_PERSON` and `SINGLE_CLASS`, each with a one-sentence message, returned in `CIResult.warnings` and emitted as `InferCIWarning`. `ci_result_from_bootstrap()` turns an engine result into a `CIResult`: an undefined estimate becomes `null` with `ZERO_DENOMINATOR`, and fewer valid resamples than `min_valid_ratio` give `null` bounds with `LOW_VALID_RESAMPLES` (INF-81).
- `infer_ci.bootstrap_engine`: a vectorized percentile bootstrap that draws resample counts per unit (row or group) in chunks and computes binary metrics from weighted confusion counts. It records the seed actually used and the number of valid resamples, returns NaN instead of 0 for undefined metrics, and has no progress bar by default. Memory stays bounded (about 130 MB at 10,000 rows and 200 MB at 1,000,000 rows) because the chunk size adapts to the input and binary metrics are aggregated per resampling unit. A fresh seed is below 2^32 so it survives JSON/JavaScript, and a `pos_label` that is not among the labels raises. About 0.4 s for 4 metrics on 10,000 rows x 9,999 resamples on Apple Silicon, versus about 11 s for f1 alone with `bootstrap_ci` (INF-61). Timing script: `benchmarks/bench_bootstrap_engine.py`.

### Changed
- **BREAKING**: `f1_score`, `precision_score` and `recall_score` now default to the binary score (class 1) when `y_true` and `y_pred` contain only 0 and 1 (`average=None`). Before, the default was `'micro'`, which equals accuracy for 0/1 labels. Other labels still use `'micro'`; pass `average='micro'` to keep the old result. ([#60](https://github.com/humblebeeai/infer-ci/pull/60))
- Binary `f1_score` raises a `ValueError` when TP + FP + FN is 0 (no positive labels and no positive predictions). Before, `average='micro'` returned 1.0 for such labels.
- Binary `precision_score` and `evaluate(metric='precision')` raise a `ValueError` when there are no positive predictions (TP + FP = 0), instead of returning 0.0 with a NaN interval.
- Binary `recall_score` and `evaluate(metric='recall')` raise a `ValueError` when there are no positive labels (TP + FN = 0), instead of returning 0.0 with a NaN interval.
- Bootstrap binary F1 scores a resample with no positive labels and no positive predictions as 0.0 (the scikit-learn default), so data with few positives no longer stops the bootstrap. The full data is still checked first.
- **BREAKING**: Migrated all imports from `confidenceinterval` to `infer_ci`
- **BREAKING**: Package now only supports `infer_ci` import path
- Renamed test files to follow pytest conventions (`test_*.py`)
- Updated all examples to use `infer_ci` imports

### Removed
- Removed cookiecutter template boilerplate files (`_base.py`, `config.py`, `_utils.py`, `__main__.py`)
- Removed legacy `confidenceinterval/` directory
- Removed empty `src/modules/` directory
- Removed root-level `__init__.py` with broken imports
- Removed template documentation (`MyClass.md`)

### Fixed
- Binary `f1_score` no longer raises `IndexError` when only one class is present, for example when every label and prediction is 1 ([#69](https://github.com/humblebeeai/infer-ci/issues/69))
- Fixed import errors in README.md examples
- Fixed variable name consistency in documentation
- Fixed broken imports in 8 test files
- Added missing Python version and PyPI badges to README
- Bootstrap engine: `n_resamples=True` is rejected, and `groups` with missing values (None, NaN), mixed label types or no rows raise a clear `ValueError` (INF-61 review).

### Added
- Created comprehensive simple classification example (`examples/simple/main.py`)
- Created advanced regression example with multiple metrics (`examples/advanced/regression_example.py`)
- Added PyPI installation instructions to README
- Added development installation instructions to README

## [0.2.0] - 2024-12-20

### Added
- **Object Detection Metrics**: Added support for YOLO detection evaluation metrics ([#6](https://github.com/humblebeeai/infer-ci/pull/6))
  - `map` (mean Average Precision @0.5:0.95)
  - `map50` (mean Average Precision @0.5)
  - Detection precision and recall metrics
  - Per-class confidence interval calculation support
- Comprehensive object detection metrics usage guide (`docs/object-detection-metrics-usage.md`)
- Integration with Ultralytics YOLO for model evaluation
- Bootstrap confidence intervals for detection metrics

### Changed
- Refactored metric names from `yolo_map` to `map` for clarity
- Enhanced YOLO detection metrics with confidence intervals
- Improved AP (Average Precision) calculation accuracy

### Fixed
- Fixed YOLO detection metrics AP calculation integration

## [0.1.5] - 2024-10-15

### Added
- Classification report with confidence intervals (`classification_report_with_ci`)
- Pandas integration for classification reports
- Comprehensive documentation for classification reports with examples

### Fixed
- Fixed numpy negation syntax in `compute_ground_truth_statistics` ([#10](https://github.com/humblebeeai/infer-ci/pull/10))
- Improved pandas operations to avoid FutureWarning (replaced concat with more efficient approach)

### Changed
- Relaxed package requirements for better compatibility

## [0.1.4] - 2024-09-01

### Added
- Visualization function for bootstrap methods
- IoU (Intersection over Union) metric for regression tasks
- Developer guide for adding new metrics

### Changed
- Updated project metadata
- Renamed results directory for consistency
- Updated documentation structure (`Docs` → `docs`)

### Fixed
- Fixed relative import errors in test files

## [0.1.3] - 2024-08-15

### Added
- Comprehensive documentation files:
  - `Methods.md` - CI calculation methods
  - `Metrics.md` - Available metrics
  - `Schemes.md` - Evaluation schemes
- Example datasets for testing (IV-Drip dataset)
- Example usage files demonstrating real-world applications

### Fixed
- Fixed 5000+ lines of documentation rendering/formatting errors
- Fixed scheme documentation errors

## [0.1.2] - 2024-07-20

### Added
- GitHub Actions workflow for automated testing and linting
- Python 3.10+ support verification

### Changed
- Updated Python version requirements in CI/CD (3.10.0 → 3.11)

## [0.1.1] - 2024-06-15

### Added
- Regression metrics with confidence intervals:
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - R² Score
  - Mean Absolute Percentage Error (MAPE)
- Example files demonstrating regression metrics usage
- Test datasets for regression evaluation

### Changed
- Updated `.gitignore` to include virtual environment directories
- Added xgboost dependency to requirements

## [0.1.0] - 2024-05-01

### Added
- Initial release of confidence intervals library for Python
- Core `MetricEvaluator` interface for unified metric evaluation
- **Classification Metrics**:
  - Accuracy with Wilson, Normal, Agresti-Coull, Beta, Jeffreys methods
  - Precision (PPV) with confidence intervals
  - Recall (TPR/Sensitivity) with confidence intervals
  - Specificity (TNR) with confidence intervals
  - Negative Predictive Value (NPV)
  - False Positive Rate (FPR)
  - F1 Score with support for binary, macro, and micro averaging
  - ROC AUC Score with DeLong method
  - Takahashi methods for precision and recall
- **Bootstrap Methods**:
  - Bootstrap Basic
  - Bootstrap Percentile
  - Bootstrap Bias-Corrected and Accelerated (BCa) - Default method
- **Jackknife Method** for CI estimation
- **Analytical Methods** for binomial proportions
- Support for binary, macro, and micro averaging for F1, Precision, Recall
- Fast DeLong implementation for AUC comparison
- MIT License
- Comprehensive README with examples
- Initial test suite

### Dependencies
- Python 3.10+
- NumPy, SciPy, Pandas
- scikit-learn
- statsmodels
- matplotlib (for visualizations)

---

## Migration Guide (0.1.x → 0.2.x)

### Import Changes

If you're upgrading from an earlier version that used `confidenceinterval`:

```python
# OLD (0.1.x and earlier)
from confidenceinterval import MetricEvaluator
from confidenceinterval import accuracy_score, precision_score

# NEW (0.2.x and later)
from infer_ci import MetricEvaluator
from infer_ci import accuracy_score, precision_score
```

All functionality remains the same - only the import path has changed.

---

## Links

- [PyPI Package](https://pypi.org/project/infer-ci/)
- [GitHub Repository](https://github.com/humblebeeai/infer-ci)
- [Documentation](https://infer.humblebee.ai)
- [Issue Tracker](https://github.com/humblebeeai/infer-ci/issues)

[Unreleased]: https://github.com/humblebeeai/infer-ci/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/humblebeeai/infer-ci/compare/v0.4.0rc2...v0.4.0
[0.4.0rc2]: https://github.com/humblebeeai/infer-ci/compare/v0.4.0rc1...v0.4.0rc2
[0.4.0rc1]: https://github.com/humblebeeai/infer-ci/compare/v0.3.0...v0.4.0rc1
[0.3.0]: https://github.com/humblebeeai/infer-ci/compare/v0.3.0rc3...v0.3.0
[0.3.0rc3]: https://github.com/humblebeeai/infer-ci/compare/v0.3.0rc2...v0.3.0rc3
[0.3.0rc2]: https://github.com/humblebeeai/infer-ci/compare/v0.3.0rc1...v0.3.0rc2
[0.3.0rc1]: https://github.com/humblebeeai/infer-ci/releases/tag/v0.3.0rc1
[0.2.0]: https://github.com/humblebeeai/infer-ci/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/humblebeeai/infer-ci/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/humblebeeai/infer-ci/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/humblebeeai/infer-ci/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/humblebeeai/infer-ci/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/humblebeeai/infer-ci/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/humblebeeai/infer-ci/releases/tag/v0.1.0
