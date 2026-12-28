---
title: Warning Codes
---

# Warning codes

Some results need care when you read them: a metric that cannot be computed on your data, or an interval built from too few usable resamples. infer-ci reports these cases with a warning code instead of returning a misleading number.

## Where the codes appear

Results returned as a `CIResult` carry the codes in `warnings`. The same codes are also emitted as an `InferCIWarning`, so you see them in a notebook or a log.

```python
result.warnings          # ['ZERO_DENOMINATOR']
result.to_dict()["warnings"]
# [{'code': 'ZERO_DENOMINATOR',
#   'message': 'The metric is undefined on this data because its denominator is zero ...'}]
```

An undefined value is always `None` in Python and `null` in JSON. It is never replaced by 0.

To turn the warnings into errors, for example in a test:

```python
import warnings
from infer_ci import InferCIWarning

warnings.simplefilter("error", InferCIWarning)
```

## The codes

| Code | What it means | What to do |
|---|---|---|
| `ZERO_DENOMINATOR` | The metric is undefined on your data because its denominator is zero, for example precision when the model predicts no positives. The estimate is `null`. | Check that both classes appear in the data and the predictions. Report the metric as "not computable", not as 0. |
| `LOW_VALID_RESAMPLES` | Fewer resamples than `min_valid_ratio` (default 90%) gave a defined value, so both interval bounds are `null`. A defined estimate is kept. For R², adjusted R² and explained variance this happens when most `y_true` values are equal, so many resamples hold one value only. For AUC it happens when one class has very few rows, so many resamples hold one class only. | Use more data, especially more cases of the rare class. `n_valid` shows how many resamples were usable. |
| `ZERO_ERRORS` | No errors were observed, so the interval is [0, 0]. That does not mean errors are impossible, only that none happened in this sample. | Report the number of trials next to the result. With n trials and no errors, the true rate may still be up to about 3/n (rule of three). |
| `ALL_ERRORS` | Every trial was an error, so the interval is [1, 1]. That does not mean errors are certain, only that every trial in this sample was one. | Check the threshold and the labels first: a 100% error rate usually means one of them is wrong, for example distances passed as similarities or swapped `same_person` labels. |
| `SINGLE_PERSON` | Only one person or group is in the data used (for FMR and FNMR: in the pairs the rate uses), so a person-level interval cannot be computed. Only the estimate is reported; `n_resamples` and `n_valid` are `null`. | Add data from more people or groups. A person-level interval needs several people or groups to resample. |
| `SINGLE_CLASS` | The true labels contain only one class, so metrics that need the other class (such as recall when there are no positives) are undefined. | Check that `pos_label` matches your labels, for example `pos_label="defect"` when the labels are strings. |
| `GROUPS_IGNORED` | `groups` was passed together with `method="wilson"`. Wilson treats every row as independent, so the groups were ignored and the result is a plain Wilson interval. | If the same people appear on several rows (for example several days of attendance), drop `method="wilson"` to get a person-level interval. For one day with an entry and an exit per person, Wilson is fine. |
| `INTERVAL_UNDEFINED` | The value was computed, but the method could not compute an interval for it. This happens with `bootstrap_bca` when many values in the data are equal. The bounds are `None`. | Use `method="bootstrap_percentile"`, or a binomial method such as `"wilson"` for a classification metric. |
| `VALUE_UNDEFINED` | `evaluate()` could not compute the metric on your data. The estimate is `None`. Common causes are missing (NaN) or infinite values in the input, empty input, and `auc` when the true labels hold one class. | Check the input for missing values and for the classes it contains. |
| `EMPTY_CLASS` | In a macro average, one class has a zero denominator: for precision the model never predicts it, for recall it is predicted but not in the true labels. That class counts as 0 in the average, as in scikit-learn. The value is a number, but the interval does not cover the uncertainty of that class. | Check which classes the model predicts. If a class is missing by mistake (for example a typo in a label), correct the labels; if the model really never predicts it, report that next to the result. |
| `JACKKNIFE_MEDIAN` | `med_abs_err` was called with `method="jackknife"`. The jackknife does not work for a median: the interval is often far too narrow. In our simulations a 95% interval contained the true value in 72% of the runs with 200 rows and in 15% with 201 rows. | Use `method="bootstrap_bca"` (the default) or `"bootstrap_percentile"`. |
