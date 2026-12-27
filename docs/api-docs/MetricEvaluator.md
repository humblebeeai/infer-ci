# MetricEvaluator

The `MetricEvaluator` class provides a unified interface for computing all metrics with confidence intervals.

::: infer_ci.evaluator.MetricEvaluator
    options:
      show_root_heading: true
      show_source: true
      members:
        - evaluate
        - get_available_metrics
        - get_available_methods

## Overview

`MetricEvaluator` is the recommended way to compute metrics in infer-ci. It provides a consistent interface across all metric types (classification, regression, detection). It does not choose the CI method from your data: `evaluate()` uses `method='bootstrap_bca'` unless you pass another `method`, and `'bootstrap_percentile'` with `groups=` and for `p95_abs_err` and `median_err`. See [Method Selection](../research/method-selection.md) for the defaults and when to use each method.

## Basic Usage

```python
from infer_ci import MetricEvaluator
import numpy as np

# Initialize evaluator
evaluator = MetricEvaluator()

# Binary classification example
y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

# Compute accuracy with Wilson interval
accuracy, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='accuracy',
    method='wilson'
)

print(f"Accuracy: {accuracy:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

`evaluate()` returns a result object, a `CIResult`. The example above unpacks it into the value and the interval. You can also keep the object and read it by name:

```python
result = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='accuracy',
    method='wilson'
)

result.estimate     # the metric value
result.ci_lower     # lower bound
result.ci_upper     # upper bound
result.method       # 'wilson'
result.n            # 10
result.warnings     # [] or warning codes
result.to_json()    # everything as JSON
```

See [The result](#the-result) for all fields.

## Supported Tasks and Metrics

### Classification Task

```python
# Get all available classification metrics
metrics = evaluator.get_available_metrics('classification')
print(metrics)
# ['accuracy', 'precision', 'recall', 'f1', 'specificity', 'npv', 'fpr', 'auc', ...]
```

Available metrics:
- `accuracy`: Overall accuracy
- `precision`: Positive Predictive Value
- `recall`: True Positive Rate/Sensitivity
- `f1`: F1 Score (supports binary, macro, micro averaging)
- `specificity`: True Negative Rate
- `npv`: Negative Predictive Value
- `fpr`: False Positive Rate
- `auc`: ROC AUC Score
- `precision_takahashi`: Precision with Takahashi method
- `recall_takahashi`: Recall with Takahashi method
- `jaccard`: Jaccard score TP / (TP + FP + FN) of the positive class

### Regression Task

```python
# Get all available regression metrics
metrics = evaluator.get_available_metrics('regression')
print(metrics)
# ['mae', 'mse', 'rmse', 'r2', 'mape', 'iou', 'med_abs_err', 'mean_bia_dev',
#  'huber_loss', 'exp_var_score', 'sym_mean_abs_per_error', 'rmse_log',
#  'adjusted_r2_score', 'p95_abs_err', 'median_err']
```

Available metrics:
- `mae`: Mean Absolute Error
- `mse`: Mean Squared Error
- `rmse`: Root Mean Squared Error
- `r2`: R² Score
- `mape`: Mean Absolute Percentage Error
- `iou`: Intersection over Union
- `med_abs_err`: Median Absolute Error
- `mean_bia_dev`: Mean Bias Deviation (mean of `y_pred - y_true`)
- `huber_loss`: Huber Loss (set the threshold with `delta=...`, default 1.0)
- `exp_var_score`: Explained Variance Score
- `sym_mean_abs_per_error`: Symmetric Mean Absolute Percentage Error (SMAPE)
- `rmse_log`: Root Mean Squared Logarithmic Error (RMSLE). Values must be greater than -1.
- `adjusted_r2_score`: Adjusted R². Needs the number of model features:

```python
evaluate_metric(y_true, y_pred, task='regression', metric='adjusted_r2_score',
                num_features=3)
```

- `p95_abs_err`: 95% of the errors are this size or smaller, ignoring the sign. It shows how bad the bad cases are.
- `median_err`: The middle error, with its sign. It shows whether the model tends to predict too high (positive) or too low (negative).

The error is `y_pred - y_true`. These two metrics are the statistics `"p95_abs"` and `"median"` of [`continuous_stat_ci`](continuous_stat_ci.md), and they differ from the other regression metrics in three ways: the only method is `bootstrap_percentile`, which is also their default; `plot=True` is a `ValueError`; and `random_state` must be an integer.

### Detection Task

```python
# Object detection example
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.predict(source='images/', conf=0.001, verbose=False)  # low conf: mAP needs every box

map_value, ci = evaluator.evaluate(
    y_true='dataset_path',  # Path to dataset or ground truth
    y_pred=results,
    task='detection',
    metric='map',
    method='bootstrap_percentile',
    n_resamples=1000
)
```

Available metrics:
- `map`: mean Average Precision @0.5:0.95
- `map50`: mean Average Precision @0.5
- `precision`: Detection precision
- `recall`: Detection recall

## Available CI Methods

Check which methods are available for each task:

```python
# Classification methods
methods = evaluator.get_available_methods('classification')
print(methods)
# ['wilson', 'normal', 'agresti_coull', 'beta', 'jeffreys', 'binom_test',
#  'bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']

# Regression methods
methods = evaluator.get_available_methods('regression')
print(methods)
# ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic', 'jackknife']
```

Some classification metrics take other methods too:

| Metric | Methods |
|---|---|
| `f1`, `precision_takahashi`, `recall_takahashi` | the classification methods above, plus `takahashi` |
| `auc` | `delong` and the bootstrap methods only |

`plot=True` draws a bootstrap histogram for the proportion metrics and, with 0/1 labels, for `precision_takahashi` and `recall_takahashi`. For `f1`, `auc`, and `precision_takahashi` or `recall_takahashi` with three or more classes, it gives a warning and draws nothing.

## Advanced Usage

### Comparing Different CI Methods

```python
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1])

evaluator = MetricEvaluator()

# Compare different methods
methods = ['wilson', 'normal', 'agresti_coull', 'bootstrap_bca']

for method in methods:
    acc, ci = evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        task='classification',
        metric='accuracy',
        method=method,
        n_resamples=2000  # Only used by bootstrap
    )
    width = ci[1] - ci[0]
    print(f"{method:20s}: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (width: {width:.3f})")
```

Output:
```
wilson              : 0.867 [0.621, 0.963] (width: 0.341)
normal              : 0.867 [0.695, 1.000] (width: 0.305)
agresti_coull       : 0.867 [0.609, 0.975] (width: 0.367)
bootstrap_bca       : 0.867 [0.600, 1.000] (width: 0.400)
```

### Regression with Visualization

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Generate data
X, y = make_regression(n_samples=100, n_features=5, noise=10.0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate with visualization
evaluator = MetricEvaluator()
r2_value, ci, plot_path = evaluator.evaluate(
    y_true=y_test,
    y_pred=y_pred,
    task='regression',
    metric='r2',
    method='bootstrap_bca',
    n_resamples=2000,
    plot=True  # Generate histogram of bootstrap samples
)

print(f"R² Score: {r2_value:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

### Multi-class Classification with Macro/Micro Averaging

```python
y_true = [0, 1, 2, 2, 2, 1, 1, 1, 0, 2, 2, 1, 0, 2, 2, 1, 2, 2, 1, 1]
y_pred = [0, 1, 0, 0, 2, 1, 1, 1, 0, 2, 2, 1, 0, 1, 2, 1, 2, 2, 1, 1]

evaluator = MetricEvaluator()

# Macro F1 (average across classes)
macro_f1, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='f1',
    method='takahashi',  # Analytical method for multi-class
    average='macro'
)

print(f"Macro F1: {macro_f1:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# Micro F1 (aggregate contributions of all classes)
micro_f1, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='f1',
    method='takahashi',
    average='micro'
)

print(f"Micro F1: {micro_f1:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

### Binary Labels Other Than 0 and 1 (`pos_label`)

By default, binary metrics expect the labels 0 and 1, with 1 as the positive class. For other labels, such as strings, or to make class 0 positive, pass `pos_label`:

```python
y_true = ["yes", "no", "yes", "yes", "no", "no", "yes", "no"]
y_pred = ["yes", "no", "no", "yes", "yes", "no", "yes", "no"]

evaluator = MetricEvaluator()
precision, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='classification',
    metric='precision',
    method='wilson',
    pos_label="yes"
)

print(f"Precision: {precision:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")  # 0.750
```

Labels such as `{1, 2}` also need `pos_label`, so that two labels are never treated as binary by accident. Note that `compare_models()` works differently: its default is `pos_label=1`, and it accepts `{1, 2}` with class 1 as positive.

### Repeated Observations (`groups=`)

When the same person, device or site appears in many rows, the rows are not independent, and an interval that treats them as independent is too narrow. Pass one group ID per row in `groups`. The bootstrap then draws whole groups, not single rows:

```python
import numpy as np
from infer_ci import MetricEvaluator

rng = np.random.default_rng(0)
person = np.repeat(np.arange(30), 20)            # 30 people, 20 rows each
p_right = rng.uniform(0.5, 1.0, 30)[person]      # the model is better on some people
y_true = rng.integers(0, 2, 600)
y_pred = np.where(rng.random(600) < p_right, y_true, 1 - y_true)

evaluator = MetricEvaluator()
rows = evaluator.evaluate(y_true, y_pred, task='classification', metric='accuracy',
                          method='bootstrap_percentile', seed=42)
people = evaluator.evaluate(y_true, y_pred, task='classification', metric='accuracy',
                            groups=person, seed=42)

print(f"rows:   {rows.estimate:.3f} [{rows.ci_lower:.3f}, {rows.ci_upper:.3f}]")
print(f"people: {people.estimate:.3f} [{people.ci_lower:.3f}, {people.ci_upper:.3f}]")
print(people.method, people.resampling_unit, people.n_groups)
```

```
rows:   0.768 [0.733, 0.802]
people: 0.768 [0.700, 0.833]
bootstrap_percentile group 30
```

The value is the same; the interval is wider, because it now reflects 30 people and not 600 independent rows.

| | With `groups=` |
|---|---|
| Classification metrics | `accuracy`, `precision`, `recall`, `specificity`, `npv`, `fpr`, `f1`, `jaccard`, with binary labels. `f1` is the binary F1 of `pos_label`. |
| Regression metrics | `mae`, `mean_bia_dev`, `med_abs_err`, `p95_abs_err`, `median_err` |
| Any other metric | A `ValueError` that names the metric. `evaluate()` never returns an interval that ignores the groups without saying so. |
| Method | `bootstrap_percentile`, which is the default when `groups` is given. `wilson` is accepted for the classification metrics except `f1`; it ignores the groups and adds the warning code `GROUPS_IGNORED`. Any other method is a `ValueError`. |
| Other options | `n_resamples`, `seed`, `confidence_level`, `pos_label` and `compute_ci`. `plot=True` is a `ValueError`. |
| One group only | The value is kept, the interval is missing, and the result carries `SINGLE_PERSON`. |

`evaluate_multiple()` and `evaluate_metric()` take `groups=` too. The call gives the same result as `binary_metric_ci(y_true, y_pred, metric, groups=...)` for classification and `continuous_stat_ci(y_pred - y_true, statistic, groups=...)` for regression.

## Parameters

### evaluate() method

**Parameters:**

- **y_true** (*array-like*): Ground truth labels/values
- **y_pred** (*array-like*): Predicted labels/values
- **task** (*str*): Type of task - 'classification', 'regression', or 'detection'
- **metric** (*str*): Name of the metric to compute
- **method** (*str, optional*): CI calculation method. The default is 'bootstrap_bca', and 'bootstrap_percentile' when `groups` is given and for `p95_abs_err` and `median_err`.
- **confidence_level** (*float, optional*): Confidence level (default: 0.95)
- **n_resamples** (*int, optional*): Bootstrap resamples (default: 9999)
- **seed** (*int, optional*): Seed for the bootstrap methods. With a bootstrap method the result records the seed that was used in `result.seed`; if you give none, one is drawn from numpy's global generator. To repeat the run, pass that seed again, or call `np.random.seed(...)` before both runs.
- **random_state** (*int, optional*): The name of `seed` up to 0.3.0. It still works. Passing both `seed` and `random_state` raises a `ValueError`. A random generator object is also accepted where 0.3.0 accepted it; its seed cannot be recorded, so `result.seed` is `None`.
- **groups** (*array-like, optional*): One group ID per row, for example the person a row belongs to. The bootstrap then draws whole groups. See [Repeated Observations](#repeated-observations-groups) for the metrics and methods it works with.
- **compute_ci** (*bool, optional*): If `False`, no interval is computed and nothing is resampled (default: True). The result then holds the value only.
- **plot** (*bool, optional*): Generate visualization (default: False)
- **pos_label** (*optional*): The positive class for binary classification metrics (precision, recall, specificity, npv, fpr, jaccard, f1, precision_takahashi, recall_takahashi, auc). By default (`None`) the labels must be 0 and 1 and class 1 is positive. Pass it for other labels, for example `pos_label="yes"` or `pos_label=0`. For auc it is the class that the scores in `y_pred` belong to. Accuracy does not depend on it; regression and detection raise a `ValueError`.
- **\*\*kwargs**: Additional metric-specific parameters

**Returns:**

For classification and regression, a `CIResult`. For detection, what the detection function returns; this is not a `CIResult`.

### The result

| Field | Meaning |
|---|---|
| `estimate` | The metric value |
| `ci_lower`, `ci_upper` | The bounds of the confidence interval |
| `method` | The CI method that was used |
| `confidence` | The confidence level, for example `0.95` |
| `n` | The number of rows |
| `n_resamples` | The number of bootstrap resamples, for bootstrap methods |
| `seed` | The seed that was used, for bootstrap methods |
| `resampling_unit`, `n_groups` | With `groups=`: `"group"` and the number of groups. `None` otherwise. |
| `warnings` | A list of [warning codes](../getting-started/error-codes.md), empty when there is nothing to report |
| `metric` | The metric name |

`result.to_dict()` and `result.to_json()` give all fields, with the versions of infer-ci, numpy, scipy and Python.

**Reading the result the old way.** Up to 0.3.0 `evaluate()` returned a tuple. A `CIResult` is that tuple, with the named fields added, so code written for the tuple keeps working:

```python
value, (lower, upper) = evaluator.evaluate(...)
value, ci = evaluator.evaluate(...)
result[0], result[1][0], len(result)
result == (value, (lower, upper))
isinstance(result, tuple)          # True
json.dumps(result)                 # '[0.9, [0.6, 0.98]]'
sorted(results.values())           # by value
```

The numbers in the tuple are `numpy.float64`; the named fields are plain Python floats. The tuple is fixed when the result is created, so `result.estimate`, `result.ci_lower`, `result.ci_upper` and `result.extra` cannot be assigned; use `dataclasses.replace(result, estimate=...)` for a changed copy. `tuple(result)` gives the plain tuple without the fields.

**A value that is missing.** When a value or a bound cannot be computed, the named field is `None` and JSON has `null`. The result then carries a warning code that says why: `VALUE_UNDEFINED` when the value itself could not be computed, `INTERVAL_UNDEFINED` when only the interval is missing. Read the old way, a missing value is NaN, so that `f"{lower:.3f}"` and `np.isnan(lower)` keep working. For JSON without NaN, use `result.to_json()`; `json.dumps(result)` writes the tuple, with `NaN`.

**Without an interval.** With `compute_ci=False` the result holds the value only: `ci_lower`, `ci_upper` and `method` are `None`, and nothing is resampled. Read `result.estimate`, or call `float(result)`. Up to 0.3.0 this call returned a plain number for some metrics and, for most classification metrics with a bootstrap method, the value with an interval; see the changelog.

**With a plot.** With `plot=True` and a bootstrap method, the result unpacks into three items, `value, (lower, upper), plot_path`, as before. The path is also in `result.extra["plot_path"]`.

## Method Selection Guide

### When to use analytical methods (Classification)

- **wilson**: Recommended for most binary classification metrics (accuracy, precision, recall)
- **normal**: Simple, but covers badly for small samples and for values near 0 or 1
- **agresti_coull**: Good alternative to Wilson
- **beta/jeffreys**: Conservative intervals, good for small samples
- **binom_test**: Exact method, computationally intensive

### When to use bootstrap methods

- **bootstrap_bca**: Recommended default, corrects for bias and skewness
- **bootstrap_percentile**: Simpler alternative, good for symmetric distributions
- **bootstrap_basic**: Basic method, less accurate than BCA

### When to use jackknife

- **jackknife**: Good for small samples, less computationally intensive than bootstrap

### When to use Takahashi methods

- **takahashi**: Specifically for multi-class F1, precision, recall with macro/micro averaging

## Error Handling

```python
# Invalid task
try:
    evaluator.evaluate(y_true, y_pred, task='invalid', metric='accuracy')
except ValueError as e:
    print(e)  # Unknown task type: invalid. Use 'classification', 'regression', or 'detection'

# Invalid metric for task
try:
    evaluator.evaluate(y_true, y_pred, task='regression', metric='accuracy')
except ValueError as e:
    print(e)  # Unknown regression metric: accuracy. Available: mae, mse, ...

# Invalid method
try:
    evaluator.evaluate(y_true, y_pred, task='regression', metric='mae', method='wilson')
except ValueError as e:
    print(e)  # Unknown regression method: wilson. Available: bootstrap_bca, ...
```

## See Also

- [Classification Metrics](classification/accuracy_score.md)
- [Regression Metrics](regression/mae.md)
- [Detection Metrics](detection/map.md)
- [CI Methods Guide](../research/method-selection.md)
