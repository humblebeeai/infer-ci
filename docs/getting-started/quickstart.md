# Quick Start

**Language / 언어:** **English** | [한국어](quickstart.ko.md)

Get up and running with infer-ci in 5 minutes.

## Installation

```bash
pip install infer-ci
```

infer-ci requires Python 3.10 or newer. For virtual environment setup and other installation options, see [Installation](installation.md).

## Your First Evaluation

`MetricEvaluator.evaluate()` takes your true labels and model predictions and returns the metric value together with its confidence interval (CI).

### Inputs

| Argument | Description |
|---|---|
| `y_true` | Ground-truth values. A 1-D NumPy array or list. For binary classification, use `0`/`1` labels. For regression, use numbers. |
| `y_pred` | Model predictions, in the same order and with the same length as `y_true`. For classification, use predicted labels (not probabilities). |
| `task` | Type of problem: `'classification'`, `'regression'` or `'detection'`. |
| `metric` | Metric to compute, for example `'accuracy'` or `'mae'`. See [Available Metrics](#available-metrics). |

### Main options

| Option | Default | Description |
|---|---|---|
| `method` | `'bootstrap_bca'` (`'bootstrap_percentile'` with `groups`) | How the CI is calculated. Analytical methods such as `'wilson'` give the same result every run. Bootstrap methods (`'bootstrap_*'`) resample the data randomly. See [Available CI Methods](#available-ci-methods). |
| `confidence_level` | `0.95` | Confidence level of the interval. `0.95` gives a 95% CI. |
| `n_resamples` | `9999` | Number of bootstrap resamples. Used only by bootstrap methods. |
| `seed` | `None` | Seed for bootstrap methods. Set it (for example `seed=42`) to reproduce the CI with the same data and library versions. If you set none, one is drawn and recorded in `result.seed`. `random_state=42`, the name up to 0.3.0, still works. |
| `groups` | `None` | One group ID per row, for example the person a row belongs to. Use it when the same person appears in many rows: the bootstrap then draws whole people, and the interval is not too narrow. Works for 8 classification and 5 regression metrics; see [Repeated Observations](../api-docs/MetricEvaluator.md#repeated-observations-groups). |
| `compute_ci` | `True` | If `False`, no interval is computed and the result holds the metric value only. |

### Return value

For the classification and regression examples below, `evaluate()` returns a result object (a `CIResult`). You can unpack it:

```python
value, (lower, upper) = evaluator.evaluate(...)
```

- `value`: the metric computed on your data.
- `(lower, upper)`: the lower and upper bounds of the confidence interval.

Or keep the object and read it by name:

```python
result = evaluator.evaluate(...)
result.estimate, result.ci_lower, result.ci_upper   # the same three numbers
result.method, result.seed, result.warnings         # how they were computed
```

The examples below unpack the interval as `ci` and read the bounds with `ci[0]` and `ci[1]`. With `compute_ci=False`, the result holds the value only: read `result.estimate`. See [MetricEvaluator](../api-docs/MetricEvaluator.md#the-result) for all fields.

### Classification Example

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample binary classification data
y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

# Initialize evaluator
evaluator = MetricEvaluator()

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

**Output:**
```
Accuracy: 0.900
95% CI: [0.596, 0.982]
```

The Wilson interval is calculated with a formula, so this example prints the same result every time.

### Regression Example

```python
from infer_ci import MetricEvaluator
import numpy as np

# Sample regression data
y_true = np.array([3.0, -0.5, 2.0, 7.0, 5.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0, 4.5])

# Initialize evaluator
evaluator = MetricEvaluator()

# Compute MAE with bootstrap
mae, ci = evaluator.evaluate(
    y_true=y_true,
    y_pred=y_pred,
    task='regression',
    metric='mae',
    method='bootstrap_bca',
    n_resamples=2000,
    random_state=42
)

print(f"MAE: {mae:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
MAE: 0.500
95% CI: [0.200, 0.800]
```

Bootstrap methods resample the data randomly. With `random_state=42`, the CI is reproducible with the same data and library versions. Without `random_state`, the CI can change slightly from run to run, while the MAE itself stays the same.

While the bootstrap runs, a progress bar such as `Bootstrap CI (BCA): 100%|...| 2006/2006` is also displayed. For the BCa method the total is `n_resamples + number of samples + 1` (here 2000 + 5 + 1), because BCa also runs extra calculations to adjust the interval.

## Alternative: Direct Function Calls

You can also use metric functions directly:

```python
from infer_ci import accuracy_score, mae
import numpy as np

# Classification
y_true = np.array([0, 1, 1, 0, 1])
y_pred = np.array([0, 1, 1, 0, 0])

acc, ci = accuracy_score(y_true, y_pred, method='wilson')
print(f"Accuracy: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# Regression
y_true = np.array([3.0, -0.5, 2.0, 7.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0])

mae_val, ci = mae(y_true, y_pred)
print(f"MAE: {mae_val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

## Common Workflows

### 1. Evaluating Multiple Metrics

```python
from infer_ci import MetricEvaluator
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1])

evaluator = MetricEvaluator()

metrics = ['accuracy', 'precision', 'recall', 'f1']

for metric in metrics:
    value, ci = evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

**Output:**
```
Accuracy    : 0.900 [0.596, 0.982]
Precision   : 1.000 [0.566, 1.000]
Recall      : 0.833 [0.436, 0.970]
F1          : 0.909 [0.732, 1.000]
```

### 2. Comparing CI Methods

```python
from infer_ci import accuracy_score
import numpy as np

y_true = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1])
y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1])

methods = ['wilson', 'normal', 'bootstrap_bca']

for method in methods:
    acc, ci = accuracy_score(y_true, y_pred, method=method, n_resamples=2000)
    width = ci[1] - ci[0]
    print(f"{method:15s}: [{ci[0]:.3f}, {ci[1]:.3f}] (width: {width:.3f})")
```

**Output:**
```
wilson         : [0.621, 0.963] (width: 0.341)
normal         : [0.695, 1.000] (width: 0.305)
bootstrap_bca  : [0.600, 1.000] (width: 0.400)
```

### 3. Multi-Class Classification

```python
from infer_ci import classification_report_with_ci
import numpy as np

y_true = [0, 1, 2, 2, 2, 1, 1, 1, 0, 2, 2, 1, 0, 2, 2, 1, 2, 2, 1, 1]
y_pred = [0, 1, 0, 0, 2, 1, 1, 1, 0, 2, 2, 1, 0, 1, 2, 1, 2, 2, 1, 1]

classification_report_with_ci(y_true, y_pred)
```

**Output:**
```
     Class  Precision  Recall  F1-Score    Precision CI       Recall CI   F1-Score CI  Support
0  Class 0      0.600   1.000     0.750  (0.231, 0.882)    (0.439, 1.0)  (0.415, 1.0)        3
1  Class 1      0.889   1.000     0.941   (0.565, 0.98)    (0.676, 1.0)  (0.826, 1.0)        8
2  Class 2      1.000   0.667     0.800     (0.61, 1.0)  (0.354, 0.879)  (0.578, 1.0)        9
3    micro      0.850   0.850     0.850    (0.694, 1.0)    (0.694, 1.0)  (0.694, 1.0)       20
4    macro      0.830   0.889     0.830  (0.671, 0.988)  (0.786, 0.992)  (0.656, 1.0)       20
```

## Available Metrics

### Classification Metrics

```python
from infer_ci import MetricEvaluator

evaluator = MetricEvaluator()
print(evaluator.get_available_metrics('classification'))
```

- `accuracy` - Overall accuracy
- `precision` - Positive Predictive Value
- `recall` - True Positive Rate
- `f1` - F1 Score
- `specificity` - True Negative Rate
- `npv` - Negative Predictive Value
- `fpr` - False Positive Rate
- `auc` - ROC AUC Score
- `jaccard` - Jaccard score of the positive class
- `precision_takahashi`, `recall_takahashi` - Precision and recall with macro or micro averaging

### Regression Metrics

```python
print(evaluator.get_available_metrics('regression'))
```

- `mae` - Mean Absolute Error
- `mse` - Mean Squared Error
- `rmse` - Root Mean Squared Error
- `r2` - R² Score
- `mape` - Mean Absolute Percentage Error
- `iou` - Intersection over Union
- `med_abs_err` - Median Absolute Error
- `mean_bia_dev` - Mean Bias Deviation
- `huber_loss` - Huber Loss
- `exp_var_score` - Explained Variance
- `sym_mean_abs_per_error` - Symmetric Mean Absolute Percentage Error
- `rmse_log` - RMSE of the logarithms
- `adjusted_r2_score` - Adjusted R² (needs `num_features`)
- `p95_abs_err` - 95% of the errors are this size or smaller
- `median_err` - The middle error, with its sign

### Detection Metrics

```python
print(evaluator.get_available_metrics('detection'))
```

- `map` - mean Average Precision @0.5:0.95
- `map50` - mean Average Precision @0.5
- `precision` - Detection precision
- `recall` - Detection recall

## Available CI Methods

### For Classification

```python
print(evaluator.get_available_methods('classification'))
```

**Analytical methods:**
- `wilson` - Wilson score (recommended)
- `normal` - Normal approximation
- `agresti_coull` - Agresti-Coull interval
- `beta` - Clopper-Pearson
- `jeffreys` - Jeffreys interval
- `binom_test` - Binomial test

**Bootstrap methods:**
- `bootstrap_bca` - BCa (recommended)
- `bootstrap_percentile` - Percentile
- `bootstrap_basic` - Basic

**For some metrics only:**
- `takahashi` - For `f1`, `precision_takahashi` and `recall_takahashi`
- `delong` - For `auc`

### For Regression

```python
print(evaluator.get_available_methods('regression'))
```

- `bootstrap_bca` - Bootstrap BCa (default)
- `bootstrap_percentile` - Bootstrap percentile
- `bootstrap_basic` - Basic bootstrap
- `jackknife` - Jackknife resampling

## Real-World Example

### Evaluating a Scikit-Learn Model

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from infer_ci import MetricEvaluator
import numpy as np

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Binary classification (class 0 vs rest)
y_binary = (y == 0).astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.3, random_state=42
)

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluate with confidence intervals
evaluator = MetricEvaluator()

for metric in ['accuracy', 'precision', 'recall', 'f1']:
    value, ci = evaluator.evaluate(
        y_true=y_test,
        y_pred=y_pred,
        task='classification',
        metric=metric,
        method='wilson'
    )
    print(f"{metric.capitalize():12s}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

## Next Steps

- [Examples](examples.md)
- [Object Detection Guide](../object-detection-metrics-usage.md)
- [MetricEvaluator API](../api-docs/MetricEvaluator.md)
- [API Reference](../api-docs/index.md)

## Common Parameters

`MetricEvaluator.evaluate()` and the metric functions accept these parameters (see [Main options](#main-options) for details):

- `method` - CI calculation method. `evaluate()` uses `'bootstrap_bca'` by default. Metric functions called directly have their own defaults; for example, `accuracy_score()` uses `'wilson'` and `mae()` uses `'bootstrap_bca'`.
- `confidence_level` - Confidence level (default: 0.95)
- `n_resamples` - Number of bootstrap resamples (default: 9999, bootstrap methods only)
- `random_state` - Random seed for bootstrap methods (default: None)
- `compute_ci` - Whether to compute CI (default: True)
- `plot` - Generate visualization (default: False, bootstrap only)

## Tips

1. **Wilson method** is recommended for binary classification metrics
2. **Bootstrap BCa** is the default method of `evaluate()` and works well for most cases
3. Use `random_state` for reproducible results
4. The default `n_resamples=9999` gives stable CIs; use a smaller value (e.g., 2000) for faster runs
5. Use `plot=True` with bootstrap methods to visualize the distribution

## Getting Help

- 📖 [Full Documentation](https://infer.humblebee.ai)
- 💬 [GitHub Discussions](https://github.com/humblebeeai/infer-ci/discussions)
- 🐛 [Report Issues](https://github.com/humblebeeai/infer-ci/issues)
