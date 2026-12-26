# r2_score

Compute the coefficient of determination (R²) with a bootstrap confidence interval.

[한국어](r2_score.ko.md)

::: infer_ci.regression.r2.r2_score
    options:
      show_root_heading: true
      show_source: true

## Overview

R² is the share of the variation in the true values that the predictions explain. 1 is perfect, 0 is no better than always predicting the mean, and it can be negative when the model is worse than that.

## Mathematical Definition

$$
R^2 = 1 - \frac{\sum_{i}\left(y_i - \hat{y}_i\right)^2}{\sum_{i}\left(y_i - \bar{y}\right)^2}
$$

Where:
- $y_i$ = true value
- $\hat{y}_i$ = predicted value
- $\bar{y}$ = mean of the true values

## Examples

### Basic Usage

```python
from infer_ci import r2_score

y_true = [3.0, -0.5, 2.0, 7.0, 4.2, 1.1, 5.5, 6.3, 2.8, 3.9,
          0.4, 4.8, 5.1, 2.2, 6.9, 3.3, 1.7, 4.4, 5.9, 2.6]
y_pred = [2.5, 0.0, 2.0, 8.0, 4.0, 1.5, 5.0, 6.8, 3.1, 3.5,
          0.9, 4.6, 5.6, 2.0, 6.2, 3.6, 1.2, 4.9, 5.4, 2.9]

value, ci = r2_score(y_true, y_pred, n_resamples=2000, random_state=42)
print(f"R²: {value:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
R²: 0.949
95% CI: [0.923, 0.966]
```

The predictions explain about 95% of the variation in the true values.

### Without computing the interval

```python
value = r2_score(y_true, y_pred, compute_ci=False)
print(f"R²: {value:.3f}")
```

Output:
```
R²: 0.949
```

With `compute_ci=False` only the value is returned, not a tuple.

## Parameters

- **y_true** (*list or array*): True values.
- **y_pred** (*list or array*): Predicted values, in the same order.
- **confidence_level** (*float, optional*): Confidence level of the interval, between 0 and 1. Default: 0.95.
- **method** (*str, optional*): Bootstrap method: `'bootstrap_bca'` (default), `'bootstrap_percentile'` or `'bootstrap_basic'`.
- **n_resamples** (*int, optional*): Number of bootstrap resamples. Default: 9999.
- **random_state** (*int, optional*): Seed for the bootstrap, so the same data always gives the same interval. `seed` is another name for it; pass one of the two.
- **compute_ci** (*bool, optional*): Whether to compute the interval. Default: True.
- **plot** (*bool, optional*): Show a histogram of the bootstrap values. Default: False.

## Returns

- **r2_score** (*float*): The R² (1 or less; higher is better).
- **ci** (*tuple*): The confidence interval `(lower, upper)`. Only when `compute_ci=True`; otherwise only the value is returned.

## Notes

✅ **Good for:**
- You want a scale-free number that is easy to compare across datasets
- Explaining how much of the variation a model captures

❌ **Not recommended for:**
- You need the size of the errors (use [rmse](rmse.md) or [mae](mae.md))
- Very small datasets, where R² swings a lot

Small test sets give wide intervals. Always report the interval with the value.

## See Also

- [mse](mse.md) - Mean squared error
- [rmse](rmse.md) - Root mean squared error
- [mae](mae.md) - Mean absolute error
