# mse

Compute the mean squared error (MSE) with a bootstrap confidence interval.

[한국어](mse.ko.md)

::: infer_ci.regression.mean_squared_error.mse
    options:
      show_root_heading: true
      show_source: true

## Overview

MSE is the average of the squared differences between the true and the predicted values. Squaring makes large errors count much more than small ones, and the result is in squared units.

## Mathematical Definition

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2
$$

Where:
- $n$ = number of rows
- $y_i$ = true value
- $\hat{y}_i$ = predicted value

## Examples

### Basic Usage

```python
from infer_ci import mse

y_true = [3.0, -0.5, 2.0, 7.0, 4.2, 1.1, 5.5, 6.3, 2.8, 3.9,
          0.4, 4.8, 5.1, 2.2, 6.9, 3.3, 1.7, 4.4, 5.9, 2.6]
y_pred = [2.5, 0.0, 2.0, 8.0, 4.0, 1.5, 5.0, 6.8, 3.1, 3.5,
          0.9, 4.6, 5.6, 2.0, 6.2, 3.6, 1.2, 4.9, 5.4, 2.9]

value, ci = mse(y_true, y_pred, n_resamples=2000, random_state=42)
print(f"MSE: {value:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
MSE: 0.223
95% CI: [0.158, 0.367]
```

The average squared error is 0.223. Run the same code again and you get the same interval, because `random_state` fixes the bootstrap.

### Without computing the interval

```python
value = mse(y_true, y_pred, compute_ci=False)
print(f"MSE: {value:.3f}")
```

Output:
```
MSE: 0.223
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

- **mse** (*float*): The mean squared error (0 or more; lower is better).
- **ci** (*tuple*): The confidence interval `(lower, upper)`. Only when `compute_ci=True`; otherwise only the value is returned.

## Notes

✅ **Good for:**
- Large errors should count much more than small ones
- Comparing models on the same data

❌ **Not recommended for:**
- You want the error in the original units (use [rmse](rmse.md) or [mae](mae.md))
- The data has outliers that should not dominate (use [mae](mae.md))

Small test sets give wide intervals. Always report the interval with the value.

## See Also

- [rmse](rmse.md) - Square root of MSE, in the original units
- [mae](mae.md) - Mean absolute error
- [r2_score](r2_score.md) - Share of the variance explained
