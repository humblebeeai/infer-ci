# precision_score

Compute precision (positive predictive value) with a confidence interval.

[한국어](precision_score.ko.md)

::: infer_ci.classification.precision.precision_score
    options:
      show_root_heading: true
      show_source: true

## Overview

Precision is the share of positive predictions that are correct: of everything the model called positive, how much really was. Use it when a false alarm is costly, for example flagging a good product as defective.

## Mathematical Definition

$$
\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
$$

Where:
- TP = True Positives: positives predicted as positive
- FP = False Positives: negatives predicted as positive

## Examples

### Basic Usage

```python
from infer_ci import precision_score

# 11 real positives: 8 found, 3 missed. 9 real negatives: 2 false alarms.
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

precision, ci = precision_score(y_true, y_pred)
print(f"Precision: {precision:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
Precision: 0.800
95% CI: [0.490, 0.943]
```

8 of the 10 positive predictions are correct, so precision is 0.800. With only 10 positive predictions, the 95% interval is wide: the true precision could be anywhere from about 0.49 to 0.94.

### Bootstrap interval with a seed

```python
precision, ci = precision_score(y_true, y_pred, method="bootstrap_percentile",
                                 n_resamples=2000, random_state=42)
print(f"Precision: {precision:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
Precision: 0.800 [0.500, 1.000]
```

A bootstrap interval resamples the rows. Set `random_state` so the same data always gives the same interval.

## Parameters

- **y_true** (*list or array*): True labels. 0 and 1 for binary data, or class labels for more than two classes.
- **y_pred** (*list or array*): Predicted labels, in the same order.
- **confidence_level** (*float, optional*): Confidence level of the interval, between 0 and 1. Default: 0.95.
- **average** (*str, optional*): `'binary'`, `'micro'` or `'macro'`. Default `None`: `'binary'` (the score of class 1) when the labels are only 0 and 1, `'micro'` otherwise.
- **method** (*str, optional*): How the interval is computed. Default: `'takahashi'`. For 0 and 1 labels, precision is a single proportion, so `'takahashi'` uses the **Wilson** interval; other proportion methods such as `'agresti_coull'` also work. Bootstrap: `'bootstrap_bca'`, `'bootstrap_percentile'`, `'bootstrap_basic'`.
- **compute_ci** (*bool, optional*): Whether to compute the interval. Default: True.
- **n_resamples** (*int, optional*): Number of bootstrap resamples (bootstrap methods only).
- **random_state** (*int, optional*): Seed for the bootstrap, so the same data always gives the same interval (bootstrap methods only). `seed` is another name for it; pass one of the two.

## Returns

- **precision** (*float*): The precision (between 0 and 1).
- **ci** (*tuple*): The confidence interval `(lower, upper)`. Only when `compute_ci=True`; otherwise only the value is returned.

## Notes

✅ **Good for:**
- You want to know how trustworthy a positive prediction is
- False positives are costly

❌ **Not recommended for:**
- Missed positives matter more (use [recall_score](recall_score.md))
- You need one number that balances both (use [f1_score](f1_score.md))

Small test sets give wide intervals. Always report the interval with the value.

## See Also

- [recall_score](recall_score.md) - Share of real positives found
- [f1_score](f1_score.md) - Harmonic mean of precision and recall
- [accuracy_score](accuracy_score.md) - Share of all predictions that are correct
