# f1_score

Compute the F1 score with a confidence interval.

[한국어](f1_score.ko.md)

::: infer_ci.classification.f1.f1_score
    options:
      show_root_heading: true
      show_source: true

## Overview

F1 is the harmonic mean of precision and recall. It is high only when both are high, so it is a common single number for imbalanced data, where accuracy can look good even if the model misses most positives.

## Mathematical Definition

$$
\text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}}
$$

Where:
- TP = True Positives
- FP = False Positives
- FN = False Negatives

## Examples

### Basic Usage

```python
from infer_ci import f1_score

# 11 real positives: 8 found, 3 missed. 9 real negatives: 2 false alarms.
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

f1, ci = f1_score(y_true, y_pred)
print(f"F1: {f1:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
F1: 0.762
95% CI: [0.559, 0.965]
```

Precision is 0.800 and recall is 0.727, so F1 is 0.762. The interval is wide because there are only 20 rows.

### Bootstrap interval with a seed

```python
f1, ci = f1_score(y_true, y_pred, method="bootstrap_percentile",
                   n_resamples=2000, random_state=42)
print(f"F1: {f1:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
F1: 0.762 [0.500, 0.929]
```

A bootstrap interval resamples the rows. Set `random_state` so the same data always gives the same interval.

## Parameters

- **y_true** (*list or array*): True labels. 0 and 1 for binary data, or class labels for more than two classes.
- **y_pred** (*list or array*): Predicted labels, in the same order.
- **confidence_level** (*float, optional*): Confidence level of the interval, between 0 and 1. Default: 0.95.
- **average** (*str, optional*): `'binary'`, `'micro'` or `'macro'`. Default `None`: `'binary'` (the score of class 1) when the labels are only 0 and 1, `'micro'` otherwise.
- **method** (*str, optional*): How the interval is computed. Default: `'takahashi'`. For 0 and 1 labels, F1 uses the **delta method**; F1 is not a single proportion, so Wilson does not apply. Bootstrap: `'bootstrap_bca'`, `'bootstrap_percentile'`, `'bootstrap_basic'`.
- **compute_ci** (*bool, optional*): Whether to compute the interval. Default: True.
- **n_resamples** (*int, optional*): Number of bootstrap resamples (bootstrap methods only).
- **random_state** (*int, optional*): Seed for the bootstrap, so the same data always gives the same interval (bootstrap methods only). `seed` is another name for it; pass one of the two.

## Returns

- **f1** (*float*): The F1 score (between 0 and 1).
- **ci** (*tuple*): The confidence interval `(lower, upper)`. Only when `compute_ci=True`; otherwise only the value is returned.

## Notes

✅ **Good for:**
- Imbalanced data, where positives are rare
- You want one number that needs both precision and recall to be high

❌ **Not recommended for:**
- False positives and false negatives have very different costs (report [precision_score](precision_score.md) and [recall_score](recall_score.md) separately)

Small test sets give wide intervals. Always report the interval with the value.

## See Also

- [precision_score](precision_score.md) - Share of positive predictions that are correct
- [recall_score](recall_score.md) - Share of real positives found
- [accuracy_score](accuracy_score.md) - Share of all predictions that are correct
