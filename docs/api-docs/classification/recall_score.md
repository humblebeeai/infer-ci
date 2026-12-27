# recall_score

Compute recall (sensitivity, true positive rate) with a confidence interval.

[한국어](recall_score.ko.md)

::: infer_ci.classification.recall.recall_score
    options:
      show_root_heading: true
      show_source: true

## Overview

Recall is the share of real positives that the model finds. Use it when a missed positive is costly, for example a defect that goes unnoticed.

## Mathematical Definition

$$
\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}
$$

Where:
- TP = True Positives: positives predicted as positive
- FN = False Negatives: positives predicted as negative

## Examples

### Basic Usage

```python
from infer_ci import recall_score

# 11 real positives: 8 found, 3 missed. 9 real negatives: 2 false alarms.
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

recall, ci = recall_score(y_true, y_pred)
print(f"Recall: {recall:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
Recall: 0.727
95% CI: [0.434, 0.903]
```

The model finds 8 of the 11 real positives, so recall is 0.727. With only 11 positives, the 95% interval is wide: from about 0.43 to 0.90.

### Bootstrap interval with a seed

```python
recall, ci = recall_score(y_true, y_pred, method="bootstrap_percentile",
                           n_resamples=2000, random_state=42)
print(f"Recall: {recall:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
```

Output:
```
Recall: 0.727 [0.444, 1.000]
```

A bootstrap interval resamples the rows. Set `random_state` so the same data always gives the same interval.

## Parameters

- **y_true** (*list or array*): True labels. 0 and 1 for binary data, or class labels for more than two classes.
- **y_pred** (*list or array*): Predicted labels, in the same order.
- **confidence_level** (*float, optional*): Confidence level of the interval, between 0 and 1. Default: 0.95.
- **average** (*str, optional*): `'binary'`, `'micro'` or `'macro'`. Default `None`: `'binary'` (the score of class 1) when the labels are only 0 and 1, `'micro'` otherwise.
- **method** (*str, optional*): How the interval is computed. Default: `'takahashi'`. For 0 and 1 labels, recall is a single proportion, so `'takahashi'` uses the **Wilson** interval; other proportion methods such as `'agresti_coull'` also work. Bootstrap: `'bootstrap_bca'`, `'bootstrap_percentile'`, `'bootstrap_basic'`.
- **compute_ci** (*bool, optional*): Whether to compute the interval. Default: True.
- **n_resamples** (*int, optional*): Number of bootstrap resamples (bootstrap methods only).
- **random_state** (*int, optional*): Seed for the bootstrap, so the same data always gives the same interval (bootstrap methods only). `seed` is another name for it; pass one of the two.

## Returns

- **recall** (*float*): The recall (between 0 and 1).
- **ci** (*tuple*): The confidence interval `(lower, upper)`. Only when `compute_ci=True`; otherwise only the value is returned.

## Notes

✅ **Good for:**
- Missing a positive is costly
- You want to know how many real positives the model finds

❌ **Not recommended for:**
- False alarms matter more (use [precision_score](precision_score.md))
- You need one number that balances both (use [f1_score](f1_score.md))

Small test sets give wide intervals. Always report the interval with the value.

## See Also

- [precision_score](precision_score.md) - Share of positive predictions that are correct
- [f1_score](f1_score.md) - Harmonic mean of precision and recall
- [accuracy_score](accuracy_score.md) - Share of all predictions that are correct
