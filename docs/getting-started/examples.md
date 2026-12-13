---
title: Examples
---

# 🚸 Examples

## Simple

[**`examples/simple/main.py`**](https://github.com/humblebeeai/infer-ci/blob/main/examples/simple/main.py):

```python
--8<-- "./examples/simple/main.py"
```

## Integrations: DataFrame, scikit-learn, MLflow & W&B

- DataFrame: evaluator.evaluate(df, y_true='label', y_pred='pred', task='classification', metric='accuracy', compute_ci=False)
- scikit-learn: scorer = make_ci_scorer(metric='accuracy', confidence_level=0.95, seed=42); cross_val_score(clf, X, y, cv=3, scoring=scorer)
- MLflow & W&B: log_ci_result_mlflow(res, seed=42); log_ci_result_wandb(res, seed=42)
