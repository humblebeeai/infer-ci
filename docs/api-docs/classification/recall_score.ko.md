# Recall Score (재현율)

## 개요

재현율(Recall)은 실제 양성인 데이터 중 모델이 양성으로 올바르게 예측한 데이터의 비율입니다. 실제 양성을 얼마나 놓치지 않고 찾아내는지 평가합니다.

## 수식

\[
Recall = \frac{TP}{TP + FN}
\]

- TP (True Positive): 실제 양성을 양성으로 예측한 수
- FN (False Negative): 실제 양성을 음성으로 잘못 예측한 수

## 실행 예제

```python
from infer_ci import recall_score

# 11 real positives: 8 found, 3 missed. 9 real negatives: 2 false alarms.
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

recall, ci = recall_score(y_true, y_pred)
print(f"Recall: {recall:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

실행 결과:

```text
Recall: 0.727
95% CI: [0.434, 0.903]
```

실제 양성 11개 중 8개를 찾았으므로 재현율은 0.727입니다. 실제 양성이 11개뿐이라 95% 신뢰구간이 넓습니다.

## 주요 매개변수

- `y_true`: 실제 정답 레이블
- `y_pred`: 모델의 예측 레이블
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `average`: 평가 방식 (`binary`, `micro`, `macro`)
- `method`: 신뢰구간 계산 방법
- `compute_ci`: 신뢰구간 계산 여부
- `n_resamples`, `random_state`: 부트스트랩 방법에서 반복 횟수와 시드

## API Reference

::: infer_ci.classification.recall.recall_score

## 관련 지표

- [Precision Score](precision_score.md)
- [F1 Score](f1_score.md)
- [Accuracy Score](accuracy_score.md)
