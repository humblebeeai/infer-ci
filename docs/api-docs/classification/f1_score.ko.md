# F1 Score (F1 점수)

## 개요

F1 점수는 정밀도(Precision)와 재현율(Recall)의 조화평균입니다. 두 지표를 함께 고려하여 분류 모델의 성능을 평가합니다.

## 수식

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

또는,

\[
F1 = \frac{2TP}{2TP + FP + FN}
\]

- TP (True Positive): 실제 양성을 양성으로 예측한 수
- FP (False Positive): 실제 음성을 양성으로 잘못 예측한 수
- FN (False Negative): 실제 양성을 음성으로 잘못 예측한 수

## 실행 예제

```python
from infer_ci import f1_score

# 11 real positives: 8 found, 3 missed. 9 real negatives: 2 false alarms.
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

f1, ci = f1_score(y_true, y_pred)
print(f"F1: {f1:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

실행 결과:

```text
F1: 0.762
95% CI: [0.559, 0.965]
```

정밀도 0.800과 재현율 0.727의 조화평균이므로 F1은 0.762입니다. 데이터가 20개뿐이라 95% 신뢰구간이 넓습니다.

## 주요 매개변수

- `y_true`: 실제 정답 레이블
- `y_pred`: 모델의 예측 레이블
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `average`: 평가 방식 (`binary`, `micro`, `macro`)
- `method`: 신뢰구간 계산 방법
- `compute_ci`: 신뢰구간 계산 여부
- `n_resamples`, `random_state`: 부트스트랩 방법에서 반복 횟수와 시드

## API Reference

::: infer_ci.classification.f1.f1_score

## 관련 지표

- [Precision Score](precision_score.md)
- [Recall Score](recall_score.md)
- [Accuracy Score](accuracy_score.md)
