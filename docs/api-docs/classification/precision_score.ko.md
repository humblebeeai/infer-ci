# Precision Score (정밀도)

## 개요

정밀도(Precision)는 모델이 양성이라고 예측한 데이터 중 실제로 양성인 데이터의 비율입니다. 양성으로 예측한 결과가 얼마나 정확한지 평가합니다.

## 수식

\[
Precision = \frac{TP}{TP + FP}
\]

- TP (True Positive): 실제 양성을 양성으로 예측한 수
- FP (False Positive): 실제 음성을 양성으로 잘못 예측한 수

## 실행 예제

```python
from infer_ci import precision_score

y_true = [1, 1, 0, 1, 0, 1, 0, 0]
y_pred = [1, 0, 0, 1, 0, 1, 1, 0]

result = precision_score(y_true, y_pred, compute_ci=False)
print(result)

```

실행 결과:

```text
0.7499999812500004
```

이 결과는 양성으로 예측한 데이터의 약 75%가 실제 양성이었다는 의미입니다.

## 주요 매개변수

- `y_true`: 실제 정답 레이블
- `y_pred`: 모델의 예측 레이블
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `average`: 평가 방식 (`binary`, `micro`, `macro`)
- `method`: 신뢰구간 계산 방법
- `compute_ci`: 신뢰구간 계산 여부

## API Reference

::: infer_ci.takahashi_methods.precision_score

## 관련 지표

- [Recall Score](recall_score.md)
- [F1 Score](f1_score.md)
- [Accuracy Score](accuracy_score.md)
