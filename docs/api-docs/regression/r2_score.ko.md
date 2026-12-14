# R2 Score (결정계수)

## 개요

결정계수(R-squared, R2 Score)는 회귀 모델이 실제 데이터의 변동성을 얼마나 잘 설명하는지 나타내는 평가 지표입니다.

값이 1에 가까울수록 모델의 예측 성능이 좋습니다. 음수도 가능하며, 이는 실제값의 평균을 예측하는 것보다 모델의 성능이 낮다는 의미입니다.

## 수식

\[
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
\]

- \(SS_{res}\): 실제값과 예측값 차이의 제곱합
- \(SS_{tot}\): 실제값과 실제값 평균 차이의 제곱합

## 실행 예제

```python
from infer_ci import r2_score

y_true = [3.0, -0.5, 2.0, 7.0]
y_pred = [2.5, 0.0, 2.0, 8.0]

result = r2_score(y_true, y_pred, compute_ci=False)
print(result)
```

실행 결과:

```text
0.9486081370449679
```

이 결과는 모델이 실제 데이터 변동성의 약 94.86%를 설명한다는 의미입니다.

## 주요 매개변수

- `y_true`: 실제값
- `y_pred`: 예측값
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `method`: 신뢰구간 계산 방법 (기본값: `bootstrap_bca`)
- `compute_ci`: 신뢰구간 계산 여부
- `plot`: 결과 시각화 여부

## API Reference

::: infer_ci.regression_metrics.r2_score

## 관련 지표

- [MSE](mse.md)
- [RMSE](rmse.md)
- [MAE](mae.md)
