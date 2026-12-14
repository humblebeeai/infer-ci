# RMSE (평균 제곱근 오차)

## 개요

평균 제곱근 오차(Root Mean Squared Error, RMSE)는 평균 제곱 오차(MSE)에 제곱근을 적용한 회귀 평가 지표입니다. 실제값과 예측값 사이의 오차를 원래 데이터와 같은 단위로 나타냅니다.

## 수식

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

- \(n\): 데이터 개수
- \(y_i\): 실제값
- \(\hat{y}_i\): 예측값

## 실행 예제

```python
from infer_ci import rmse

y_true = [3.0, -0.5, 2.0, 7.0]
y_pred = [2.5, 0.0, 2.0, 8.0]

result = rmse(y_true, y_pred, compute_ci=False)
print(result)
```

실행 결과:

```text
0.6123724356957945
```

RMSE는 0 이상의 값을 가지며, 값이 작을수록 예측값이 실제값에 가깝다는 의미입니다.

## 주요 매개변수

- `y_true`: 실제값
- `y_pred`: 예측값
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `method`: 신뢰구간 계산 방법 (기본값: `bootstrap_bca`)
- `compute_ci`: 신뢰구간 계산 여부
- `plot`: 결과 시각화 여부

## API Reference

::: infer_ci.regression_metrics.rmse

## 관련 지표

- [MSE](mse.md)
- [R2 Score](r2_score.md)
- [MAE](mae.md)
