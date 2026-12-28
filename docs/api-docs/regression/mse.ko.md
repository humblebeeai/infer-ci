# MSE (평균 제곱 오차)

## 개요

평균 제곱 오차(Mean Squared Error, MSE)는 실제값과 예측값의 차이를 제곱한 후 평균을 계산하는 회귀 평가 지표입니다. 오차가 클수록 제곱으로 인해 더 큰 영향을 받습니다.

## 수식

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

- \(n\): 데이터 개수
- \(y_i\): 실제값
- \(\hat{y}_i\): 예측값

## 실행 예제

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

실행 결과:

```text
MSE: 0.223
95% CI: [0.158, 0.367]
```

평균 제곱 오차는 0.223입니다. `random_state`를 지정했으므로 다시 실행해도 같은 신뢰구간이 나옵니다.

## 주요 매개변수

- `y_true`: 실제값
- `y_pred`: 예측값
- `confidence_level`: 신뢰구간의 신뢰 수준 (기본값: 0.95)
- `method`: 신뢰구간 계산 방법 (기본값: `bootstrap_bca`)
- `compute_ci`: 신뢰구간 계산 여부
- `n_resamples`: 부트스트랩 반복 횟수 (기본값: 9999)
- `random_state`: 같은 데이터에서 같은 구간을 얻기 위한 시드
- `plot`: 결과 시각화 여부

## API Reference

::: infer_ci.regression.mean_squared_error.mse

## 관련 지표

- [RMSE](rmse.md)
- [R2 Score](r2_score.md)
- [MAE](mae.md)
