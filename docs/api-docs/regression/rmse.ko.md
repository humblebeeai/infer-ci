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

y_true = [3.0, -0.5, 2.0, 7.0, 4.2, 1.1, 5.5, 6.3, 2.8, 3.9,
          0.4, 4.8, 5.1, 2.2, 6.9, 3.3, 1.7, 4.4, 5.9, 2.6]
y_pred = [2.5, 0.0, 2.0, 8.0, 4.0, 1.5, 5.0, 6.8, 3.1, 3.5,
          0.9, 4.6, 5.6, 2.0, 6.2, 3.6, 1.2, 4.9, 5.4, 2.9]

value, ci = rmse(y_true, y_pred, n_resamples=2000, random_state=42)
print(f"RMSE: {value:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

실행 결과:

```text
RMSE: 0.472
95% CI: [0.397, 0.606]
```

예측값은 실제값과 평균적으로 약 0.47만큼 차이가 납니다(데이터와 같은 단위).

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

::: infer_ci.regression.root_mean_squared_error.rmse

## 관련 지표

- [MSE](mse.md)
- [R2 Score](r2_score.md)
- [MAE](mae.md)
