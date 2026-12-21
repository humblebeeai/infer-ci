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

y_true = [3.0, -0.5, 2.0, 7.0, 4.2, 1.1, 5.5, 6.3, 2.8, 3.9,
          0.4, 4.8, 5.1, 2.2, 6.9, 3.3, 1.7, 4.4, 5.9, 2.6]
y_pred = [2.5, 0.0, 2.0, 8.0, 4.0, 1.5, 5.0, 6.8, 3.1, 3.5,
          0.9, 4.6, 5.6, 2.0, 6.2, 3.6, 1.2, 4.9, 5.4, 2.9]

value, ci = r2_score(y_true, y_pred, n_resamples=2000, random_state=42)
print(f"R²: {value:.3f}")
print(f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
```

실행 결과:

```text
R²: 0.949
95% CI: [0.923, 0.966]
```

모델이 실제값 변동의 약 95%를 설명한다는 의미입니다.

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

::: infer_ci.regression_metrics.r2_score

## 관련 지표

- [MSE](mse.md)
- [RMSE](rmse.md)
- [MAE](mae.md)
