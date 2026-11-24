# C001 | VGGT‑Ω confidence와 GT 깊이 오차

**상태 · 완료.** Hypersim `ai_001_001`의 저장된 VGGT‑Ω 예측을 평가했다. 프레임 0의 GT 경계대 바깥 187,797픽셀로 공통 스케일 2.97733212를 구하고 프레임 10·20·30을 평가했다. 원본 RGB·GT 파일 해시와 저장된 추론 RGB의 정렬을 확인했다. 원본 GT는 B001과 같은 최근접 샘플링으로 512×384에 맞췄다.

| 평가 영역 | 전체 MAE | Confidence 하위 20% | 중간 60% | 상위 20% |
|---|---:|---:|---:|---:|
| 전체 | 2.16 cm | 5.90 cm | 1.18 cm | 1.36 cm |
| GT 경계대 | 12.81 cm | 12.92 cm | 4.43 cm (286픽셀) | 0.32 cm (2픽셀) |
| 경계대 바깥 | 1.71 cm | 4.18 cm | 1.18 cm | 1.36 cm |

수치는 각 구간에 유효점이 있는 프레임의 동일 가중 평균이다. Confidence는 프레임 전체 유효 픽셀에서 나누고 모든 영역에 같은 기준을 적용했다. GT 경계대 25,391픽셀 중 25,103픽셀(98.9%)이 confidence 하위 20%였다. 경계대 밖에서도 하위 20%의 MAE가 높았다. 중간 구간의 전체 MAE가 상위 구간보다 낮았으므로 confidence를 절대 오차의 크기로 직접 해석하기는 어렵다. 하위 구간에서 상대오차 5% 초과 비율은 전체에서 9.04%, 경계대 안에서 27.95%, 경계대 밖에서 3.00%였다.

원본 RGB에 오류가 많은 곳에서 confidence가 낮게 나온 관찰은 다른 테스트 샘플에서 얻었다. C001의 `ai_001_001`에서는 해당 관찰의 재현 여부를 판단하지 않는다. 창 가리개와 무늬 타일의 영역별 수치와 깊이 단면은 같은 장면 안에서 고른 참고 자료다.

- [프레임별 지표](../results/C001-confidence-error-001/metrics_frames.csv)와 [동일 가중 평균](../results/C001-confidence-error-001/metrics_equal_frame_mean.csv)
- [프레임 10](../results/C001-confidence-error-001/frame_10_diagnostic.png), [프레임 20](../results/C001-confidence-error-001/frame_20_diagnostic.png), [프레임 30](../results/C001-confidence-error-001/frame_30_diagnostic.png), [깊이 단면](../results/C001-confidence-error-001/soft_surface_profiles.png)
- [평가 배열과 마스크](../results/C001-confidence-error-001/evaluation_arrays.npz), [입력 및 ROI 기록](../results/C001-confidence-error-001/manifest.json), [재현 코드](../experiments/C001_confidence_error.py)
