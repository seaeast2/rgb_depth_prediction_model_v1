# InfiniDepth 원통 표면 보정 결과

실행 폴더는 [cylinder-001](../results/surface-consistency/cylinder-001/)이다. KITTI 볼라드 한 개에서 프레임 0–3을 피팅에, 4–5를 검증에 사용했다. 합성 GT는 반지름 28·45·90 mm 원통에 시점별 깊이 편향과 몸체 굴곡을 넣은 세 장면으로 구성했다. 검증 프레임에서 수동·GT 마스크의 좌우 경계 픽셀과 배경은 깊이 적용에서 제외했다. 투영 윤곽은 그 적용 마스크로 자르기 전 검증 행에서 채점했다.

| 방법 | 합성 봉 전체 MAE | 합성 투영 윤곽 IoU | KITTI 투영 윤곽 IoU |
| --- | ---: | ---: | ---: |
| E1 기준 깊이 | 47.80 mm | — | — |
| E2 단일 시점 점·윤곽 | 66.00 mm | 0.774 | 0.403 |
| E3 다중 시점 점 | 51.41 mm | 0.509 | 0.063 |
| E4 다중 시점 점·윤곽 | 49.74 mm | 0.894 | 0.166 |

합성에서 E4는 E3보다 윤곽이 잘 맞았다. 다만 세 장면 평균 봉 내부 MAE는 47.67 mm에서 51.07 mm로 증가했다. 반지름 90 mm 장면에서만 내부 MAE가 47.94 mm에서 44.79 mm로 감소했다. E4의 추정 반지름 절대오차는 장면별 1.24–4.06 mm였다. KITTI의 E4는 검증 프레임 두 장에서 봉 픽셀 442개 중 90개를 보정했다. E2보다 투영 윤곽 점수가 낮았고 깊이 GT가 없어 미터 단위 개선은 판단할 수 없다.

E5에서는 동일한 클릭·ROI와 E4 원통을 사용했다. KITTI 검증 두 프레임의 수동 마스크 대비 평균 IoU는 RGB·깊이 0.794, DINOv3 추가 0.786이었다. 수동 마스크 밖의 깊이 변경은 두 방식 모두 7픽셀이었다. 이 비교는 수동 ROI를 제공한 단일 볼라드 실험이다.

## 실행 조건과 해석 범위

- E1~E4는 기존 VGGT-O 역깊이 정렬 결과를 공통 입력으로 사용했다. 기존 RANSAC을 봉 제외 조건으로 다시 피팅하지 않았다. 원본 상대 깊이는 E1의 검증 프레임별 카메라 좌표 PLY로 따로 저장했다.
- KITTI에서는 수동으로 볼라드 몸체 픽셀과 교차 난간이 있는 행을 표시했다. 형상 피팅에는 검증 마스크가 들어가지 않았다. 검증 깊이를 적용할 때는 수동 마스크를 사용했으므로, 수동 마스크 안에서 얻은 보정 효과로 해석한다.
- 합성 장면은 무한 원통 교차에 행 범위를 적용해 생성했다. 실제 촬영한 보정 카메라 시퀀스나 독립 LiDAR GT, 합성 RGB에 대한 InfiniDepth 추론, 가림을 고려한 프레임 간 양방향 거리 평가는 이번 실행 범위에 포함되지 않았다. 이중 표면은 측면 이미지와 PLY에서 비교한다.
- 그림의 파랑과 주황은 검증 프레임 4와 5다. KITTI 측면 축은 카메라의 수직 방향을 기준으로 표시했으며 좌표는 VGGT-O 상대 단위다. 배경을 포함한 PLY는 RGB 색상, 봉 확대 PLY는 프레임별 색상이다.

## 재실행

저장소 루트에서 새로운 결과 폴더를 지정한다. 아래 명령의 두 번째와 세 번째는 호스트 RTX 5060에서 실행했다.

```bash
export PYTHONPATH=results/infinidepth-pilot-001/runtime
export MPLCONFIGDIR=/tmp/surface-mpl
export PYTHONDONTWRITEBYTECODE=1
python=/home/hlee221212/works/DumbLLM/.venv/bin/python
run=results/surface-consistency/cylinder-002
"$python" experiments/surface_consistency/run.py "$run"
"$python" experiments/surface_consistency/compare_features.py "$run"
"$python" experiments/surface_consistency/raw_baseline.py "$run"
```
