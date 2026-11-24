# D016 NeRF Synthetic LEGO 8시점 궤도 추론

NeRF Synthetic Blender LEGO의 고정된 물체를 둘러싼 합성 카메라 궤도에서 인덱스 0, 12, 25, 37, 50, 62, 75, 87의 8장을 골랐다. 약 45도 간격으로 분포한 이미지다. 실제 회전 턴테이블 촬영은 아니다. 원본 800×800 RGBA 이미지는 흰색에 합성한 뒤 VGGT-Ω 입력 크기 384×384로 축소했다. 모델은 8장을 한 번에 공동 추론했다.

4시점과 시점 수 효과를 비교하기 위해 동일한 384×384 해상도에서 0, 25, 50, 75의 4장 공동 추론도 실행했다. 기존 D015 결과는 512×512였기 때문에 그 결과와 직접 비교하지 않는다.

## 추론과 점군

RTX 5060에서 8시점 공동 추론은 약 5,125 MiB peak allocation을 사용했다. 예측 상대 포즈와 깊이로 8장의 점을 병합해 1,179,648 정점 PLY를 만들었다. 원본 알파 마스크로 흰 배경을 제외한 점군은 349,279 정점이다. 알파 마스크는 시각화용 필터이며 깊이 예측은 그대로다.

4시점 대조 PLY는 589,824 정점, 알파 배경 제외 PLY는 155,512 정점이다.

## 보이는 패턴

8시점 병합 점군에서도 장비 상단 프레임의 얇은 부재, 차체 내부의 작은 구멍과 모서리 주변에 점이 흩어진다. 앞쪽 원형 바퀴 테두리와 노란 외장 연결부에서 점이 표면에서 벗어나거나 촘촘한 격자처럼 겹치는 구간이 보인다. 전경 마스크를 적용해 배경 면을 제외한 뒤에도 이 점 번짐은 남는다.

동일 해상도 4시점과 공통된 네 입력에서, 각 프레임의 foreground 깊이를 각각 중앙값으로 정규화해 비교했다. 프레임별 정규화 깊이 차이의 중앙값은 0.20–0.28%, 90백분위는 0.65–1.44%였다. 두 입력 수에서 네 공통 뷰의 단안 깊이 모양은 대체로 비슷하게 나왔다. 이 수치는 두 VGGT-Ω 추론 간 자기 일치 비교이며 GT 정확도는 아니다.

이번 샘플은 매트한 합성 물체, 흰 배경, 고정된 조명과 규칙적인 카메라 궤도다. 실사 반사·투명 재질을 포함하지 않으며, 점별 flying-point 분류를 위한 3D GT 분석은 하지 않았다.

## 결과

- `results/D016-nerf-synthetic-lego-001/lego_joint8.ply` 8시점 전체 점군
- `results/D016-nerf-synthetic-lego-001/lego_foreground_alpha_only.ply` 배경 마스크 적용 점군
- `results/D016-nerf-synthetic-lego-001/flying_points_preview.png` 전체·전경·정면·측면 비교
- `results/D016-nerf-synthetic-lego-001/orbit_inputs_depth.png` 8장 RGB와 깊이
- `results/D016-nerf-synthetic-lego-001/orbit_confidence.png` 8장 confidence
- `results/D016-nerf-synthetic-lego-001/orbit_foreground_masks.png` 선택 시점과 원본 알파 전경 마스크
- `results/D016-nerf-synthetic-lego-003/` 동일 크기의 4장 대조군
- `experiments/D016_nerf_lego_vggt_omega.py` 추론·전체 점군 생성
- `experiments/D016_render_lego_artifacts.py` 전경 마스크와 비교 렌더

실행 설정, 입력 이미지 SHA-256, 체크포인트 해시, GPU 메모리, 예측 깊이·pose는 각 실행 폴더의 manifest와 NPZ에 기록했다.

## 정면 시점 정정

8장 선택에서는 실제 정면을 포함하지 않았다. 전체 100장 접촉 시트를 확인한 뒤 LEGO 불도저의 버킷 내부가 카메라를 향하는 65번 시점을 정면으로 선택했다. 단일 시점 VGGT-Ω 깊이와 카메라 프레임 PLY는 `results/D016-nerf-synthetic-lego-005/`에 별도 저장했다. 이는 앞서 view 0 점군을 정면이라 부른 표시를 바로잡는다.
