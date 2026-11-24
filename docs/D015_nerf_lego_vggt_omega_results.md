# D015 NeRF Synthetic LEGO 궤도 이미지 VGGT-Ω 테스트

공개 NeRF Synthetic Blender LEGO 장면에서 카메라 궤도를 따라 인덱스 0, 25, 50, 75 이미지를 가져와 VGGT-Ω에 한 번에 입력했다. 3DGS와 NeRF에서 자주 쓰이는 물체 중심 궤도 장면이다. 이 샘플은 실제 턴테이블 촬영이 아니라 고정된 합성 물체를 둘러싼 합성 카메라 뷰다. 원본은 800×800 RGBA이며 알파를 흰 배경에 합성하고 512×512로 축소했다. 가중치 체크포인트, GPU, 입력 이미지 SHA-256, 추론 시간은 결과 manifest에 기록했다.

## 확인한 결과

공동 추론은 RTX 5060에서 약 3.45초, peak allocation 약 5,033 MiB로 완료됐다. 예측 카메라 자세로 네 시점의 깊이맵을 하나의 상대 좌표계에 역투영해 PLY를 만들었다. 전체 점군은 1,048,576점이다.

측면 렌더에서 물체 외곽 주변과 작은 부품 사이에 깊이 방향으로 흩어진 점들이 보인다. 흰 배경도 RGB 입력에 포함해 전체 점군에는 넓은 배경 면이 생긴다. 원본 RGBA 알파를 이용해 배경을 제외한 별도 점군도 만들었다. 그 결과에도 외곽 주변 점 번짐과 일부 내부 구조의 불규칙성이 보인다. 이번 확인은 정성적이다. NeRF Synthetic 깊이 정답으로 오차를 계산하거나 flying-point를 수치화하지 않았다. PLY는 VGGT-Ω의 예측된 상대 스케일이다.

## 파일

- `results/D015-nerf-synthetic-lego-003/flying_points_preview.png` 전체와 전경 마스크 점군의 정면·측면 비교
- `results/D015-nerf-synthetic-lego-003/input_depth_confidence.png` 네 입력 시점, VGGT-Ω 깊이, confidence
- `results/D015-nerf-synthetic-lego-003/lego_joint4.ply` 네 시점 병합 점군
- `results/D015-nerf-synthetic-lego-003/lego_foreground_only.ply` 원본 RGBA 알파를 이용해 흰 배경을 제거한 점군
- `results/D015-nerf-synthetic-lego-003/predictions.npz` 이미지별 깊이, confidence, K, 포즈
- `data/D015-nerf-synthetic-lego-001/` 선택한 원본 이미지 4장
- `experiments/D015_nerf_lego_vggt_omega.py` 추론 및 PLY 생성
- `experiments/D015_render_lego_artifacts.py` 전경·전체 비교 렌더

NeRF Synthetic의 LEGO 리소스 설명에는 800×800 이미지와 카메라 변환 메타데이터가 제공된다고 기록돼 있다. 이 실험은 모델이 예측한 카메라를 사용했고 원본 변환을 평가에는 사용하지 않았다. LEGO 모델 저작자 표기는 원본 데이터 카드의 Heinzelnisse/CC-BY-NC다.
