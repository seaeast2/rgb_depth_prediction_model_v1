# D017 NeRF Synthetic LEGO 프레임 0–7 VGGT-Ω 추론

원본 NeRF Synthetic Blender LEGO 학습 분할의 카메라 궤도에서 인덱스 0–7 연속 이미지 8장을 골라 VGGT-Ω에 공동 입력했다. 이미지 800×800 RGBA를 흰색 배경에 합성한 뒤 384×384로 축소했다. 모델은 RTX 5060에서 공동 추론했으며 GPU 메모리, 체크포인트 해시, 개별 원본 이미지 SHA-256을 manifest에 기록했다.

이 8장은 원본 100장 궤도 중 연속된 첫 8장이다. 따라서 한 바퀴 전체가 아니라 궤도의 일부다. 정면/후면 방향은 별도 판단이 필요하다. 앞선 원본 100장 검사에서 버킷 안쪽이 카메라를 향한 view 65를 LEGO 전면으로 확인했다.

## 결과

여덟 예측 깊이를 VGGT-Ω 예측 포즈로 병합해 1,179,648점의 점군을 생성했다. 입력 RGBA의 alpha가 0.5를 넘는 점만 남긴 전경 PLY는 349,279점이다. 이 마스크는 투명 배경이 만든 점들을 시각화에서 제외한다. 점의 좌표를 보정하지 않는다.

전경 렌더에서 차체 상단의 얇은 프레임, 바퀴와 차체 연결부, 작은 구멍 주변에 분산된 점들이 보인다. 단일 프레임의 잘못된 깊이인지 다중 시점 포즈 정렬에서 생긴 현상인지 판단할 GT 평가를 수행하지 않았다.

## 파일

- `results/D017-nerf-synthetic-lego-001/lego_joint8.ply` 여덟 시점 병합 점군
- `results/D017-nerf-synthetic-lego-001/lego_foreground_alpha_only.ply` 투명 배경 마스크 적용 점군
- `results/D017-nerf-synthetic-lego-001/orbit_inputs_depth.png` 프레임 0–7 RGB와 예측 깊이
- `results/D017-nerf-synthetic-lego-001/orbit_confidence.png` confidence 맵
- `results/D017-nerf-synthetic-lego-001/flying_points_preview.png` 전체와 전경, 정면·측면 방향의 PLY 렌더
- `results/D017-nerf-synthetic-lego-001/orbit_foreground_masks.png` 원본 alpha 전경 마스크
- `results/D017-nerf-synthetic-lego-001/predictions.npz` 깊이, confidence, intrinsics, poses
- `experiments/D017_nerf_lego_vggt_omega.py` 0–7 공동 추론
- `experiments/D017_render_lego_artifacts.py` foreground PLY와 비교 이미지 생성
