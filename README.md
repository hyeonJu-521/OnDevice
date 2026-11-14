# OnDevice
2026-2학기 온디바이스 팀프로젝트
## C 판정·설계·지표 (김홍석)

| 파일 | 내용 |
|---|---|
| [압축 0.5 결과](docs/C_results_0.5.md) | C-01~C-04, s1 |
| [압축 0.7 결과](docs/C_results_0.7.md) | 작성 예정 |
| [0.5 대 0.7 비교](docs/C_compare_0.5_0.7_v2.md) | 작성 예정 |

## 전체 파인튜닝
| 파일 | 시드별 링크 |
|---|---|
| 출발 모델 θ0 (`prune_ft`) | [s1](checkpoints/prune_ft_s1.pt) · [s2](checkpoints/prune_ft_s2.pt) · [s3](checkpoints/prune_ft_s3.pt) · [s4](checkpoints/prune_ft_s4.pt) · [s5](checkpoints/prune_ft_s5.pt) |
| 도메인 모델 (`recover_weighted`, 10에폭) | [s1](checkpoints/recover_weighted_ep10_s1_e10.pt) · [s2](checkpoints/recover_weighted_ep10_s2_e10.pt) · [s3](checkpoints/recover_weighted_ep10_s3_e10.pt) · [s4](checkpoints/recover_weighted_ep10_s4_e10.pt) · [s5](checkpoints/recover_weighted_ep10_s5_e10.pt) |
| 기준 모델 (`recover_plain`, 10에폭) | [s1](checkpoints/recover_plain_ep10_s1_e10.pt) · [s2](checkpoints/recover_plain_ep10_s2_e10.pt) · [s3](checkpoints/recover_plain_ep10_s3_e10.pt) · [s4](checkpoints/recover_plain_ep10_s4_e10.pt) · [s5](checkpoints/recover_plain_ep10_s5_e10.pt) |
| 전체 파인튜닝 코드 | [src/full_ft.py](src/full_ft.py) |
| 단위 정의 | [src/units.py](src/units.py) |
| 업데이트 마스크 | [src/update_mask.py](src/update_mask.py) |
| 설정 | [configs/reference.json](configs/reference.json) |
| 검증셋 분할 | [splits/](splits) |
