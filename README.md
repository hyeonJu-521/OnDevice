# OnDevice
2026-2학기 온디바이스 팀프로젝트

A파트 최준원의 학습 코드와 결과는 `project/`에 있습니다.

- [A파트 설명과 실행 방법](project/README.md)
- [s1·s2·s3 실제 학습 결과](project/docs/A_실행결과.md)
- [실험 설정](project/docs/A_실험설정.md)
- [정확도와 학습 시간](project/results/log.csv)

원본·일반 FT·KD를 시드마다 60에폭 학습했습니다. 코드, 공통 split, 실제 검증·테스트 로짓 18개와 결과 기록이 있습니다. 원본 CIFAR 데이터는 올리지 않았습니다.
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
