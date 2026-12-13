# 실험 결과 목록

## 2026-12-13 완료: 전시드 MPS 통일 비교

| 조건 | 학습 | 테스트 평가 | 결과 모음 |
| --- | --- | --- | --- |
| 전체 1에폭 MPS | 66/66회 | 회복 66개·부모 8개 | [결과·manifest·공개 릴리스](block345_uniform_e1_publication/README.md) |
| 전체 10에폭 MPS | 66/66회 | 회복 66개·부모 8개 | [결과·manifest·로컬 보관 자료](block345_uniform_e10_publication/README.md) |

두 비교 모두 FT 목표 15·8·12 s1~s5, KD 목표 15·8·12 및 0·15·16 각각 s1~s3, 가중치 1·4배와 block3·4·5입니다. 과거 CPU·혼합 에폭 결과와 별도로 집계합니다.

제목 순서: **실험 종류 | 출발 모델 | 모델 시드 | 목표 상위범주 | 손실 가중치 | BN·LR 조건**.

## 회복 실험: 검증셋 평가

공통 조건은 block3·4·5 각각 독립 학습, K 후보 6,498, 10에폭, 초기 LR 0.001, 배치·증강 시드 0입니다. BN 갱신 조건의 momentum은 0.1입니다. KD는 출발 모델의 학습 방식이며 회복 학습에는 가중 CE를 사용합니다.

| 출발 모델 | 모델 시드 | 목표 범주 | 가중치 | BN / LR | 실행 수 | 보고서 | 정리 폴더 | 원본 요약 JSON |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| Prune FT 0.7 | s1 | 15·8·12 | 4배 | 고정 / 상수 | 3 | [보고서](../docs/D_실행결과.md) | [폴더](experiments/recovery_prune-ft_p07_s1_t15-8-12_w4_bn-fixed_lr-constant/README.md) | [block345_summary.json](block345_summary.json) |
| Prune FT 0.7 | s1 | 15·8·12 | 4배 | 갱신 / 선형 감소 | 3 | [보고서](../docs/D_BN갱신_선형LR_재실험결과.md) | [폴더](experiments/recovery_prune-ft_p07_s1_t15-8-12_w4_bn-update_lr-linear/README.md) | [block345_bn01_linear_summary.json](block345_bn01_linear_summary.json) |
| Prune FT 0.7 | s1 | 15·8·12 | 1배 | 갱신 / 선형 감소 | 3 | [보고서](../docs/D_가중1배_대조실험결과.md) | [폴더](experiments/recovery_prune-ft_p07_s1_t15-8-12_w1_bn-update_lr-linear/README.md) | [block345_weight1_bn01_linear_summary.json](block345_weight1_bn01_linear_summary.json) |
| Prune KD 0.7 | s3 | 15·8·12 | 1배·4배 | 갱신 / 선형 감소 | 6 | [보고서](../docs/D_KD07_s3_가중1배4배_실험결과.md) | [폴더](experiments/recovery_prune-kd_p07_s3_t15-8-12_w1-vs-4_bn-update_lr-linear/README.md) | [block345_kd_p07_s3_bn01_linear_summary.json](block345_kd_p07_s3_bn01_linear_summary.json) |
| Prune KD 0.7 | s1~s3 | 0·15·16 | 1배·4배 | 갱신 / 선형 감소 | 18 | [보고서](../docs/D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md) | [폴더](experiments/recovery_prune-kd_p07_s1-3_t0-15-16_w1-vs-4_bn-update_lr-linear/README.md) | [block345_kd_p07_s123_t0-15-16_bn01_linear_summary.json](block345_kd_p07_s123_t0-15-16_bn01_linear_summary.json) |

목표 범주: **0 수생 포유류 · 8 대형 육식동물 · 12 중형 포유류 · 15 파충류 · 16 작은 포유류**. 시드는 출발 모델의 학습 시드입니다. 실행 수 = 모델 시드 수 × 블록 3개 × 가중치 수입니다.

## 원본·압축 모델 학습: A파트 기존 최종 평가

**기본 학습 결과 | 원본·Prune FT·Prune KD | s1~s3 | 전체 100클래스 | 60에폭 | 검증·테스트**

[A파트 보고서](../docs/A_실행결과.md) · [최종 평가 JSON](final_evaluation.json) · [학습 실행 기록](log.csv) · [인계 검증](handoff_check.json) · [정리 폴더](experiments/training_base-prune-ft-prune-kd_s1-3_e60_val-test/README.md)

`final_evaluation.json`은 A파트의 원본·압축 모델 9개 최종 평가입니다. 위 10에폭 회복 실험의 평가와 구분합니다.

## 제목과 파일 이름 규칙

- `recovery_prune-ft` / `recovery_prune-kd`: 회복 실험과 출발 모델.
- `p07`, `s1-3`, `t0-15-16`, `w1-vs-4`: 프루닝 강도, 모델 시드, 목표 범주, 비교 가중치.
- `bn-fixed` / `bn-update`, `lr-constant` / `lr-linear`: BN 고정·갱신과 학습률 일정.
- 실험별 폴더의 `summary.json`, `manifest.json`, `console.log`는 기존 산출물을 가리킵니다. 원본 파일명·측정값·해시·예측 기록은 유지합니다.

보고서를 재생성한 뒤 프로젝트 저장소 루트에서 `.venv-ft/bin/python project/scripts/organize_results.py`를 실행하면 제목과 목록이 다시 적용됩니다.
