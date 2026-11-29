# 회복 실험 실행·결과 재생성 안내

[전체 실험 결과 목록](results/README.md) · [실험별 폴더](results/experiments/)

보고서 재생성 후 `.venv-ft/bin/python project/scripts/organize_results.py`를 실행하면 통일된 제목과 결과 목록을 적용합니다.

## 회복 실험 | Prune KD 0.7 | s1~s3 | 목표 0·15·16 | 가중 1배·4배 | BN 갱신·LR 선형 감소

사용자 요청 후속 비교는 s1~s3 × block3·4·5 × 가중치 1·4의 총 18회입니다. 목표는 수생 포유류(0)·파충류(15)·작은 포유류(16)입니다. 기존과 같은 K 후보 6,498, 10에폭, BN momentum 0.1 갱신, LR 0.001→0 선형 감소, 배치·증강 시드 0을 사용합니다. 검증셋만 평가하고, KD 체크포인트에 가중 CE로 추가 학습합니다.

```bash
.venv-ft/bin/python project/scripts/run_block345_kd_targets01516.py --check
.venv-ft/bin/python -u project/scripts/run_block345_kd_targets01516.py > project/results/block345_kd_p07_s123_t0-15-16_bn01_linear_console.log 2>&1
```

[실행 전 계획](../predictions/block345_kd_p07_s123_t0-15-16_bn01_linear_v1.json) · [진행 상태](results/block345_kd_p07_s123_t0-15-16_bn01_linear_status.json) · [로그](results/block345_kd_p07_s123_t0-15-16_bn01_linear_console.log)

18회 실행과 검증·집계를 완료했습니다. [결과 보고서](docs/D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md)와 `docs/D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md`와 같은 접두사의 summary·manifest JSON을 생성했습니다. 재실행은 검증된 기존 성공 결과만 건너뛰며 중복 동시 실행은 잠금으로 막습니다. 실행 중 중단된 조합은 처음부터 재학습하며, 완료한 조합은 보존합니다. 기존 `15·8·12` 결과와 별도입니다.

## 회복 실험 | Prune KD 0.7 | s3 | 목표 15·8·12 | 가중 1배·4배 | BN 갱신·LR 선형 감소

6회 실행과 산출물 검증을 완료했습니다. 1배 대비 4배의 목표 범주 정확도 차이는 block3 +0.000%p, block4 +0.267%p, block5 +0.800%p입니다. 가장 큰 회복은 block5·4배의 +0.667%p이며, 한 시드의 검증 결과입니다.

[실행 결과](docs/D_KD07_s3_가중1배4배_실험결과.md) · [구조화 요약](results/block345_kd_p07_s3_bn01_linear_summary.json) · [manifest](results/block345_kd_p07_s3_bn01_linear_manifest.json)

기존 대조군과 같은 block3·4·5, K 후보 6,498, 10에폭, 목표 범주 15·8·12, BN 갱신(momentum 0.1), LR 0.001 → 0 선형 감소를 사용합니다. 출발 모델은 A의 pruning 0.7 릴리스에 포함된 `prune_kd_s3.pt`이며 로컬 이름은 `prune_kd_p07_s3.pt`입니다. 모델 학습 시드는 3, 배치·증강 시드는 기존 비교와 같은 0입니다. 목표 범주는 FT 기준을 재사용하며 KD에서 다시 선택하지 않습니다. 검증셋만 평가합니다.

```bash
.venv-ft/bin/python -u project/scripts/run_block345_kd_s3.py > project/results/block345_kd_p07_s3_bn01_linear_console.log 2>&1
.venv-ft/bin/python project/scripts/summarize_block345_kd_s3.py
```

실행 전 계획은 `predictions/block345_kd_p07_s3_v1.json`입니다. 두 가중치 모두 `loss=weighted, select=grad`를 사용해 같은 목표 범주 그래디언트로 K를 선택합니다. KD로 학습된 출발 모델에 가중 CE 추가 학습을 수행하며, 추가 학습 중 교사 KD 손실은 사용하지 않습니다. 기존 FT 출발 조건과 결과는 별도로 보존합니다.

## 회복 실험 | Prune FT 0.7 | s1 | 목표 15·8·12 | 가중 4배 | BN 갱신·LR 선형 감소

2026-11-22 요청한 수정 조건으로 block3·4·5를 각각 10에폭 재학습했습니다. 검증셋 목표 범주 정확도는 block3 68.133%, block4 68.000%, block5 68.000%이며 출발 모델은 66.800%입니다. 전체 정확도는 각각 70.440%, 70.380%, 70.360%로 출발 모델 70.720%보다 낮습니다. 테스트셋은 사용하지 않았습니다.

[새 실행 결과](docs/D_BN갱신_선형LR_재실험결과.md) · [새 구조화 요약](results/block345_bn01_linear_summary.json) · [새 manifest](results/block345_bn01_linear_manifest.json) · [새 실행 로그](results/block345_s1_bn01_linear_console.log)

새 결과만 검증하고 문서를 재생성하려면 저장소 루트에서 다음을 실행합니다.

```bash
.venv-ft/bin/python project/scripts/summarize_block345_bn_linear.py
```

## 회복 실험 | Prune FT 0.7 | s1 | 목표 15·8·12 | 가중 1배 | BN 갱신·LR 선형 감소

[실행 결과와 4배 비교](docs/D_가중1배_대조실험결과.md) · [구조화 요약](results/block345_weight1_bn01_linear_summary.json)

기존 BN 갱신·선형 LR 4배 실험과 같은 s1 출발 모델, block3·4·5, 목표 범주 그래디언트 기반 K=6,498 선택, 10에폭을 사용합니다. 손실 가중치만 1로 바꿔 일반 추가 학습의 변화를 비교합니다. `loss=weighted, weight=1`은 모든 범주의 손실을 동일하게 반영하면서 4배 실험의 파라미터 선택 기준을 유지합니다. `loss=plain`은 선택용 그래디언트 기준도 바꾸므로 이번 대조 조건과 다릅니다.

```bash
.venv-ft/bin/python -u project/scripts/run_block345_weight1.py > project/results/block345_s1_weight1_bn01_linear_console.log 2>&1
.venv-ft/bin/python project/scripts/summarize_block345_weight1.py
```

실행 전 계획은 `predictions/block345_s1_v4_weight1.json`에 기록했습니다. 테스트셋은 사용하지 않습니다. 한 시드의 1배 회복량에는 일반 추가 학습과 BN 갱신 효과가 포함되며, 이를 통계적으로 확정된 노이즈 범위로 해석하지 않습니다.

## 회복 실험 | Prune FT 0.7 | s1 | 목표 15·8·12 | 가중 4배 | BN 고정·LR 상수

pruning 0.7 일반 FT s1 모델에서 block3·4·5를 각각 독립적으로 학습한 결과입니다. 설정과 결과는 A파트 문서 형식에 맞춰 나눴습니다.

- [실험 설정](docs/D_실험설정.md)
- [실행 결과](docs/D_실행결과.md)
- [결과 JSON·NPZ](results/gt_setup/prune_ft_p07_s1/)
- [구조화 요약](results/block345_summary.json)
- [산출물 manifest](results/block345_manifest.json)
- [실행 로그](results/block345_s1_console.log)

## 기존 조건 결과만 재생성하기

저장소 루트에서 다음 명령을 실행합니다. 11월 18일의 BN 고정·상수 LR JSON·NPZ와 검증 라벨로 문서·요약·manifest를 재생성하며 모델을 학습하거나 테스트셋을 읽지 않습니다.

```bash
.venv-ft/bin/python project/scripts/summarize_block345.py
```

## 수정한 조건으로 학습하기

저장소 루트에서 Python 3.13 가상환경을 준비합니다. C파트 코드는 이 브랜치의 `src/`에 포함돼 있습니다.

```bash
python3.13 -m venv .venv-ft
.venv-ft/bin/python -m pip install -r project/requirements.txt scipy==1.16.3
```

다음 로컬 파일이 필요합니다.

1. A의 [pruning-0.7 릴리스](https://github.com/hyeonJu-521/OnDevice/releases/tag/pruning-0.7)에서 받은 `pruning_0.7/checkpoints/prune_ft_s1.pt`를 `project/checkpoints/prune_ft_p07_s1.pt`로 배치합니다. 모델 해시는 설정 문서와 대조합니다.
2. MD5를 검증한 CIFAR-100 Python 아카이브의 train과 meta를 `project/data/cifar-100-python/`에 배치합니다.
3. 저장소에 포함된 고정 `project/splits/`를 재사용합니다. 새 분할을 생성하지 않습니다.

```bash
.venv-ft/bin/python -u project/scripts/run_block345.py
```

명령은 CPU 4스레드에서 block3·4·5를 각각 10에폭 실행합니다. 2026-11-22 수정 조건은 BN 통계 갱신(momentum 0.1), 학습률 0.001 → 0 선형 감소입니다. 새 결과 ID에는 `_bn0.1_linear`가 붙으며, 같은 새 조건 결과가 있을 때만 건너뜁니다. 기존 결과는 보존합니다. 실행 전 후속 실험의 예측 기록을 새 버전에 남겨야 합니다. 재실험 계획은 `predictions/block345_s1_v3.json`에 기록했으며, 수정 조건의 세 실행을 모두 완료했습니다.

모델은 `checkpoints/`, 원본 측정은 `results/gt_setup/prune_ft_p07_s1/`에 저장됩니다. 체크포인트는 Git에 포함되지 않으며 `results/block345_manifest.json`의 상대 경로·파일 해시로 확인합니다. 원본 실행 JSON의 절대 경로는 당시 PC 기준입니다.

## 기준 자료

[A파트 실험 설정](docs/A_실험설정.md) · [A파트 실행 결과](docs/A_실행결과.md) · [학습 전 예측](../predictions/block345_s1_v1.json)

기존 HB-D-PART의 설정 탐색 결과 227개 파일은 이 브랜치에서 제외하고 이번 3회 결과로 교체했습니다. 원본 D 기록은 HB-D-PART Git 이력에 보존돼 있습니다. `results/log.csv`, `final_evaluation.json`, `handoff_check.json`과 A 문서는 기존 A파트 자료이며 이번 세 블록 결과는 별도 파일에 있습니다.

이번 문서와 결과는 원래 출발 모델에서 새로 실행한 10에폭 기준입니다. 기존 5에폭 결과는 Git 커밋 `c2a63af`에 보존했습니다. 테스트셋은 평가하지 않았습니다.
