# JH D파트 추가 파인튜닝

pruning 0.7 일반 FT s1 모델에서 block3·4·5를 각각 독립적으로 학습한 결과입니다. 설정과 결과는 A파트 문서 형식에 맞춰 나눴습니다.

- [실험 설정](docs/D_실험설정.md)
- [실행 결과](docs/D_실행결과.md)
- [결과 JSON·NPZ](results/gt_setup/prune_ft_p07_s1/)
- [구조화 요약](results/block345_summary.json)
- [산출물 manifest](results/block345_manifest.json)
- [실행 로그](results/block345_s1_console.log)

## 결과만 재생성하기

저장소 루트에서 다음 명령을 실행합니다. 저장된 JSON·NPZ와 검증 라벨로 문서·요약·manifest를 재생성하며 모델을 학습하거나 테스트셋을 읽지 않습니다.

```bash
.venv-ft/bin/python project/scripts/summarize_block345.py
```

## 같은 조건으로 다시 학습하기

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

명령은 CPU 4스레드에서 block3·4·5를 각각 10에폭 실행합니다. 기존에 같은 설정의 결과 JSON이 있으면 건너뛰므로 현재 브랜치에서는 세 결과를 재학습하지 않습니다. 새 실험 조건으로 바꾸려면 새 예측 버전·결과 경로를 사용하고 기존 결과는 보존합니다.

모델은 `checkpoints/`, 원본 측정은 `results/gt_setup/prune_ft_p07_s1/`에 저장됩니다. 체크포인트는 Git에 포함되지 않으며 `results/block345_manifest.json`의 상대 경로·파일 해시로 확인합니다. 원본 실행 JSON의 절대 경로는 당시 PC 기준입니다.

## 기준 자료

[A파트 실험 설정](docs/A_실험설정.md) · [A파트 실행 결과](docs/A_실행결과.md) · [학습 전 예측](../predictions/block345_s1_v1.json)

기존 HB-D-PART의 설정 탐색 결과 227개 파일은 이 브랜치에서 제외하고 이번 3회 결과로 교체했습니다. 원본 D 기록은 HB-D-PART Git 이력에 보존돼 있습니다. `results/log.csv`, `final_evaluation.json`, `handoff_check.json`과 A 문서는 기존 A파트 자료이며 이번 세 블록 결과는 별도 파일에 있습니다.

이번 문서와 결과는 원래 출발 모델에서 새로 실행한 10에폭 기준입니다. 기존 5에폭 결과는 Git 커밋 `c2a63af`에 보존했습니다. 테스트셋은 평가하지 않았습니다.
