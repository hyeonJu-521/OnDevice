# A파트 학습과 인계 안내

A파트는 원본과 압축 모델을 같은 조건으로 학습하고, B가 분석할 예측 점수를 넘기는 역할입니다. **이번에는 기존 s1이 없으므로 s1부터 새로 만들고 s2·s3를 같은 코드와 split으로 반복합니다.** 과거 가이드의 s1 수치를 그대로 사용하지 않습니다.

**실행 완료:** s1·s2·s3의 원본·일반 FT·KD를 각각 60에폭 학습했습니다. 실제 최종 체크포인트 9개와 검증·테스트 로짓 18개가 인계 검사를 통과했습니다. [실제 실행 결과](docs/A_실행결과.md)에서 정확도와 학습 시간을 확인할 수 있습니다.

**GitHub 배포 범위:** 이 브랜치는 코드·설정·공통 split·로짓 18개·결과 기록을 포함합니다. 아래 체크포인트 검사와 학습 재개 명령은 로컬 체크포인트가 있을 때 실행할 수 있습니다. 체크포인트와 원본 데이터는 Git에서 제외했으며 별도 공유하거나 학습으로 생성해야 합니다. B파트는 저장된 로짓과 splits만으로 분석할 수 있습니다.

다른 PC에서 사용할 때는 Python 3.11 환경에 `requirements.txt`를 설치하세요. GPU 학습용 PyTorch는 [공식 설치 안내](https://pytorch.org/get-started/locally/)에서 운영체제와 CUDA에 맞는 버전을 선택합니다. 아래 경로 설정은 원래 학습한 PC 기준이므로 새 checkout에서는 Python 경로와 `project` 경로를 해당 위치로 바꿉니다.

## A가 이해해야 할 흐름

팀의 연구 질문은 압축한 AI가 특정 상위범주에서 특히 약해졌을 때, 어떤 부분을 적게 업데이트하면 회복되는지 학습 전에 예측할 수 있는가입니다. A는 그 질문을 실험할 원본과 압축 모델을 만듭니다. 약한 범주 분석은 B, 업데이트 단위와 지표 설계는 C, 회복 실험 설정은 D가 담당합니다.

각 시드에서 다음 순서로 실행합니다.

1. `base_s1`: CIFAR-100 원본 ResNet-18을 60에폭 학습합니다.
2. `prune_init_s1`: 학습된 원본에서 채널을 제거합니다. 무작위 작은 모델을 새로 만드는 것이 아닙니다.
3. `prune_ft_s1`: 프루닝 직후 모델을 정답 라벨로 60에폭 추가 학습합니다.
4. `prune_kd_s1`: **같은 프루닝 직후 모델**을 정답과 원본 교사의 출력으로 60에폭 학습합니다. FT 완료 모델에서 이어 시작하지 않습니다.
5. 검증 로짓을 저장하고, 최종 평가 명령에서만 테스트 로짓과 정확도를 저장합니다.

s2·s3도 같은 순서입니다. 시드는 모델 초기화와 데이터 섞기 등에 쓰는 난수 번호이며 split을 시드마다 새로 만들라는 뜻이 아닙니다. KD는 원본 모델의 답변 분포를 함께 배우는 지식 증류입니다. 로짓은 확률 변환 전의 클래스별 점수 100개입니다.

## 이번 새 실험의 조건

확정값과 가정의 구분은 [실험 설정](docs/A_실험설정.md)에 적었습니다.

| 항목 | 값 |
| --- | --- |
| 데이터 | CIFAR-100, train 45,000 / val 5,000 / test 10,000 |
| split | `splits/split_v1.npz`, 모든 시드 공통 |
| 학습 | SGD momentum 0.9, lr 0.1 cosine, wd 5e-4, batch 128, 60에폭 |
| 모델 | CIFAR용 ResNet-18, 3×3 stem, maxpool 없음 |
| 크기 | 원본 11,220,132개, 압축 2,820,740개 파라미터 |
| 프루닝 | L1 채널 선택, residual 연결의 출력 채널을 stage 안에서 공유, 폭 64→32 |
| KD | T=4, α_KD=0.7, `(1-α) CE + α T² KL` |
| 체크포인트 | 마지막 60에폭 모델 사용 |

가이드에 없는 프루닝 세부 방식·KD 수치·전처리는 이번 실험의 초기 설정으로 명시했습니다. 이후 결과를 본 뒤 시드마다 바꾸지 않습니다. 이 설정으로 가이드의 과거 75.09 / 72.70 / 74.10%를 재현한다고 보장하지 않습니다.

## 이 PC에서 실행하기

PowerShell을 처음 작업한 `real_Topic` 폴더에서 열고 아래 경로를 설정합니다. Python은 이 작업에서 설치한 가상환경을 사용하므로 활성화할 필요가 없습니다.

```powershell
$Python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$Project = (Resolve-Path '.\OnDevice-main\OnDevice-main\project').Path
Set-Location -LiteralPath $Project
```

테스트:

```powershell
& $Python -m unittest discover -s tests -v
```

현재 공통 split과 데이터가 준비돼 있습니다. 새 PC에서는 준비 명령을 사용합니다. **split을 받은 사람은 다시 생성하지 말고 받은 파일을 복사한 후 첫 명령만 실행합니다.** 새 split 생성 옵션은 새 실험을 처음 만들 때 한 번만 사용합니다. 기존 파일이 있으면 재생성하지 않습니다.

```powershell
& $Python -m src.run --new-experiment --root . --prepare-only
# 공통 split이 전혀 없는 새 실험을 처음 만들 때에만:
& $Python -m src.run --new-experiment --root . --prepare-only --create-reference-split
```

학습과 재개:

```powershell
& $Python -u -m src.run --new-experiment --root . --seeds 1 2 3
```

이미 이 작업에서 실행한 학습 프로세스가 있으면 동시에 같은 명령을 실행하지 않습니다. 프로세스 종료나 세션 중단 후 재개할 때만 같은 명령을 다시 실행합니다. 매 에폭 `*_last.pt`를 교체 저장하고 모델·optimizer·scheduler·완료 에폭을 복원합니다. 60개의 과거 에폭 파일을 모두 보관하는 방식은 아닙니다. 완료 모델은 `{모델명}.pt`입니다.

학습 완료 후 최종 평가와 인계 검사:

```powershell
& $Python -m src.final_eval --root . --seeds 1 2 3
& $Python -m src.verify --root . --seeds 1 2 3
```

한 시드만 완료됐다면 `--seeds 1`처럼 지정해 먼저 인계할 수 있습니다. 테스트셋은 `final_eval`에서만 평가하며, 테스트 정확도를 보고 KD 설정이나 시드를 고르지 않습니다. `results/log.csv`에는 모델당 한 행을 기록합니다. 학습 시간은 학습+에폭별 검증 시간이고 다운로드·파일 쓰기·최종 테스트는 제외합니다. MAC은 입력 한 장에서 Conv/Linear 기준입니다.

## B에게 넘길 파일

A 원래 대상 s2·s3는 최종 모델 6개와 로짓 12개입니다. 이번에는 새 s1도 필요하므로 합계는 모델 9개와 로짓 18개입니다. `prune_init`과 `last`는 재개용이며 최종 모델 개수에 포함하지 않습니다.

| 경로 | 내용 |
| --- | --- |
| `checkpoints/{base,prune_ft,prune_kd}_s{1,2,3}.pt` | 최종 모델 9개 |
| `logits/{모델명}_val.npy` | 각 `(5000,100)` float32 |
| `logits/{모델명}_test.npy` | 각 `(10000,100)` float32 |
| `splits/split_v1.npz`, `coarse_map.json` | 공통 분할, fine→coarse 매핑 |
| `splits/val_indices.npy`, `val_labels.npy`, `val_coarse_labels.npy` | 검증 로짓 행 순서와 정답 |
| `splits/test_indices.npy`, `test_labels.npy` | 테스트 로짓 행 순서와 정답 |
| `results/log.csv`, `handoff_check.json` | 정확도·시간·해시, 인계 검증 결과 |
| `configs/reference.json` 및 코드 | 재현에 필요한 설정과 구현 |

검증 로짓 i행은 `val_indices.npy[i]` 이미지입니다. 테스트 로짓은 공식 순서입니다. B가 다른 순서의 정답 파일을 사용하면 분석이 틀어집니다. 체크포인트·로짓·split을 한 묶음으로 공유하세요.

## 파일 위치

- `src/model.py`, `prune.py`: ResNet-18과 구조적 프루닝.
- `src/data.py`: 데이터와 공통 split 검사.
- `src/train.py`, `run.py`: 일반 학습·KD·체인·중단 후 재개.
- `src/final_eval.py`: 최종 테스트 평가.
- `src/verify.py`: 모델·로짓·로그·분할 해시와 동일 출발점 검사.
- `A_part_colab.ipynb`: Colab용 실행 순서. Drive의 코드 경로를 `OnDevice-main/project`로 설정합니다.

`smoke_runs/a_check`는 작은 모델과 무작위 데이터로 실행한 코드 검증 결과입니다. 실제 데이터 학습 결과와 섞거나 발표용 정확도로 사용하지 않습니다. Git에는 체크포인트와 데이터·로짓을 올리지 않고 팀 드라이브로 공유합니다.
