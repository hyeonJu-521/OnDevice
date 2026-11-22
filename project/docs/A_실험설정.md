# 새 공통 기준 실험 설정

2026년 10월 23일 고정

사용자가 기존 s1이 없는 것으로 확인했고, 전달된 OnDevice-main ZIP에는 폴더 틀만 있었습니다. 따라서 원본 s1을 복원한다고 주장하지 않고 s1·s2·s3를 같은 구현으로 새로 학습합니다. 가이드의 과거 s1 수치는 참고값으로만 취급합니다.

## 가이드에서 유지한 조건

CIFAR-100 학습 45,000 / 검증 5,000 / 테스트 10,000, 학습 시드 1~3, SGD momentum 0.9, lr 0.1 cosine, weight decay 5e-4, batch 128, 단계별 60에폭, 압축 후 파라미터 2,820,740개를 유지합니다. 검증셋으로만 판정·설정하고 테스트는 최종 평가에서만 사용합니다. 스마트폰 배포와 INT8은 제외합니다.

## 이번에 명시한 초기 설정

- 모델: CIFAR용 ResNet-18, stem은 3×3 stride 1, maxpool 없음. 폭 64에서 32로 구조적 압축.
- 프루닝: stage별 conv2와 projection 출력의 L1 점수를 합쳐 출력 채널을 고르고, 각 블록의 중간 채널은 conv1 L1으로 선택. residual 덧셈의 양쪽 인덱스를 일치시킵니다.
- KD: 같은 시드 원본을 동결한 교사로 사용, T=4, α_KD=0.7. α는 KD 손실의 가중치이며 총 손실은 `(1-α) CE + α T² KL`입니다.
- FT와 KD: 동일 `prune_init_s*.pt`에서 독립적으로 시작. 둘 다 60에폭과 원본과 같은 SGD 설정.
- 전처리: mean=(0.5071,0.4867,0.4408), std=(0.2675,0.2565,0.2761). 학습은 padding 4 random crop과 horizontal flip, 검증·테스트는 증강 없음.
- 체크포인트 선택: 마지막 60에폭 모델. 테스트 점수로 모델 선택하지 않습니다.
- 데이터 split: 생성 seed 20261019, fine class별 검증 50장, 원본 인덱스로 정렬. 동일한 파일을 모든 학습 시드에 사용.
- 재개 난수: 에폭마다 `학습시드 × 10000 + 0기반에폭`으로 재설정, DataLoader workers=0. 동일 실행 환경에서 재개 가중치 일치를 자동 테스트합니다.
- GPU 계산: FP32, deterministic 설정 사용. AMP와 torch.compile은 사용하지 않습니다.

이 항목은 기존 s1에서 확인한 설정이 아니라 이번 새 실험의 고정 조건입니다. 이후 조건을 바꾸면 별도 실험 버전과 출력 폴더를 사용합니다.

## 데이터 출처와 검증

CIFAR 원본 정의는 https://www.cs.toronto.edu/~kriz/cifar.html 을 따릅니다. 다운로드는 공개 미러를 사용했고 압축파일을 열기 전에 torchvision CIFAR100의 공식 MD5 `eb9058c3a382ffc7106e4002c42a8d85`와 일치함을 확인했습니다. torchvision 로더가 추출된 train·test·meta 파일의 체크섬도 검사합니다.

미러 경로는 https://huggingface.co/datasets/nakroy/cifar100-python/resolve/main/cifar-100-python.tar.gz 입니다. 추가 의존성 없이 원본 torchvision 다운로드를 그대로 사용할 수도 있습니다.
