# OnDevice — 압축 모델 회복 실험 결과

CIFAR-100 ResNet-18의 Prune FT·Prune KD 출발 모델에서 수행한 회복 실험을 정리했습니다.

- [전체 실험 결과 목록: 모델·시드·목표 범주·가중치·BN·LR 비교](project/results/README.md)
- [실험별 폴더: 보고서·요약 JSON·manifest·로그](project/results/experiments/)
- [실행 및 결과 재생성 안내](project/README.md)

가장 최근 결과는 **Prune KD 0.7 | s1~s3 | 목표 0·15·16 | 가중 1배·4배 | BN 갱신·LR 선형 감소**입니다. block3·4·5를 각각 K 후보 6,498, 10에폭으로 독립 학습한 18회 검증 결과입니다.

[최근 결과 보고서](project/docs/D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md)

회복 실험의 목표 범주 15·8·12와 0·15·16, 모델 시드, 가중치, BN·LR 조건을 각 제목과 폴더 이름에 표시했습니다. 모든 회복 실험은 검증셋 평가입니다.

[A파트 기본 학습·최종 평가](project/docs/A_실행결과.md)는 원본·Prune FT·Prune KD의 60에폭 학습 기록입니다. `project/results/final_evaluation.json`은 이 A파트 9개 모델의 최종 평가에 해당합니다. 회복 실험의 10에폭 결과는 별도 요약 JSON에서 확인합니다.

체크포인트와 CIFAR 원본 데이터는 Git에서 제외합니다. 원본 산출물과 예측 기록의 파일명·내용·해시는 유지하고, 실험별 폴더에서 상대 심볼릭 링크로 연결합니다.
