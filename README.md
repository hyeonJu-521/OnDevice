# OnDevice — JH D파트

2026-2학기 온디바이스 팀프로젝트의 **block3·4·5 추가 파인튜닝 결과**입니다. `JH-D-PART` 브랜치에서 기존 D파트 결과를 이번 s1 실험으로 교체했습니다.

- [실험 설정](project/docs/D_실험설정.md)
- [실행 결과: 정확도·회복량·학습 시간](project/docs/D_실행결과.md)
- [실행 및 결과 재생성 방법](project/README.md)
- [원본 결과와 요약](project/results/gt_setup/prune_ft_p07_s1/)
- [진행 로그](project/results/block345_s1_console.log)
- [산출물 해시와 환경](project/results/block345_manifest.json)

출발점은 pruning 0.7 뒤 일반 FT 60에폭을 마친 s1 모델입니다. 각 블록에서 6,498개 파라미터만 독립적으로 10에폭 학습했으며 목표 상위범주 손실 가중치는 4배입니다. 검증 결과만 포함하고 테스트셋 평가는 하지 않았습니다.

A파트의 원본 학습 기록·공통 분할은 출발 모델 근거로 유지했습니다. 이번 결과와 [A파트 실행 결과](project/docs/A_실행결과.md)는 서로 다른 실험입니다. 체크포인트와 원본 CIFAR 데이터는 Git에서 제외하며 위치와 해시는 manifest를 참고하세요.

이번 문서와 결과는 원래 출발 모델에서 새로 실행한 10에폭 기준입니다. 기존 5에폭 결과는 Git 커밋 `c2a63af`에 보존했습니다. 테스트셋은 평가하지 않았습니다.
