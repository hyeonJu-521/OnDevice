# block3·4·5: 전체 1에폭 실험 및 테스트 평가 공개

완료: 독립 회복 학습 66회, 테스트 평가 회복 모델 66개·출발 모델 8개. 모든 주 비교는 1에폭·352스텝·MPS이며 K=6,498, BN momentum 0.1 갱신, LR 0.001→0 선형 감소, 데이터 시드 0입니다.

- [검증 보고서](../../docs/D_block345_전체1에폭_검증결과.md)
- [테스트 보고서](../../docs/D_block345_전체1에폭_테스트평가.md)
- [테스트 요약](../block345_uniform_e1_final_test/summary.json) 및 [CSV](../block345_uniform_e1_final_test/runs.csv)
- [실험별·모델별 산출물 해시](artifact_manifest.json)
- [모델 74개 예측·정답 여부 압축본](test_predictions.npz): models, predictions, corrects, labels, coarse, indices
- [전체 체크포인트·로짓·재현 소스 ZIP 공개 릴리스](https://github.com/hyeonJu-521/OnDevice/releases/tag/block345-e1-2026-12-13) · [파일 해시·원격 검증·공개 상태](release.json)

전체 ZIP: `block345-e1-2026-12-13.zip`, 625,244,418 bytes, SHA-256 `be38fab5ffad61d182dcbafbd0d87664df349389f1e6d768e23bf4200c560023`. 학습 원본 데이터와 공식 테스트 이미지는 배포하지 않습니다. 체크포인트·전체 테스트 logits와 선택 그래디언트 캐시는 GitHub 릴리스 ZIP에 포함하며 Git에는 요약·원본 실행 JSON/NPZ·압축 예측·manifest를 보관합니다.

목표별 범주와 시드는 FT 15·8·12 s1~s5, KD 15·8·12 및 0·15·16 각각 s1~s3입니다. 두 가중치(1/4)와 block3·4·5를 각각 독립 실행했습니다. 5·10에폭 및 BN 고정 예비 결과는 이 비교에 포함하지 않았습니다. 기존 혼합 에폭 테스트를 관찰한 후 사용자 요청으로 통일한 후속 비교라는 노출 이력도 계획·PRD에 기록했습니다.

사용자의 명시적 승인 후 공개 업로드를 완료했으며, GitHub 원격 asset의 크기와 SHA-256이 로컬 manifest와 일치함을 확인했습니다.
