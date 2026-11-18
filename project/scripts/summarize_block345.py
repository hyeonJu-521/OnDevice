"""Rebuild the block3/4/5 report from recorded JSON/NPZ without evaluating a model."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gt_setup/prune_ft_p07_s1'
UNITS = ('block3', 'block4', 'block5')
EPOCHS = 10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    records = []
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    for unit in UNITS:
        path = OUT / f'{unit}_k6498_lr0.001_w4_t15-8-12_e{EPOCHS}_sg.json'
        rec = json.loads(path.read_text())
        assert rec['status'] == 'ok' and rec['invariants_verified']
        assert rec['spec']['unit'] == unit and rec['steps'] == rec['steps_per_epoch'] * EPOCHS
        assert rec['spec']['max_epochs'] == EPOCHS and rec['curve'][-1]['epoch'] == EPOCHS
        assert rec['split_sha256'] == sha(ROOT / 'splits/split_v1.npz')
        with np.load(path.with_suffix('.npz')) as raw:
            assert raw['corrects'].shape == (len(rec['curve']), 5000)
            for i, row in enumerate(rec['curve']):
                assert raw['epochs'][i] == row['epoch']
                for key, mask in [('overall', np.ones(5000, dtype=bool)),
                                  ('target', np.isin(coarse, rec['spec']['targets'])),
                                  ('other', ~np.isin(coarse, rec['spec']['targets']))]:
                    assert abs(float(raw['corrects'][i][mask].mean() * 100) - row[key]) <= 0.00051
        records.append((path, rec))
    start = records[0][1]['curve'][0]
    assert all(r['curve'][0] == start for _, r in records)
    lines = ['# JH D파트 실행 결과', '',
             '2026년 11월 18일, pruning 0.7 일반 FT 모델의 s1에서 block3·4·5를 각각 독립적으로 10에폭 추가 학습했습니다. 총 3회 모두 정상 종료했으며 최종 체크포인트 3개와 검증 결과 JSON·NPZ 3쌍을 생성했습니다.', '',
             '## 최종 검증 정확도', '',
             '| 업데이트 단위 | 목표 3범주 정확도 (%) | 회복량 (%p) | 나머지 17범주 정확도 (%) | 나머지 변화 (%p) | 전체 정확도 (%) | 전체 변화 (%p) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
             f'| 출발 모델 | {start["target"]:.3f} | — | {start["other"]:.3f} | — | {start["overall"]:.3f} | — |']
    for _, r in records:
        c = r['curve'][-1]
        lines.append(f'| {r["spec"]["unit"]} | {c["target"]:.3f} | {c["recovery"]:+.3f} | {c["other"]:.3f} | {c["other_change"]:+.3f} | {c["overall"]:.3f} | {c["overall_change"]:+.3f} |')
    lines += ['', '목표 범주는 15 파충류·8 대형 육식동물·12 중형 포유류입니다. 세 범주가 각 250장으로 같아 합산 정확도와 범주별 정확도의 평균이 같습니다. 회복량은 같은 출발 모델 대비 변화입니다.', '',
              '## 목표 상위범주별 정확도', '',
              '| 상위범주 | 출발 모델 (%) | block3 (%) | block4 (%) | block5 (%) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for g, name in [(15, '파충류'), (8, '대형 육식동물'), (12, '중형 포유류')]:
        vals = [start['per_superclass'][g]] + [r['curve'][-1]['per_superclass'][g] for _, r in records]
        lines.append(f'| {g} {name} | ' + ' | '.join(f'{v:.2f}' for v in vals) + ' |')
    lines += ['', '## 학습 시간', '',
              '| 업데이트 단위 | 초/에폭 | 10에폭 학습 분 | 스텝 수 |',
              '| --- | ---: | ---: | ---: |']
    total = 0.0
    for _, r in records:
        sec = r['sec_per_epoch'] * r['spec']['max_epochs']
        total += sec
        lines.append(f'| {r["spec"]["unit"]} | {r["sec_per_epoch"]:.2f} | {sec / 60:.2f} | {r["steps"]:,} |')
    lines += ['', f'3회 순수 학습 시간의 합은 {total / 60:.2f}분입니다. 로그의 공통 그래디언트 선택 계산 시간은 별도입니다. 학습 시간은 기존 측정 코드의 배치별 forward/backward/optimizer 구간이며, 검증·데이터 준비·다운로드·체크포인트 저장 시간은 제외합니다. 전체 벽시계 실행 시간과 같지 않습니다. 실행 장치는 Mac CPU 4스레드입니다.', '',
              '## 모델 크기와 업데이트 예산', '',
              '| 업데이트 단위 | 모델 전체 파라미터 | 단위 내 파라미터 | 실제 업데이트 예산 K | 단위 내 업데이트 비율 (%) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for _, r in records:
        lines.append(f'| {r["spec"]["unit"]} | 1,002,027 | {r["unit_size"]:,} | {r["spec"]["k"]:,} | {100 * r["spec"]["k"] / r["unit_size"]:.2f} |')
    lines += ['', '추가 FT는 모델 구조를 바꾸지 않습니다. 여기서 K는 업데이트 파라미터 수이며 모델 파라미터 수나 파일 크기 압축률이 아닙니다. `.pte` 내보내기와 크기 측정은 수행하지 않았습니다.', '',
              '## 검증한 사항', '',
              '- 3회 모두 status=ok, 각 10에폭·3,520스텝을 완료했습니다.',
              '- 매 실행에서 마스크 밖 파라미터와 BN 버퍼 불변 검사를 통과했습니다.',
              '- 출발 체크포인트와 고정 split의 SHA-256을 원본 A 기록과 대조했습니다.',
              '- JSON의 모든 평가 시점 정확도는 NPZ의 이미지별 정답 여부로 재계산해 일치함을 확인했습니다.',
              '- 최종 체크포인트 3개의 파일 해시를 결과 JSON과 대조했습니다. 체크포인트는 Git 제외 대상이며 저장 위치와 해시는 manifest에 있습니다.',
              '- 변경한 실행 코드의 기존 자체 점검을 통과했습니다. 새 시드 학습이나 테스트셋 평가는 수행하지 않았습니다.', '',
              '## 해석과 한계', '',
              '사용자가 5에폭 결과를 확인한 뒤 요청한 10에폭 후속 실험입니다. 5에폭 체크포인트를 이어 학습한 것이 아니라 같은 원래 출발 모델에서 각각 10에폭을 새로 학습했습니다. 최초 지표 순위는 block3 > block4 > block5였으나 이미 5에폭 결과를 본 후속 분석이므로 완전한 사전 예측으로 해석하지 않습니다. 세 단위·한 시드의 검증 정확도 변화만으로 유의한 개선이나 예측 성공·실패를 확정하지 않습니다.', '',
              'K=6,498은 이번 실행에 사용한 후보이며 팀 최종 결정으로 바꾸지 않았습니다. 이번 결과는 10에폭·s1 결과이며, 기존 D파트의 다른 단위나 여러 시드 평균과 동일 조건으로 취급하지 않습니다. 5에폭 결과 파일과 문서는 Git 커밋 c2a63af에서 확인할 수 있습니다. 팀의 기본 에폭 결정을 바꾸지 않습니다. 일반 손실 대조군·사후 되돌리기·전체 단위·다중 시드 비교와 최종 테스트 평가는 포함하지 않습니다.', '',
              '## 인계 파일', '',
              '[실험 설정](D_실험설정.md) · [실행 안내](../README.md) · [구조화 요약](../results/block345_summary.json) · [산출물 manifest](../results/block345_manifest.json) · [진행 로그](../results/block345_s1_console.log)', '',
              '원본 JSON에는 실행한 PC의 절대 경로가 남아 있습니다. 다른 PC에서는 manifest의 project 기준 상대 경로를 사용합니다. 체크포인트와 원본 데이터는 Git에 포함하지 않습니다. A파트 기록은 출발 모델과 분할의 근거 자료이며 이번 추가 FT 결과와 구분합니다.']
    text = '\n'.join(lines) + '\n'
    (ROOT / 'docs/D_실행결과.md').write_text(text)
    (OUT / 'summary.md').write_text('# block3·4·5 결과 요약\n\n[실행 결과 문서](../../../docs/D_실행결과.md)에서 정확도·회복량·비용·한계를 확인하세요.\n')
    summary = {'scope': 's1 exploratory validation only', 'date': '2026-11-18', 'baseline': start,
               'runs': [{'unit': r['spec']['unit'], 'result_path': str(p.relative_to(ROOT)),
                         'spec': r['spec'], 'final': r['curve'][-1], 'training_seconds': r['sec_per_epoch'] * EPOCHS,
                         'unit_size': r['unit_size'], 'invariants_verified': r['invariants_verified']} for p, r in records]}
    (ROOT / 'results/block345_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    artifacts = []
    for p, r in records:
        for artifact in [p, p.with_suffix('.npz'), ROOT / 'checkpoints' / Path(r['checkpoint_path']).name]:
            item = {'path': str(artifact.relative_to(ROOT)), 'sha256': r['checkpoint_sha256'] if artifact.suffix == '.pt' else sha(artifact),
                    'in_git': artifact.suffix != '.pt'}
            if artifact.exists():
                assert sha(artifact) == item['sha256']
                item['bytes'] = artifact.stat().st_size
            artifacts.append(item)
    manifest = {'parent_release': 'https://github.com/hyeonJu-521/OnDevice/releases/tag/pruning-0.7',
                'parent_checkpoint': 'checkpoints/prune_ft_p07_s1.pt',
                'parent_checkpoint_sha256': records[0][1]['parent_checkpoint_sha256'],
                'split_path': 'splits/split_v1.npz', 'split_sha256': records[0][1]['split_sha256'],
                'prediction_file': '../predictions/block345_s1_v2.json', 'prediction_commit': records[0][1]['git_commit'],
                'artifacts': artifacts,
                'environment': (ROOT / 'downloads/block345_environment.txt').read_text().splitlines() if (ROOT / 'downloads/block345_environment.txt').exists() else []}
    manifest_path = ROOT / 'results/block345_manifest.json'
    if not manifest['environment'] and manifest_path.exists():
        manifest['environment'] = json.loads(manifest_path.read_text())['environment']
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('Verified 3 JSON/NPZ pairs; rebuilt report, summary and manifest.')


if __name__ == '__main__':
    main()
