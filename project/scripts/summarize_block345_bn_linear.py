"""Verify and summarize the BN-updating, linear-LR rerun without test-set access."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gt_setup/prune_ft_p07_s1'
PREFIX = 'block345_bn01_linear'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    prediction = ROOT.parent / 'predictions/block345_s1_v3.json'
    plan = json.loads(prediction.read_text())
    previous = json.loads((ROOT / 'results/block345_summary.json').read_text())
    parent = ROOT / 'checkpoints/prune_ft_p07_s1.pt'
    assert sha(parent) == plan['parent_sha256']
    assert sha(ROOT / 'splits/split_v1.npz') == plan['split_sha256']
    artifacts, records = [], []
    for unit in plan['units']:
        path = OUT / f'{unit}_k6498_lr0.001_w4_t15-8-12_e10_sg_bn0.1_linear.json'
        rec = json.loads(path.read_text())
        spec = rec['spec']
        assert rec['status'] == 'ok' and rec['invariants_verified']
        assert spec['freeze_bn_stats'] is False and spec['bn_momentum'] == 0.1
        assert spec['lr_schedule'] == 'linear' and spec['lr'] == 0.001
        assert spec['unit'] == unit and spec['k'] == 6498 and spec['targets'] == [15, 8, 12]
        assert spec['max_epochs'] == 10 and rec['steps'] == 3520
        assert rec['eval_split'] == 'val' and rec['final_lr'] == 0
        assert rec['parent_checkpoint_sha256'] == plan['parent_sha256']
        assert rec['split_sha256'] == plan['split_sha256']
        changes = rec['bn_buffer_max_abs_changes']
        assert changes and all(v == 3520 for n, v in changes.items() if n.endswith('num_batches_tracked'))
        assert any(v > 0 for n, v in changes.items() if n.endswith('running_mean'))
        with np.load(path.with_suffix('.npz')) as raw:
            assert raw['corrects'].shape == (len(rec['curve']), 5000)
            for i, row in enumerate(rec['curve']):
                assert row['epoch'] == raw['epochs'][i]
                assert abs(row['lr'] - 0.001 * (1 - row['step'] / 3520)) < 1e-12
                for key, mask in [('overall', np.ones(5000, dtype=bool)),
                                  ('target', np.isin(coarse, spec['targets'])),
                                  ('other', ~np.isin(coarse, spec['targets']))]:
                    assert abs(float(raw['corrects'][i][mask].mean() * 100) - row[key]) <= 0.00051
                for g in range(20):
                    assert abs(float(raw['corrects'][i][coarse == g].mean() * 100) - row['per_superclass'][g]) <= 0.00051
        checkpoint = ROOT / 'checkpoints' / Path(rec['checkpoint_path']).name
        assert sha(checkpoint) == rec['checkpoint_sha256']
        for artifact in [path, path.with_suffix('.npz'), checkpoint]:
            artifacts.append({'path': str(artifact.relative_to(ROOT)), 'sha256': sha(artifact),
                              'bytes': artifact.stat().st_size, 'in_git': artifact.suffix != '.pt'})
        records.append(rec)
    start = records[0]['curve'][0]
    assert all(r['curve'][0] == start for r in records)
    assert all(start[k] == previous['baseline'][k] for k in ('target', 'overall', 'other'))
    summary = {'scope': 's1 exploratory validation only; prior protocol results already observed',
               'prediction_path': str(prediction.relative_to(ROOT.parent)), 'prediction_sha256': sha(prediction),
               'baseline': start, 'runs': records}
    summary_path = ROOT / f'results/{PREFIX}_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    lines = ['# BN 통계 갱신·선형 학습률 재실험 결과', '',
             's1의 같은 pruning 0.7 일반 FT 출발 모델에서 block3·4·5를 각각 독립적으로 10에폭 재학습했습니다. '
             '학습 45,000장·검증 5,000장 고정 분할을 재사용했으며 테스트셋은 평가하지 않았습니다.', '',
             'BN running 통계는 momentum 0.1로 갱신했습니다. 초기 학습률 0.001에서 매 optimizer step 후 선형 감소해 '
             '3,520스텝 종료 시 0이 됩니다. 단위별 선택 파라미터는 K=6,498, 목표 범주 15·8·12의 손실 가중치는 4입니다.', '',
             '| 단위 | 목표 정확도 (%) | 회복량 (%p) | 나머지 정확도 (%) | 전체 정확도 (%) | 전체 변화 (%p) |',
             '| --- | ---: | ---: | ---: | ---: | ---: |',
             f'| 출발 모델 | {start["target"]:.3f} | — | {start["other"]:.3f} | {start["overall"]:.3f} | — |']
    for r in records:
        c = r['curve'][-1]
        lines.append(f'| {r["spec"]["unit"]} | {c["target"]:.3f} | {c["recovery"]:+.3f} | {c["other"]:.3f} | {c["overall"]:.3f} | {c["overall_change"]:+.3f} |')
    lines += ['', '## 기존 조건과의 비교', '',
              '기존 결과는 BN 통계 고정·학습률 0.001 상수 조건입니다. 두 설정을 함께 변경했으므로 차이를 BN 또는 학습률 하나의 효과로 분리해서 해석할 수 없습니다.', '',
              '| 단위 | 기존 목표 정확도 (%) | 수정 후 목표 정확도 (%) | 기존 대비 차이 (%p) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for r, old in zip(records, previous['runs']):
        assert r['spec']['unit'] == old['unit']
        c, o = r['curve'][-1], old['final']
        lines.append(f'| {old["unit"]} | {o["target"]:.3f} | {c["target"]:.3f} | {c["target"] - o["target"]:+.3f} |')
    lines += ['', '## 검증과 해석 범위', '',
              '- 세 실행의 마스크 밖 파라미터 불변 검사를 통과했습니다. BN affine 파라미터에는 기존 K 마스크를 적용했습니다.',
              '- BN 버퍼별 변화량과 모든 BN 배치 카운터의 3,520 증가를 확인했습니다. 검증 중에는 BN 통계가 갱신되지 않습니다.',
              '- 모든 평가 시점의 LR, JSON 정확도와 NPZ 이미지별 정답 여부, 최종 체크포인트 해시를 대조했습니다.',
              '- 기존 결과와 예측 v1·v2는 보존했습니다. 후속 계획은 predictions/block345_s1_v3.json에 학습 전 기록했습니다.',
              '- 한 시드·세 단위의 후속 검증 실험입니다. 과거 결과를 이미 확인했으므로 완전한 사전 예측이나 최종 테스트 결과로 해석하지 않습니다.',
              '- BN 버퍼 변화는 K개 학습 파라미터 예산과 별도입니다. 일반 손실 대조군·사후 되돌리기·다중 시드 실험은 포함하지 않습니다.', '',
              '## 학습 시간', '']
    for r in records:
        lines.append(f'- {r["spec"]["unit"]}: {r["sec_per_epoch"] * 10 / 60:.2f}분 (순수 학습 구간)')
    lines += ['', '검증·선택용 그래디언트 계산·데이터 준비·파일 저장 시간은 위 시간에서 제외됩니다.', '',
              '[새 구조화 요약](../results/block345_bn01_linear_summary.json) · '
              '[새 manifest](../results/block345_bn01_linear_manifest.json) · '
              '[새 실행 로그](../results/block345_s1_bn01_linear_console.log) · '
              '[기존 결과](D_실행결과.md)', '']
    report = ROOT / 'docs/D_BN갱신_선형LR_재실험결과.md'
    report.write_text('\n'.join(lines))
    manifest = {'prediction_sha256': sha(prediction), 'parent_sha256': sha(parent),
                'split_sha256': plan['split_sha256'], 'source_sha256': plan['source_sha256'],
                'runner_sha256': plan['runner_sha256'], 'torch_version': records[0]['torch_version'],
                'device': records[0]['device'], 'artifacts': artifacts}
    (ROOT / f'results/{PREFIX}_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(report.read_text())


if __name__ == '__main__':
    main()
