"""Verify all 18 artifacts and report per-seed and mean/std weight comparisons."""
import json
from pathlib import Path

import numpy as np
import torch

from run_block345_kd_targets01516 import ROOT, PREFIX, PLAN, sha, save_json, specs, result_path, preflight, verify_record


def main():
    plan = json.loads(PLAN.read_text())
    torch.set_num_threads(2)
    preflight(plan)
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    target = np.isin(coarse, plan['targets'])
    masks = {'target': target, 'other': ~target, 'overall': np.ones(len(coarse), dtype=bool)}
    records, pairs, artifacts = [], [], []
    per_pair = {}
    for seed, spec in specs(plan):
        rec = verify_record(plan, spec)
        path = result_path(spec)
        checkpoint = Path(rec['checkpoint_path'])
        parent = torch.load(ROOT / f'checkpoints/{spec.model}.pt', map_location='cpu', weights_only=False)['model']
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
        changed = {name: state[name] != value for name, value in parent.items()
                   if not name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
        assert sum(int(mask.sum()) for mask in changed.values()) == spec.k
        for name, value in rec['bn_buffer_max_abs_changes'].items():
            assert float((state[name] - parent[name]).abs().max()) == value
            if name.endswith('num_batches_tracked'):
                assert value == rec['steps']
        assert any(value > 0 for name, value in rec['bn_buffer_max_abs_changes'].items() if name.endswith('running_mean'))
        with np.load(path.with_suffix('.npz')) as raw:
            corrects = raw['corrects'].copy()
            assert corrects.shape == (len(rec['curve']), 5000)
            for index, row in enumerate(rec['curve']):
                assert row['epoch'] == raw['epochs'][index]
                assert abs(row['lr'] - spec.lr * (1 - row['step'] / rec['steps'])) < 1e-12
                for key, mask in masks.items():
                    assert abs(corrects[index][mask].mean() * 100 - row[key]) < .00051
                    delta_key = 'recovery' if key == 'target' else f'{key}_change'
                    delta = (corrects[index][mask].mean() - corrects[0][mask].mean()) * 100
                    assert abs(delta - row[delta_key]) < .00051
                for group in range(20):
                    assert abs(corrects[index][coarse == group].mean() * 100 - row['per_superclass'][group]) < .00051
        per_pair.setdefault((seed, spec.unit), {})[spec.weight] = (rec, corrects, changed)
        records.append({'model_seed': seed, **rec})
        for artifact in (path, path.with_suffix('.npz'), checkpoint):
            artifacts.append({'path': str(artifact.relative_to(ROOT)), 'sha256': sha(artifact), 'bytes': artifact.stat().st_size})
    for (seed, unit), entries in per_pair.items():
        a, b = [entries[weight] for weight in plan['weights']]
        assert {key: val for key, val in a[0]['spec'].items() if key != 'weight'} == {key: val for key, val in b[0]['spec'].items() if key != 'weight'}
        assert a[0]['selected_energy'] == b[0]['selected_energy']
        assert np.array_equal(a[1][0], b[1][0])
        assert all(torch.equal(a[2][name], b[2][name]) for name in a[2])
        delta = b[1][-1].astype(int) - a[1][-1].astype(int)
        pairs.append({'model_seed': seed, 'unit': unit, 'identical_changed_positions': True,
                      'weight4_minus_weight1_pp': {key: float(delta[mask].mean() * 100) for key, mask in masks.items()}})
    aggregate = []
    for unit in plan['units']:
        for weight in plan['weights']:
            rows = [rec['curve'][-1] for rec in records if rec['spec']['unit'] == unit and rec['spec']['weight'] == weight]
            assert len(rows) == len(plan['model_seeds'])
            values = {key: {'mean': float(np.mean([row[key] for row in rows])),
                            'std': float(np.std([row[key] for row in rows], ddof=1))}
                      for key in ('target', 'recovery', 'other', 'other_change', 'overall', 'overall_change')}
            aggregate.append({'unit': unit, 'weight': weight, 'metrics': values})
    paired_aggregate = []
    for unit in plan['units']:
        group = [pair for pair in pairs if pair['unit'] == unit]
        paired_aggregate.append({'unit': unit, 'metrics': {
            key: {'mean': float(np.mean([pair['weight4_minus_weight1_pp'][key] for pair in group])),
                  'std': float(np.std([pair['weight4_minus_weight1_pp'][key] for pair in group], ddof=1))}
            for key in masks}})
    summary = {'plan_sha256': sha(PLAN), 'eval_split': 'val', 'std_ddof': 1,
               'runs': records, 'pairs': pairs, 'aggregate': aggregate, 'paired_aggregate': paired_aggregate}
    summary_path = ROOT / f'results/{PREFIX}_summary.json'
    save_json(summary_path, summary)
    save_json(ROOT / f'results/{PREFIX}_manifest.json', {
        'plan': plan, 'plan_sha256': sha(PLAN), 'summary_sha256': sha(summary_path), 'artifacts': artifacts})
    lines = ['# KD pruning 0.7: 목표 0·15·16, 3시드, 가중 1배·4배', '',
             's1~s3의 KD 출발 모델에서 block3·4·5를 독립적으로 10에폭 학습한 18회 결과입니다. '
             '목표 범주는 사용자 지정 수생 포유류(0)·파충류(15)·작은 포유류(16)이며, 검증셋만 평가했습니다.', '',
             'K 후보 6,498, 목표 범주 그래디언트 선택, BN momentum 0.1 갱신, LR 0.001→0 선형 감소를 사용했습니다. '
             '두 가중치 모두 loss=weighted이며 선택 마스크와 배치·증강 시드 0이 같습니다. '
             '모델 학습 시드 1·2·3의 계보만 바뀝니다. 회복 학습은 가중 CE이며 교사 KD 손실은 적용하지 않습니다.', '',
             '## 3시드 평균 ± 표본 표준편차', '',
             '| 단위 | 가중치 | 목표 정확도 (%) | 회복량 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    def fmt(metric):
        return f'{metric["mean"]:.3f} ± {metric["std"]:.3f}'
    for row in aggregate:
        vals = ' | '.join(fmt(row['metrics'][key]) for key in ('target', 'recovery', 'other_change', 'overall_change'))
        lines.append(f'| {row["unit"]} | {row["weight"]} | {vals} |')
    lines += ['', '## 4배−1배 대응 차이: 3시드 평균 ± 표본 표준편차', '',
              '| 단위 | 목표 (%p) | 나머지 (%p) | 전체 (%p) |', '| --- | ---: | ---: | ---: |']
    for row in paired_aggregate:
        vals = ' | '.join(fmt(row['metrics'][key]) for key in masks)
        lines.append(f'| {row["unit"]} | {vals} |')
    lines += ['', '## 시드별 결과', '',
              '| 모델 시드 | 단위 | 가중치 | 목표 정확도 (%) | 회복량 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for rec in records:
        row, spec = rec['curve'][-1], rec['spec']
        vals = ' | '.join(f'{row[key]:.3f}' for key in ('target', 'recovery', 'other_change', 'overall_change'))
        lines.append(f'| {rec["model_seed"]} | {spec["unit"]} | {spec["weight"]} | {vals} |')
    lines += ['', '## 검증과 해석 범위', '',
              '- 18개 실행의 마스크 밖 불변 검사, 변경 파라미터 K개, 1배·4배 간 변경 위치·선택 에너지 일치, BN 카운터, 최종 LR 0, JSON·NPZ 정확도와 해시를 확인했습니다.',
              '- 목표 3개 각각의 정확도와 모든 중간 평가값은 구조화 요약의 per_superclass 및 curve에 포함됩니다. 5에폭 시점은 10에폭 스케줄의 중간 관찰입니다.',
              '- 사용자 지정 범주에 대한 후속 비교이며 약한 범주를 독립적으로 새로 판정하거나 맹검 예측을 검증한 실험은 아닙니다. 기존 15·8·12 결과와 합산하지 않습니다.',
              '- BN 버퍼 변화는 K개 학습 파라미터와 별도입니다. 3시드 표준편차는 통계적 유의성이나 최종 테스트 성능을 확정하지 않습니다.', '',
              f'[실행 전 계획](../../predictions/{PLAN.name}) · [요약](../results/{PREFIX}_summary.json) · '
              f'[manifest](../results/{PREFIX}_manifest.json) · [로그](../results/{PREFIX}_console.log)', '']
    report = ROOT / 'docs/D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md'
    report.write_text('\n'.join(lines))
    print(report.read_text(), flush=True)


if __name__ == '__main__':
    main()
