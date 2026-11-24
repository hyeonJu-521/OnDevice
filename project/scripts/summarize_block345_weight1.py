"""Verify weight-one controls and compare paired validation outcomes to weight four."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'block345_weight1_bn01_linear'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prediction = ROOT.parent / 'predictions/block345_s1_v4_weight1.json'
    plan = json.loads(prediction.read_text())
    assert sha(ROOT / 'checkpoints/prune_ft_p07_s1.pt') == plan['parent_sha256']
    assert sha(ROOT / 'splits/split_v1.npz') == plan['split_sha256']
    assert sha(ROOT / 'scripts/run_block345_weight1.py') == plan['runner_sha256']
    for name, digest in plan['source_sha256'].items():
        assert sha(ROOT / 'src' / name) == digest
    torch.set_num_threads(2)
    parent_state = torch.load(ROOT / 'checkpoints/prune_ft_p07_s1.pt', map_location='cpu', weights_only=False)['model']
    parameter_names = [n for n in parent_state if not n.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    target = np.isin(coarse, plan['targets'])
    artifacts, records, comparisons = [], [], []
    for unit in plan['units']:
        stem = f'{unit}_k6498_lr0.001_w1_t15-8-12_e10_sg_bn0.1_linear'
        path = ROOT / 'results/gt_setup/prune_ft_p07_s1' / (stem + '.json')
        old_path = path.with_name(path.name.replace('_w1_', '_w4_'))
        rec, old = json.loads(path.read_text()), json.loads(old_path.read_text())
        spec, old_spec = rec['spec'], old['spec']
        assert spec['weight'] == 1 and old_spec['weight'] == 4
        assert {k: v for k, v in spec.items() if k != 'weight'} == {k: v for k, v in old_spec.items() if k != 'weight'}
        assert spec['loss'] == 'weighted' and spec['unit'] == unit
        assert rec['status'] == 'ok' and rec['invariants_verified']
        assert rec['eval_split'] == 'val' and rec['data_seed'] == old['data_seed'] == plan['data_seed']
        assert rec['parent_checkpoint_sha256'] == old['parent_checkpoint_sha256'] == plan['parent_sha256']
        assert rec['split_sha256'] == old['split_sha256'] == plan['split_sha256']
        assert rec['steps'] == 3520 and rec['final_lr'] == 0
        assert rec['selected_energy'] == old['selected_energy']
        assert rec['curve'][0] == old['curve'][0]
        changes = rec['bn_buffer_max_abs_changes']
        assert changes and all(v == 3520 for n, v in changes.items() if n.endswith('num_batches_tracked'))
        assert any(v > 0 for n, v in changes.items() if n.endswith('running_mean'))
        with np.load(path.with_suffix('.npz')) as raw, np.load(old_path.with_suffix('.npz')) as old_raw:
            assert raw['corrects'].shape == (len(rec['curve']), 5000)
            assert np.array_equal(raw['epochs'], old_raw['epochs'])
            assert np.array_equal(raw['corrects'][0], old_raw['corrects'][0])
            for i, row in enumerate(rec['curve']):
                assert row['epoch'] == raw['epochs'][i]
                assert abs(row['lr'] - .001 * (1 - row['step'] / 3520)) < 1e-12
                for key, mask in [('overall', np.ones(5000, bool)), ('target', target), ('other', ~target)]:
                    assert abs(raw['corrects'][i][mask].mean() * 100 - row[key]) <= .00051
                for g in range(20):
                    assert abs(raw['corrects'][i][coarse == g].mean() * 100 - row['per_superclass'][g]) <= .00051
            final_delta = old_raw['corrects'][-1].astype(int) - raw['corrects'][-1].astype(int)
            comparison = {'unit': unit, 'weight1_final': rec['curve'][-1], 'weight4_final': old['curve'][-1],
                          'weight4_minus_weight1_pp': {name: float(final_delta[mask].mean() * 100) for name, mask in [('target', target), ('other', ~target), ('overall', np.ones(5000, bool))]},
                          'target_paired_counts': {str(v): int((final_delta[target] == v).sum()) for v in (-1, 0, 1)}}
            comparisons.append(comparison)
        checkpoint = ROOT / 'checkpoints' / Path(rec['checkpoint_path']).name
        assert sha(checkpoint) == rec['checkpoint_sha256']
        states = [torch.load(p, map_location='cpu', weights_only=False)['model'] for p in
                  (checkpoint, ROOT / 'checkpoints' / Path(old['checkpoint_path']).name)]
        changed = [{n: state[n] != parent_state[n] for n in parameter_names} for state in states]
        assert all(sum(int(m.sum()) for m in masks.values()) == plan['k_candidate'] for masks in changed)
        assert all(torch.equal(changed[0][n], changed[1][n]) for n in parameter_names)
        comparison['changed_parameters_each'] = plan['k_candidate']
        comparison['identical_changed_parameter_positions_verified'] = True
        for artifact in [path, path.with_suffix('.npz'), checkpoint, old_path, old_path.with_suffix('.npz')]:
            artifacts.append({'path': str(artifact.relative_to(ROOT)), 'sha256': sha(artifact),
                              'bytes': artifact.stat().st_size, 'in_git': artifact.suffix != '.pt'})
        records.append(rec)
    summary = {'scope': 'One-seed descriptive validation control; not a calibrated noise interval',
               'prediction_path': str(prediction.relative_to(ROOT.parent)), 'prediction_sha256': sha(prediction),
               'baseline': records[0]['curve'][0], 'runs': records, 'comparisons': comparisons}
    (ROOT / f'results/{PREFIX}_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    manifest = {'prediction_sha256': sha(prediction), 'parent_sha256': plan['parent_sha256'],
                'split_sha256': plan['split_sha256'], 'source_sha256': plan['source_sha256'],
                'runner_sha256': plan['runner_sha256'], 'torch_version': records[0]['torch_version'],
                'device': records[0]['device'], 'artifacts': artifacts}
    (ROOT / f'results/{PREFIX}_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    start = summary['baseline']
    lines = ['# 가중 1배 대조 실험 결과', '',
             's1 pruning 0.7 일반 FT 출발 모델에서 block3·4·5를 각각 독립적으로 10에폭 학습했습니다. '
             '기존 4배 실험과 목표 범주 그래디언트 기반 K=6,498 선택을 유지하고, 학습 손실 가중치만 1로 바꿨습니다. '
             '모든 범주의 학습 손실을 동일하게 반영합니다.', '',
             'BN running 통계 갱신(momentum 0.1), 초기 LR 0.001 → 0 선형 감소, '
             '고정 학습 45,000장·검증 5,000장, 데이터 시드 0, CPU 4스레드를 유지했습니다. 테스트셋은 사용하지 않았습니다.', '',
             f'출발 모델: 목표 정확도 {start["target"]:.3f}%, 나머지 {start["other"]:.3f}%, 전체 {start["overall"]:.3f}%.', '',
             '| 단위 | 1배 목표 정확도 (%) | 1배 회복량 (%p) | 4배 회복량 (%p) | 4배−1배 목표 차이 (%p) | 1배 전체 정확도 (%) | 1배 전체 변화 (%p) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in comparisons:
        a, b = c['weight1_final'], c['weight4_final']
        lines.append(f'| {c["unit"]} | {a["target"]:.3f} | {a["recovery"]:+.3f} | {b["recovery"]:+.3f} | {c["weight4_minus_weight1_pp"]["target"]:+.3f} | {a["overall"]:.3f} | {a["overall_change"]:+.3f} |')
    lines += ['', '| 단위 | 1배 나머지 정확도 (%) | 4배 나머지 정확도 (%) | 4배−1배 나머지 차이 (%p) | 4배−1배 전체 차이 (%p) |',
              '| --- | ---: | ---: | ---: | ---: |']
    for c in comparisons:
        a, b = c['weight1_final'], c['weight4_final']
        lines.append(f'| {c["unit"]} | {a["other"]:.3f} | {b["other"]:.3f} | {c["weight4_minus_weight1_pp"]["other"]:+.3f} | {c["weight4_minus_weight1_pp"]["overall"]:+.3f} |')
    lines += ['', '## 해석과 검증', '',
              '- 1배 회복량은 일반적인 추가 학습과 BN 통계 갱신을 함께 포함합니다. 무작위 노이즈만을 측정한 값이 아닙니다.',
              '- 4배−1배 차이는 동일 조건에서 목표 범주 손실을 더 강조했을 때의 추가 변화를 나타냅니다. 한 시드만으로 통계적 유의성이나 노이즈 범위를 확정하지 않습니다.',
              '- 파라미터 선택 기준을 유지하기 위해 loss=weighted, weight=1을 사용했습니다. loss=plain은 전체 범주 그래디언트로 K를 다시 고르므로 이번 비교와 다릅니다.',
              '- 마스크 밖 파라미터 불변, K=6,498, 선택 에너지와 실제 변경된 6,498개 파라미터 위치의 1배·4배 간 일치, 출발 체크포인트·분할·소스·산출물 해시, JSON과 이미지별 NPZ 정확도를 확인했습니다.',
              '- 모든 BN 배치 카운터는 3,520 증가했고 최종 LR은 0입니다. BN 버퍼 변화는 K 예산과 별도로 기록했습니다.',
              '- 기존 4배 결과를 확인한 뒤 계획을 기록한 후속 대조 실험입니다. 사전 예측 검증·다중 시드·사후 되돌리기·최종 테스트 결과와 구분합니다.', '',
              '## 학습 시간', '']
    lines += [f'- {r["spec"]["unit"]}: {r["sec_per_epoch"] * 10 / 60:.2f}분 (순수 학습 구간)' for r in records]
    lines += ['', '검증·그래디언트 선택·데이터 준비·저장 시간은 위 시간에서 제외됩니다.', '',
              f'[구조화 요약](../results/{PREFIX}_summary.json) · [manifest](../results/{PREFIX}_manifest.json) · '
              '[실행 로그](../results/block345_s1_weight1_bn01_linear_console.log) · '
              '[4배 결과](D_BN갱신_선형LR_재실험결과.md)', '']
    report = ROOT / 'docs/D_가중1배_대조실험결과.md'
    report.write_text('\n'.join(lines))
    print(report.read_text())


if __name__ == '__main__':
    main()
