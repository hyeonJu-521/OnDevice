"""Verify six KD s3 runs and write a paired validation report and manifest."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'block345_kd_p07_s3_bn01_linear'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan_path = ROOT.parent / 'predictions/block345_kd_p07_s3_v1.json'
    plan = json.loads(plan_path.read_text())
    parent_path = ROOT / 'checkpoints' / (plan['parent_model'] + '.pt')
    assert sha(parent_path) == plan['parent_sha256']
    assert sha(ROOT / 'splits/split_v1.npz') == plan['split_sha256']
    assert sha(ROOT / 'scripts/run_block345_kd_s3.py') == plan['runner_sha256']
    for name, digest in plan['source_sha256'].items():
        assert sha(ROOT / 'src' / name) == digest
    torch.set_num_threads(2)
    parent = torch.load(parent_path, map_location='cpu', weights_only=False)['model']
    names = [n for n in parent if not n.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    target = np.isin(coarse, plan['targets'])
    masks = {'target': target, 'other': ~target, 'overall': np.ones(len(coarse), bool)}
    records, comparisons, artifacts = [], [], []
    for unit in plan['units']:
        pair, corrects, changes = [], [], []
        for weight in plan['weights']:
            stem = f'{unit}_k6498_lr0.001_w{weight}_t15-8-12_e10_sg_bn0.1_linear'
            path = ROOT / 'results/gt_setup' / plan['parent_model'] / (stem + '.json')
            rec = json.loads(path.read_text())
            assert rec['status'] == 'ok' and rec['invariants_verified']
            spec = rec['spec']
            assert spec['model'] == plan['parent_model'] and spec['unit'] == unit
            assert spec['weight'] == weight and spec['loss'] == 'weighted' and spec['select'] == 'grad'
            assert spec['targets'] == plan['targets'] and spec['k'] == plan['k_candidate']
            assert spec['lr'] == plan['lr'] and spec['max_epochs'] == plan['epochs']
            assert not spec['freeze_bn_stats'] and spec['bn_momentum'] == .1 and spec['lr_schedule'] == 'linear'
            assert rec['parent_checkpoint_sha256'] == plan['parent_sha256']
            assert rec['split_sha256'] == plan['split_sha256']
            assert rec['eval_split'] == 'val' and rec['data_seed'] == plan['data_seed']
            assert rec['steps'] == 3520 and rec['final_lr'] == 0
            buffers = rec['bn_buffer_max_abs_changes']
            assert buffers and all(v == 3520 for n, v in buffers.items() if n.endswith('num_batches_tracked'))
            assert any(v > 0 for n, v in buffers.items() if n.endswith('running_mean'))
            with np.load(path.with_suffix('.npz')) as raw:
                assert raw['corrects'].shape == (len(rec['curve']), 5000)
                for i, row in enumerate(rec['curve']):
                    assert row['epoch'] == raw['epochs'][i]
                    assert abs(row['lr'] - .001 * (1 - row['step'] / 3520)) < 1e-12
                    for key, mask in masks.items():
                        assert abs(raw['corrects'][i][mask].mean() * 100 - row[key]) <= .00051
                        change_key = 'recovery' if key == 'target' else key + '_change'
                        assert abs((raw['corrects'][i][mask].mean() - raw['corrects'][0][mask].mean()) * 100 - row[change_key]) <= .00051
                    for group in range(20):
                        assert abs(raw['corrects'][i][coarse == group].mean() * 100 - row['per_superclass'][group]) <= .00051
                corrects.append(raw['corrects'].copy())
            ckpt = ROOT / 'checkpoints' / Path(rec['checkpoint_path']).name
            assert sha(ckpt) == rec['checkpoint_sha256']
            state = torch.load(ckpt, map_location='cpu', weights_only=False)['model']
            changed = {n: state[n] != parent[n] for n in names}
            assert sum(int(m.sum()) for m in changed.values()) == plan['k_candidate']
            changes.append(changed)
            pair.append(rec)
            records.append(rec)
            for artifact in (path, path.with_suffix('.npz'), ckpt):
                artifacts.append({'path': str(artifact.relative_to(ROOT)), 'sha256': sha(artifact), 'bytes': artifact.stat().st_size})
        a, b = pair
        assert {k: v for k, v in a['spec'].items() if k != 'weight'} == {k: v for k, v in b['spec'].items() if k != 'weight'}
        assert a['selected_energy'] == b['selected_energy']
        assert a['curve'][0] == b['curve'][0]
        assert np.array_equal(corrects[0][0], corrects[1][0])
        assert all(torch.equal(changes[0][n], changes[1][n]) for n in names)
        delta = corrects[1][-1].astype(int) - corrects[0][-1].astype(int)
        comparisons.append({'unit': unit, 'weight1_final': a['curve'][-1], 'weight4_final': b['curve'][-1],
                            'weight4_minus_weight1_pp': {k: float(delta[m].mean() * 100) for k, m in masks.items()},
                            'identical_changed_parameter_positions_verified': True})
    summary = {'scope': plan['scope'], 'model_seed': 3, 'data_seed': plan['data_seed'],
               'prediction_path': str(plan_path.relative_to(ROOT.parent)), 'prediction_sha256': sha(plan_path),
               'baseline': records[0]['curve'][0], 'runs': records, 'comparisons': comparisons}
    (ROOT / f'results/{PREFIX}_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    manifest = {'plan': plan, 'plan_sha256': sha(plan_path), 'artifacts': artifacts,
                'torch_version': str(torch.__version__), 'summary_sha256': sha(ROOT / f'results/{PREFIX}_summary.json')}
    (ROOT / f'results/{PREFIX}_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    start = summary['baseline']
    lines = ['# prune_kd 0.7 s3 가중 1배·4배 실험 결과', '',
             'pruning 0.7 KD s3 출발 모델에서 block3·4·5를 각각 독립적으로 10에폭 학습했습니다. '
             '목표 범주 15·8·12, 목표 범주 그래디언트 기반 K=6,498 선택을 유지하고 학습 손실 가중치 1과 4를 비교했습니다.', '',
             'BN running 통계 갱신(momentum 0.1), LR 0.001 → 0 선형 감소, 고정 학습 45,000장·검증 5,000장, '
             'CPU 4스레드 조건입니다. 출발 모델 학습 시드는 3이며 배치·증강 시드는 기존 대조군과 같은 0입니다. 테스트셋은 사용하지 않았습니다.', '',
             f'출발 모델: 목표 {start["target"]:.3f}%, 나머지 {start["other"]:.3f}%, 전체 {start["overall"]:.3f}%.', '',
             '| 단위 | 가중치 | 목표 정확도 (%) | 회복량 (%p) | 나머지 정확도 (%) | 전체 정확도 (%) | 전체 변화 (%p) |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for c in comparisons:
        for weight in (1, 4):
            r = c[f'weight{weight}_final']
            lines.append(f'| {c["unit"]} | {weight}배 | {r["target"]:.3f} | {r["recovery"]:+.3f} | {r["other"]:.3f} | {r["overall"]:.3f} | {r["overall_change"]:+.3f} |')
    lines += ['', '| 단위 | 4배−1배 목표 차이 (%p) | 나머지 차이 (%p) | 전체 차이 (%p) |', '| --- | ---: | ---: | ---: |']
    for c in comparisons:
        d = c['weight4_minus_weight1_pp']
        lines.append(f'| {c["unit"]} | {d["target"]:+.3f} | {d["other"]:+.3f} | {d["overall"]:+.3f} |')
    lines += ['', '## 검증과 해석 범위', '',
              '- 마스크 밖 불변, 실제 변경 파라미터 6,498개와 1배·4배 간 위치 일치, 선택 에너지 일치, JSON·NPZ 정확도, 체크포인트·분할·소스 해시를 검증했습니다.',
              '- 모든 BN 배치 카운터는 3,520 증가했고 최종 LR은 0입니다. BN 버퍼 변화는 K 예산과 별도입니다.',
              '- loss=weighted를 유지해 가중치 1에서도 목표 범주 기준으로 파라미터를 선택합니다. 추가 학습의 손실은 가중 CE이며, KD 교사 손실을 다시 적용하지 않습니다.',
              '- 목표 범주는 기존 FT 기준 15·8·12를 재사용했습니다. KD s3에서 새로 약한 범주로 판정한 결과는 아닙니다.',
              '- 기존 FT s1 결과를 본 뒤 기록한 후속 비교입니다. 한 시드의 검증 결과로 예측 독립성·다중 시드 안정성·통계적 유의성·최종 테스트 성능을 확정하지 않습니다.',
              '- PRD의 기본 출발 조건 prune_ft와 기본 5에폭을 변경하지 않는 별도 10에폭 비교 실험입니다.', '',
              '## 학습 시간', '']
    lines += [f'- {r["spec"]["unit"]} {r["spec"]["weight"]:g}배: {r["sec_per_epoch"] * 10 / 60:.2f}분 (순수 학습 구간)' for r in records]
    lines += ['', '검증·선택용 그래디언트 계산·데이터 준비·파일 저장 시간은 위 시간에서 제외됩니다.', '',
              f'[구조화 요약](../results/{PREFIX}_summary.json) · [manifest](../results/{PREFIX}_manifest.json) · '
              '[실행 로그](../results/block345_kd_p07_s3_bn01_linear_console.log) · '
              '[실행 전 계획](../../predictions/block345_kd_p07_s3_v1.json)', '']
    report = ROOT / 'docs/D_KD07_s3_가중1배4배_실험결과.md'
    report.write_text('\n'.join(lines))
    print(report.read_text())


if __name__ == '__main__':
    main()
