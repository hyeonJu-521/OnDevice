"""Run the requested FT five-seed and KD three-seed weighted comparisons.

Uses the existing training implementation without changing its protocol.
Run --plan once, --check to verify, then invoke without flags to train/resume.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import argparse
import fcntl
import hashlib
import json
import math
import pickle
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import gt_setup as G

PREFIX = 'block345_ft5_kd3_weight1-4_targetsA-B'
PLAN = ROOT.parent / f'predictions/{PREFIX}_v1.json'
STATUS = ROOT / f'results/{PREFIX}_status.json'
REPORT = ROOT / 'docs/D_FT5시드_KD3시드_가중비교_결과.md'
CONFIGS = [
    dict(id=f'{kind.upper()}_{target}_w{weight}', kind=kind, epochs=10,
         weight=weight, freeze=False, schedule='linear',
         targets=targets, model_seeds=seeds)
    for kind, target, targets, seeds in [
        ('ft', 'A', [15, 8, 12], [1, 2, 3, 4, 5]),
        ('kd', 'A', [15, 8, 12], [1, 2, 3]),
        ('kd', 'B', [0, 15, 16], [1, 2, 3])]
    for weight in [1, 4]
]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def specs(plan):
    # Complete each parent seed's conditions before moving to the next seed.
    for seed in plan['model_seeds']:
        for cfg in plan['conditions']:
            if seed not in cfg['model_seeds']:
                continue
            for unit in plan['units']:
                yield cfg['id'], seed, G.Spec(
                    model=f'prune_{cfg["kind"]}_p07_s{seed}', unit=unit,
                    k=plan['k_candidate'], lr=plan['lr'], targets=tuple(cfg['targets']),
                    loss='weighted', weight=cfg['weight'], max_epochs=cfg['epochs'],
                    select='grad', freeze_bn_stats=cfg['freeze'],
                    bn_momentum=0.1, lr_schedule=cfg['schedule'])


def result_path(spec):
    return ROOT / G.OUT_DIR / spec.model / f'{spec.run_id}.json'


def make_plan():
    if PLAN.exists():
        raise FileExistsError(f'Plan already locked: {PLAN}')
    inputs = list((ROOT / 'src').glob('*.py')) + [Path(__file__)]
    inputs += list((ROOT / 'splits').glob('*.npy'))
    inputs += [ROOT / 'splits/split_v1.npz', ROOT / 'configs/reference.json',
               ROOT / 'data/cifar-100-python/train']
    inputs += [ROOT / f'checkpoints/prune_{kind}_p07_s{seed}.pt'
               for kind, seeds in [('ft', range(1, 6)), ('kd', range(1, 4))] for seed in seeds]
    plan = dict(version=1, created_at=now(),
                scope='User clarified: FT target A s1-5; KD targets A and B s1-3; weights 1 and 4; validation only, not blinded',
                model_seeds=[1, 2, 3, 4, 5], data_seed=0,
                units=['block3', 'block4', 'block5'], k_candidate=6498, lr=0.001,
                batch_size=128, conditions=CONFIGS, expected_runs=66,
                environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                 numpy=np.__version__, device='cpu', threads=4),
                source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                input_sha256={str(p.relative_to(ROOT.parent)): sha(p) for p in inputs},
                evaluation='Mean and sample standard deviation (ddof=1), seedwise results, paired weight4-minus-weight1; no test access',
                exclusions='No BN-fixed, constant-LR or standalone 5-epoch runs; no KD seeds 4-5. Final K and weak targets are not reselected.',
                error_hypotheses=['Ground-truth rank varies by model seed',
                                  'Local gradient rank need not follow recovery rank',
                                  'BN buffers and LR schedule are confounded in E1 versus E2'])
    save(PLAN, plan)
    print(f'Locked plan: {PLAN}', flush=True)


def preflight(plan):
    for name, digest in plan['input_sha256'].items():
        assert sha(ROOT.parent / name) == digest, f'Locked input changed: {name}'
    assert str(torch.__version__) == plan['environment']['torch']
    assert G.DATA_SEED == plan['data_seed'] and G.BATCH == plan['batch_size']
    with np.load(ROOT / 'splits/split_v1.npz') as split:
        train, val = split['train_idx'], split['val_idx']
        assert len(train) == 45000 and len(val) == 5000
        assert not np.intersect1d(train, val).size
        assert np.array_equal(np.sort(np.r_[train, val]), np.arange(50000))
    assert np.array_equal(val, np.load(ROOT / 'splits/val_indices.npy'))
    with (ROOT / 'data/cifar-100-python/train').open('rb') as f:
        raw = pickle.load(f, encoding='bytes')
    for key, filename in [('fine_labels', 'val_labels.npy'), ('coarse_labels', 'val_coarse_labels.npy')]:
        assert np.array_equal(np.asarray(raw[key.encode()])[val], np.load(ROOT / 'splits' / filename))
    assert np.all(np.bincount(np.load(ROOT / 'splits/val_coarse_labels.npy'), minlength=20) == 250)
    for kind, seeds in [('ft', range(1, 6)), ('kd', range(1, 4))]:
        for seed in seeds:
            model = G.load_model(ROOT / f'checkpoints/prune_{kind}_p07_s{seed}.pt', 'cpu')
            assert model.width == 19 and sum(p.numel() for p in model.parameters()) == 1002027
    assert len(list(specs(plan))) == plan['expected_runs']
    print('Preflight OK: 8 parent checkpoints, fixed split, locked sources, validation only.', flush=True)


def verify(plan, spec):
    path = result_path(spec)
    rec = json.loads(path.read_text())
    actual = dict(rec['spec'])
    # The original November-18 records predate explicit BN/LR metadata fields.
    actual.setdefault('freeze_bn_stats', True)
    actual.setdefault('bn_momentum', 0.1)
    actual.setdefault('lr_schedule', 'constant')
    assert actual == json.loads(json.dumps(asdict(spec))), path
    assert rec['status'] == 'ok' and rec['invariants_verified']
    assert rec['eval_split'] == 'val' and rec['data_seed'] == 0
    assert rec['parent_checkpoint_sha256'] == plan['input_sha256'][f'project/checkpoints/{spec.model}.pt']
    assert rec['split_sha256'] == plan['input_sha256']['project/splits/split_v1.npz']
    steps = math.ceil(45000 / G.BATCH) * spec.max_epochs
    assert rec['steps'] == steps and rec['curve'][-1]['epoch'] == spec.max_epochs
    checkpoint = ROOT / 'checkpoints' / Path(rec['checkpoint_path']).name
    assert sha(checkpoint) == rec['checkpoint_sha256']
    parent = torch.load(ROOT / f'checkpoints/{spec.model}.pt', map_location='cpu', weights_only=False)['model']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    from src.units import unit_of
    changed = {}
    for name, value in parent.items():
        delta = state[name] != value
        if name.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            if spec.freeze_bn_stats:
                assert torch.equal(state[name], value), name
            else:
                assert abs(float((state[name] - value).abs().max()) - rec['bn_buffer_max_abs_changes'][name]) < 1e-7
                if name.endswith('num_batches_tracked'):
                    assert float((state[name] - value).item()) == steps
        else:
            changed[name] = delta
            if unit_of(name) != spec.unit:
                assert not delta.any(), name
    assert sum(int(v.sum()) for v in changed.values()) == spec.k
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    masks = dict(target=np.isin(coarse, spec.targets), other=~np.isin(coarse, spec.targets), overall=np.ones(5000, dtype=bool))
    with np.load(path.with_suffix('.npz')) as data:
        correct = data['corrects'].copy()
        assert correct.shape == (len(rec['curve']), 5000)
        for i, row in enumerate(rec['curve']):
            assert row['epoch'] == data['epochs'][i]
            if 'lr' in row:
                expected = spec.lr if spec.lr_schedule == 'constant' else spec.lr * (1 - row['step'] / steps)
                assert abs(row['lr'] - expected) < 1e-12
            for key, mask in masks.items():
                assert abs(correct[i][mask].mean() * 100 - row[key]) < .00051
                delta_key = 'recovery' if key == 'target' else key + '_change'
                assert abs((correct[i][mask].mean() - correct[0][mask].mean()) * 100 - row[delta_key]) < .00051
            for group in range(20):
                assert abs(correct[i][coarse == group].mean() * 100 - row['per_superclass'][group]) < .00051
    if not spec.freeze_bn_stats:
        assert rec['final_lr'] == 0
    metrics = {key: float((correct[-1][mask].mean() - correct[0][mask].mean()) * 100) for key, mask in masks.items()}
    return dict(record=rec, record_path=str(path.relative_to(ROOT)), metrics=metrics, correct=correct, changed=changed,
                artifacts={str(p.relative_to(ROOT)): sha(p) for p in [path, path.with_suffix('.npz'), checkpoint]})


def summarize(plan, verified):
    rows = []
    for (condition, seed, unit), v in verified.items():
        rows.append(dict(condition=condition, model_seed=seed, unit=unit,
                         delta_pp=v['metrics'], record_path=v['record_path'],
                         artifact_sha256=v['artifacts']))
    aggregates, pairs = [], []
    lines = ['# FT 5시드·KD 3시드 가중 1배·4배 비교 결과', '',
             f'검증 완료 {len(rows)}/66회. 완료되지 않은 묶음은 부분 집계이며 최종 결과가 아닙니다.', '',
             'FT: 목표 A 15·8·12, s1~s5. KD: 목표 A와 B 0·15·16 각각 s1~s3. K 후보 6,498, 데이터 시드 0, 검증셋만 평가. ±는 표본 표준편차(ddof=1)이며 서로 다른 목표의 결과를 합산하지 않습니다.', '',
             '| 조건 | 단위 | 완료 시드 | 목표 회복 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |',
             '| --- | --- | --- | --- | --- | --- |']
    for cfg in plan['conditions']:
        for unit in plan['units']:
            group = [r for r in rows if r['condition'] == cfg['id'] and r['unit'] == unit]
            if not group:
                continue
            metrics = {key: dict(mean=float(np.mean([r['delta_pp'][key] for r in group])),
                                 std=float(np.std([r['delta_pp'][key] for r in group], ddof=1)) if len(group) > 1 else None) for key in ['target', 'other', 'overall']}
            aggregates.append(dict(condition=cfg['id'], unit=unit, seeds=[r['model_seed'] for r in group], metrics=metrics))
            cells = [f'{v["mean"]:+.3f} ± {v["std"]:.3f}' if v['std'] is not None else f'{v["mean"]:+.3f} (1시드)' for v in metrics.values()]
            lines.append(f'| {cfg["id"]} | {unit} | {",".join(str(r["model_seed"]) for r in group)} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 4배−1배 대응 차이', '', '| 모델 | 단위 | 시드 | 목표 (%p) | 나머지 (%p) | 전체 (%p) |', '| --- | --- | --- | --- | --- | --- |']
    for kind, one, four in [('FT_A', 'FT_A_w1', 'FT_A_w4'), ('KD_A', 'KD_A_w1', 'KD_A_w4'), ('KD_B', 'KD_B_w1', 'KD_B_w4')]:
        for seed in plan['model_seeds']:
            for unit in plan['units']:
                a, b = verified.get((one, seed, unit)), verified.get((four, seed, unit))
                if a is None or b is None:
                    continue
                assert np.array_equal(a['correct'][0], b['correct'][0])
                assert a['record']['selected_energy'] == b['record']['selected_energy']
                assert all(torch.equal(a['changed'][n], b['changed'][n]) for n in a['changed'])
                metrics = {key: b['metrics'][key] - a['metrics'][key] for key in a['metrics']}
                pairs.append(dict(model=kind, model_seed=seed, unit=unit, delta_pp=metrics))
                lines.append(f'| {kind} | {unit} | {seed} | ' + ' | '.join(f'{v:+.3f}' for v in metrics.values()) + ' |')
    paired_aggregates = []
    for kind in ['FT_A', 'KD_A', 'KD_B']:
        for unit in plan['units']:
            group = [r for r in pairs if r['model'] == kind and r['unit'] == unit]
            if group:
                paired_aggregates.append(dict(model=kind, unit=unit, seeds=[r['model_seed'] for r in group], metrics={key: dict(mean=float(np.mean([r['delta_pp'][key] for r in group])), std=float(np.std([r['delta_pp'][key] for r in group], ddof=1)) if len(group) > 1 else None) for key in ['target','other','overall']}))
    lines += ['', '## 조건 정의', '', *[f'- {c["id"]}: {c["kind"].upper()}, {c["epochs"]}에폭, 가중 {c["weight"]}배, BN {"고정" if c["freeze"] else "갱신 0.1"}, LR {c["schedule"]}.' for c in plan['conditions']], '',
              '전 조건 BN 갱신 0.1·LR 선형 감소·10에폭이며 BN 버퍼 변화는 K와 별도입니다. 이전 결과를 본 후의 시드 확장이며 독립적인 맹검 예측이나 최종 테스트 결과가 아닙니다.', '']
    save(ROOT / f'results/{PREFIX}_summary.json', dict(plan_sha256=sha(PLAN), updated_at=now(), expected_runs=66, completed_runs=len(rows), eval_split='val', std_ddof=1, runs=rows, aggregate=aggregates, pairs=pairs, paired_aggregate=paired_aggregates))
    REPORT.write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.plan:
        make_plan()
        return
    plan = json.loads(PLAN.read_text())
    torch.set_num_threads(plan['environment']['threads'])
    with (ROOT / f'results/{PREFIX}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(plan)
        verified = {}
        for condition, seed, spec in specs(plan):
            if result_path(spec).exists():
                verified[condition, seed, spec.unit] = verify(plan, spec)
        summarize(plan, verified)
        state = dict(status='checked' if args.check else 'running', pid=os.getpid(), started_at=now(), plan_sha256=sha(PLAN), expected_runs=66, completed_runs=len(verified))
        save(STATUS, state)
        print(f'Verified existing runs: {len(verified)}; remaining: {66-len(verified)}', flush=True)
        if args.check:
            return
        try:
            for seed in plan['model_seeds']:
                for cfg in plan['conditions']:
                    group = [(c, s, spec) for c, s, spec in specs(plan) if c == cfg['id'] and s == seed]
                    todo = [spec for c, s, spec in group if (c, s, spec.unit) not in verified]
                    if not todo:
                        continue
                    spec = todo[0]
                    state.update(condition=cfg['id'], model_seed=seed, updated_at=now())
                    save(STATUS, state)
                    print(f'RUN {cfg["id"]} seed={seed} units={[s.unit for s in todo]}', flush=True)
                    G.run(ROOT, spec.model, targets=spec.targets, units=[s.unit for s in todo], ks=[spec.k], lrs=[spec.lr], max_epochs=spec.max_epochs, loss=spec.loss, weight=spec.weight, select=spec.select, device='cpu', freeze_bn_stats=spec.freeze_bn_stats, bn_momentum=spec.bn_momentum, lr_schedule=spec.lr_schedule)
                    for c, s, spec in group:
                        verified[c, s, spec.unit] = verify(plan, spec)
                    summarize(plan, verified)
                    state.update(completed_runs=len(verified), updated_at=now())
                    save(STATUS, state)
            state.update(status='complete', finished_at=now())
            save(STATUS, state)
        except BaseException as e:
            state.update(status='failed', error=repr(e), updated_at=now())
            save(STATUS, state)
            raise


if __name__ == '__main__':
    main()
