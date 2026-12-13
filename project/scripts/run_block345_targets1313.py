"""Queue the FT target-1/3/13 control after the existing recovery batch."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch
import run_block345_five_seeds as R

ROOT = R.ROOT
PREFIX = 'block345_ft_s12345_t1-3-13_weight1-4_bn01_linear'
PLAN = ROOT.parent / f'predictions/{PREFIX}_v1.json'
STATUS = ROOT / f'results/{PREFIX}_status.json'
REPORT = ROOT / 'docs/D_FT_목표1-3-13_5시드_실험결과.md'
PREDECESSOR = ROOT / 'results/block345_ft5_kd3_weight1-4_targetsA-B.lock'


def make_plan():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    prior = json.loads(R.PLAN.read_text())
    inputs = {name: digest for name, digest in prior['input_sha256'].items()
              if 'checkpoints/prune_kd_' not in name}
    inputs[str(Path(__file__).resolve().relative_to(ROOT.parent))] = R.sha(__file__)
    plan = dict(version=1, created_at=R.now(),
                scope='User-requested FT control targets 1/3/13, blocks 3/4/5, weights 1/4, model seeds 1-5; validation only; not blinded',
                model_seeds=[1, 2, 3, 4, 5], data_seed=0,
                units=['block3', 'block4', 'block5'], k_candidate=6498, lr=0.001,
                batch_size=128, expected_runs=30, environment=prior['environment'],
                input_sha256=inputs, source_commit=prior['source_commit'],
                conditions=[dict(id=f'FT_C_w{w}', kind='ft', epochs=10, weight=w,
                                 freeze=False, schedule='linear', targets=[1,3,13],
                                 model_seeds=[1,2,3,4,5]) for w in [1,4]],
                target_description='User-specified non-weak control group; not independently reclassified using new seeds',
                evaluation='Validation only, exact NPZ-based recovery and paired 4-minus-1 differences, mean and sample SD; no test access',
                queue_after='block345_ft5_kd3_weight1-4_targetsA-B',
                exclusions='No blocks 0-2, KD, BN-fixed runs, test-set tuning, or change to global final K')
    R.save(PLAN, plan)
    print(f'Locked plan: {PLAN}', flush=True)


def preflight(plan):
    for name, digest in plan['input_sha256'].items():
        assert R.sha(ROOT.parent / name) == digest, name
    assert str(torch.__version__) == plan['environment']['torch']
    assert R.G.DATA_SEED == plan['data_seed'] and R.G.BATCH == plan['batch_size']
    with np.load(ROOT / 'splits/split_v1.npz') as split:
        train, val = split['train_idx'], split['val_idx']
        assert len(train) == 45000 and len(val) == 5000
        assert np.array_equal(np.sort(np.r_[train, val]), np.arange(50000))
        assert not np.intersect1d(train, val).size
        assert np.array_equal(val, np.load(ROOT / 'splits/val_indices.npy'))
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    assert np.all(np.bincount(coarse, minlength=20) == 250)
    assert np.isin(coarse, [1,3,13]).sum() == 750
    for seed in plan['model_seeds']:
        model = R.G.load_model(ROOT / f'checkpoints/prune_ft_p07_s{seed}.pt', 'cpu')
        assert model.width == 19 and sum(p.numel() for p in model.parameters()) == 1002027
    assert len(list(R.specs(plan))) == plan['expected_runs']
    print('Preflight OK: five FT parents, locked inputs, 30 specs, fixed split, validation only.', flush=True)


def summarize(plan, verified):
    rows = [dict(condition=c, model_seed=seed, unit=unit, delta_pp=v['metrics'],
                 record_path=v['record_path'], artifact_sha256=v['artifacts'])
            for (c, seed, unit), v in verified.items()]
    aggregates, pairs = [], []
    lines = ['# FT 목표 1·3·13: 5시드 가중 1배·4배 회복 실험', '',
             f'검증 완료 {len(rows)}/30회. 5시드 미완료 집계는 부분 결과입니다.', '',
             'block3·4·5 독립 실행, K 후보 6,498, 10에폭, BN momentum 0.1 갱신, LR 0.001→0 선형 감소, 데이터 시드 0. 검증셋만 평가하며 테스트셋은 사용하지 않습니다.', '',
             '목표 1·3·13은 사용자 지정 대조 범주입니다. 새 시드에서 약하지 않음을 독립적으로 검증했다는 뜻은 아닙니다. ±는 표본 표준편차(ddof=1)입니다.', '',
             '| 가중치 | 블록 | 완료 시드 | 목표 회복 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |',
             '| --- | --- | --- | --- | --- | --- |']
    for weight in [1,4]:
        for unit in plan['units']:
            group = [r for r in rows if r['condition'] == f'FT_C_w{weight}' and r['unit'] == unit]
            if not group:
                continue
            metrics = {key: dict(mean=float(np.mean([r['delta_pp'][key] for r in group])),
                                 std=float(np.std([r['delta_pp'][key] for r in group], ddof=1)) if len(group)>1 else None)
                       for key in ['target','other','overall']}
            aggregates.append(dict(weight=weight, unit=unit, seeds=[r['model_seed'] for r in group], metrics=metrics))
            cells = [f'{v["mean"]:+.3f} ± {v["std"]:.3f}' if v['std'] is not None else f'{v["mean"]:+.3f} (1시드)' for v in metrics.values()]
            lines.append(f'| {weight} | {unit} | {",".join(str(r["model_seed"]) for r in group)} | ' + ' | '.join(cells) + ' |')
    for seed in plan['model_seeds']:
        for unit in plan['units']:
            a, b = verified.get(('FT_C_w1',seed,unit)), verified.get(('FT_C_w4',seed,unit))
            if a is None or b is None:
                continue
            assert np.array_equal(a['correct'][0], b['correct'][0])
            assert a['record']['selected_energy'] == b['record']['selected_energy']
            assert all(torch.equal(a['changed'][name],b['changed'][name]) for name in a['changed'])
            pairs.append(dict(model_seed=seed,unit=unit,delta_pp={key:b['metrics'][key]-a['metrics'][key] for key in a['metrics']}))
    paired_aggregate = []
    for unit in plan['units']:
        group = [r for r in pairs if r['unit']==unit]
        if group:
            paired_aggregate.append(dict(unit=unit,seeds=[r['model_seed'] for r in group],metrics={key:dict(mean=float(np.mean([r['delta_pp'][key] for r in group])),std=float(np.std([r['delta_pp'][key] for r in group],ddof=1)) if len(group)>1 else None) for key in ['target','other','overall']}))
    R.save(ROOT / f'results/{PREFIX}_summary.json', dict(plan_sha256=R.sha(PLAN),updated_at=R.now(),eval_split='val',expected_runs=30,completed_runs=len(rows),std_ddof=1,runs=rows,aggregate=aggregates,pairs=pairs,paired_aggregate=paired_aggregate))
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.plan:
        make_plan()
        return
    plan=json.loads(PLAN.read_text())
    torch.set_num_threads(plan['environment']['threads'])
    with (ROOT / f'results/{PREFIX}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight(plan)
        verified={}
        for c,seed,spec in R.specs(plan):
            if R.result_path(spec).exists():
                verified[c,seed,spec.unit]=R.verify(plan,spec)
        summarize(plan,verified)
        state=dict(status='checked' if args.check else 'queued',pid=os.getpid(),created_at=R.now(),plan_sha256=R.sha(PLAN),expected_runs=30,completed_runs=len(verified))
        R.save(STATUS,state)
        if args.check:
            print(f'Checked {len(verified)}/30 completed.',flush=True)
            return
        try:
            with PREDECESSOR.open('a') as predecessor:
                print('Waiting for existing FT/KD batch lock before training.',flush=True)
                fcntl.flock(predecessor,fcntl.LOCK_EX)
                preflight(plan)
                state.update(status='running',started_at=R.now())
                R.save(STATUS,state)
                for seed in plan['model_seeds']:
                    for weight in [1,4]:
                        condition=f'FT_C_w{weight}'
                        group=[spec for c,s,spec in R.specs(plan) if c==condition and s==seed]
                        todo=[spec for spec in group if (condition,seed,spec.unit) not in verified]
                        if not todo:
                            continue
                        spec=todo[0]
                        state.update(model_seed=seed,weight=weight,updated_at=R.now())
                        R.save(STATUS,state)
                        print(f'RUN targets=1/3/13 seed={seed} weight={weight}',flush=True)
                        R.G.run(ROOT,spec.model,targets=spec.targets,units=[s.unit for s in todo],ks=[spec.k],lrs=[spec.lr],max_epochs=10,loss='weighted',weight=weight,select='grad',device='cpu',freeze_bn_stats=False,bn_momentum=0.1,lr_schedule='linear')
                        for spec in group:
                            verified[condition,seed,spec.unit]=R.verify(plan,spec)
                        summarize(plan,verified)
                        state.update(completed_runs=len(verified),updated_at=R.now())
                        R.save(STATUS,state)
                state.update(status='complete',finished_at=R.now())
                R.save(STATUS,state)
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_at=R.now())
            R.save(STATUS,state)
            raise


if __name__=='__main__':
    main()
