"""Final held-out evaluation after the remaining locked recovery training batch completes.

No training, gradient selection, optimizer, or test-driven setting selection occurs here.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import argparse
import csv
import fcntl
import hashlib
import json
import pickle
import platform
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import run_block345_five_seeds as R
import run_block345_uniform_e10 as U
import shutil

ROOT = R.ROOT
PREFIX = 'block345_uniform_e10_final_test'
PLAN = ROOT.parent / f'predictions/{PREFIX}_v2.json'
STATUS = ROOT / f'results/{PREFIX}_status.json'
OUT = ROOT / 'results' / PREFIX
REPORT = ROOT / 'docs/D_block345_전체10에폭_MPS_테스트평가.md'
DEPENDENCIES = [U.PREFIX]
ARCHIVE = ROOT / 'data/cifar-100-python.tar.gz'
ARCHIVE_MD5 = 'eb9058c3a382ffc7106e4002c42a8d85'
TEST_MD5 = 'f0ef6b0ae62326f3e7ffdfab6717acfc'


def inventory():
    plan=json.loads(U.PLAN.read_text())
    entries=[dict(condition=c,seed=seed,spec=spec,training_plan=U.PLAN) for c,seed,spec in U.specs(plan)]
    assert len(entries)==66 and all(e['spec'].max_epochs==10 for e in entries)
    assert len({(e['spec'].model,e['spec'].run_id) for e in entries})==66
    return entries


def make_plan():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()==ARCHIVE_MD5
    files = [Path(__file__),ROOT/'scripts/run_block345_five_seeds.py',
             R.PLAN,
             ROOT/'configs/reference.json',ROOT/'splits/split_v1.npz',ROOT/'splits/coarse_map.json']
    files += list((ROOT/'src').glob('*.py'))
    files += [U.PLAN,Path(U.__file__).resolve()]
    locked_inputs=dict(json.loads(U.PLAN.read_text())['input_sha256'])
    locked_inputs.update({str(p.relative_to(ROOT.parent)):R.sha(p) for p in files})
    plan=dict(version=2,created_at=R.now(),scope='Final test of all 66 primary models at exactly ten epochs; no longer-epoch or historical runs; no tuning',
              dependencies=DEPENDENCIES,expected_recovery_models=66,expected_parent_models=8,
              expected_test_images=10000,expected_target_images=1500,
              checkpoint_selection='Last completed checkpoint of each already-locked training spec; no selection on test scores',
              legacy_protocols='Excluded: all five/ten-epoch and BN-fixed historical runs',
              dataset=dict(archive=str(ARCHIVE.relative_to(ROOT)),archive_md5=ARCHIVE_MD5,archive_sha256=R.sha(ARCHIVE),
                           member='cifar-100-python/test',test_md5=TEST_MD5,
                           source='https://data.brainchip.com/dataset-mirror/cifar100/cifar-100-python.tar.gz'),
              batch_size=256,environment=dict(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),threads=4,device='cpu'),
              source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              input_sha256=locked_inputs,
              evaluation='Overall/target/other/per-superclass accuracy and paired parent-relative recovery; sample SD across model seeds; no new success thresholds')
    R.save(PLAN,plan)
    print(f'Locked evaluation plan: {PLAN}; {len(inventory())} recovery models + 8 parents',flush=True)


def check_inputs(plan):
    for path,digest in plan['input_sha256'].items():
        assert R.sha(ROOT.parent/path)==digest, path
    assert str(torch.__version__)==plan['environment']['torch']
    assert len(inventory())==66
    print('Locked evaluation inputs verified. Test data not opened.',flush=True)


def dependencies_ready(plan):
    for name in plan['dependencies']:
        path=ROOT/f'results/{name}_status.json'
        if not path.exists():
            return False
        d=json.loads(path.read_text())
        if d.get('status')!='complete':
            return False
        assert d['completed_runs']==d['expected_runs']
        plan_path=ROOT.parent/f'predictions/{name}_v1.json'
        assert d['plan_sha256']==R.sha(plan_path)
    return True


def freeze_inventory():
    entries=inventory()
    for e in entries:
        plan=json.loads(e['training_plan'].read_text())
        verified=R.verify(plan,e['spec'])
        rec=verified['record']
        e['checkpoint']=ROOT/'checkpoints'/Path(rec['checkpoint_path']).name
        e['checkpoint_sha256']=rec['checkpoint_sha256']
        e['record_sha256']=R.sha(R.result_path(e['spec']))
    parents={e['spec'].model:ROOT/f'checkpoints/{e["spec"].model}.pt' for e in entries}
    assert len(parents)==8
    for name,path in parents.items():
        expected=json.loads(R.PLAN.read_text())['input_sha256'][f'project/checkpoints/{name}.pt']
        assert R.sha(path)==expected
    manifest=dict(created_at=R.now(),models=[dict(condition=e['condition'],model_seed=e['seed'],
        spec=R.G.asdict(e['spec']),checkpoint_path=str(e['checkpoint'].relative_to(ROOT)),
        checkpoint_sha256=e['checkpoint_sha256'],record_sha256=e['record_sha256']) for e in entries],
        parents={name:dict(path=str(path.relative_to(ROOT)),sha256=R.sha(path)) for name,path in parents.items()})
    manifest=json.loads(json.dumps(manifest))
    path=OUT/'frozen_checkpoint_manifest.json'
    if path.exists():
        saved=json.loads(path.read_text())
        assert saved['models']==manifest['models'] and saved['parents']==manifest['parents']
    else:
        R.save(path,manifest)
    return entries,parents


def load_test(plan):
    # Invoked only after completion gates and the 66-checkpoint audit above.
    assert dependencies_ready(plan), 'All training must finish before reading test data'
    assert R.sha(ARCHIVE)==plan['dataset']['archive_sha256']
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()==plan['dataset']['archive_md5']
    with tarfile.open(ARCHIVE,'r:gz') as archive:
        handle=archive.extractfile(plan['dataset']['member'])
        assert handle is not None
        content=handle.read()
    assert hashlib.md5(content).hexdigest()==plan['dataset']['test_md5']
    raw=pickle.loads(content,encoding='bytes')
    images=np.asarray(raw[b'data'])
    labels=np.asarray(raw[b'fine_labels'],dtype=np.int64)
    coarse=np.asarray(raw[b'coarse_labels'],dtype=np.int64)
    assert images.shape==(10000,3072) and labels.shape==coarse.shape==(10000,)
    assert np.all(np.bincount(labels,minlength=100)==100)
    assert np.all(np.bincount(coarse,minlength=20)==500)
    mapping=json.loads((ROOT/'splits/coarse_map.json').read_text())
    assert np.array_equal(coarse,np.array([mapping[str(i)] for i in labels]))
    cfg=json.loads((ROOT/'configs/reference.json').read_text())
    x=torch.from_numpy(images.reshape(-1,3,32,32)).float()/255
    x=(x-torch.tensor(cfg['mean']).view(1,3,1,1))/torch.tensor(cfg['std']).view(1,3,1,1)
    return x,labels,coarse,hashlib.sha256(content).hexdigest()


def infer(model,x,batch_size):
    model.eval()
    before={name:t.clone() for name,t in model.state_dict().items()}
    with torch.inference_mode():
        scores=torch.cat([model(x[i:i+batch_size]).cpu() for i in range(0,len(x),batch_size)]).float().numpy()
    assert scores.shape==(len(x),100) and np.isfinite(scores).all()
    assert all(torch.equal(t,before[name]) for name,t in model.state_dict().items())
    return scores


def evaluate_checkpoint(path,plan,x,labels,coarse,test_sha):
    digest=R.sha(path)
    output=OUT/f'{path.stem}.npz'
    record_path=OUT/f'{path.stem}.json'
    identity=dict(plan_sha256=R.sha(PLAN),checkpoint_sha256=digest,test_sha256=test_sha,eval_split='test')
    if not record_path.exists():
        prior=ROOT/'results/block345_uniform_e1_final_test'
        prior_name=path.stem.replace('_mps_e10','')
        prior_meta=prior/f'{prior_name}.json';prior_npz=prior/f'{prior_name}.npz'
        prior_status=ROOT/'results/block345_uniform_e1_final_test_status.json'
        if prior_meta.exists() and prior_status.exists() and json.loads(prior_status.read_text())['status']=='complete':
            cached=json.loads(prior_meta.read_text())
            if cached['checkpoint_sha256']==digest and cached['test_sha256']==test_sha and cached['eval_split']=='test':
                prior_plan=json.loads((ROOT.parent/'predictions/block345_uniform_e1_final_test_v2.json').read_text())
                assert prior_plan['input_sha256']['project/configs/reference.json']==plan['input_sha256']['project/configs/reference.json']
                assert R.sha(prior_npz)==cached['npz_sha256']
                with np.load(prior_npz) as z:
                    assert np.array_equal(z['labels'],labels) and np.array_equal(z['coarse'],coarse)
                    assert z['logits'].shape==(10000,100) and np.isfinite(z['logits']).all()
                shutil.copyfile(prior_npz,output)
                R.save(record_path,dict(**identity,checkpoint_path=str(path.relative_to(ROOT)),npz_sha256=R.sha(output),created_at=R.now(),n_images=10000,reused_from=str(prior_meta.relative_to(ROOT))))
    if record_path.exists():
        rec=json.loads(record_path.read_text())
        assert all(rec[k]==v for k,v in identity.items())
        assert R.sha(output)==rec['npz_sha256']
        with np.load(output) as z:
            assert np.array_equal(z['labels'],labels) and np.array_equal(z['coarse'],coarse)
            scores=z['logits'].copy()
            assert scores.shape==(10000,100) and np.isfinite(scores).all()
    else:
        model=R.G.load_model(path,'cpu')
        scores=infer(model,x,plan['batch_size'])
        assert R.sha(path)==digest, 'Checkpoint changed during inference'
        del model
        temp=output.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f,logits=scores,labels=labels,coarse=coarse,indices=np.arange(len(labels)))
        temp.replace(output)
        rec=dict(**identity,checkpoint_path=str(path.relative_to(ROOT)),npz_sha256=R.sha(output),created_at=R.now(),n_images=10000)
        R.save(record_path,rec)
    return scores.argmax(1)==labels


def metrics(correct,parent,coarse,targets):
    mask=np.isin(coarse,targets)
    assert int(mask.sum())==1500
    return dict(target_accuracy=float(correct[mask].mean()*100),
                other_accuracy=float(correct[~mask].mean()*100),
                overall_accuracy=float(correct.mean()*100),
                recovery=float((correct[mask].mean()-parent[mask].mean())*100),
                other_change=float((correct[~mask].mean()-parent[~mask].mean())*100),
                overall_change=float((correct.mean()-parent.mean())*100),
                per_superclass=[float(correct[coarse==g].mean()*100) for g in range(20)])


def summarize(rows,parent_rows):
    aggregate=[]
    lines=['# block3·4·5 전체 10에폭 MPS 실험의 최종 테스트셋 평가','',
           f'회복 모델 {len(rows)}/66개 평가 완료. 전체 10,000장, 목표 3범주 1,500장. 출발 모델 8개 결과를 재사용해 회복량을 계산합니다.','',
           '학습·K 선택·가중치·BN·LR은 변경하지 않았습니다. 테스트셋 결과로 설정이나 모델을 다시 선택하지 않습니다. 모든 회복 모델은 10에폭·3,520스텝·MPS 조건이며, 과거 CPU·1/5에폭·BN 고정 실험은 포함하지 않습니다. ±는 모델 시드 간 표본 표준편차(ddof=1)입니다.','',
           '| 조건 | 블록 | 시드 수 | 목표 정확도 (%) | 회복 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for condition in sorted({r['condition'] for r in rows}):
        for unit in ['block3','block4','block5']:
            group=[r for r in rows if r['condition']==condition and r['unit']==unit]
            if not group: continue
            stats={key:dict(mean=float(np.mean([r['metrics'][key] for r in group])),std=float(np.std([r['metrics'][key] for r in group],ddof=1)) if len(group)>1 else None) for key in ['target_accuracy','recovery','other_change','overall_change']}
            aggregate.append(dict(condition=condition,unit=unit,seeds=[r['model_seed'] for r in group],metrics=stats))
            cells=[f'{v["mean"]:.3f} ± {v["std"]:.3f}' if v['std'] is not None else f'{v["mean"]:.3f}' for v in stats.values()]
            lines.append(f'| {condition} | {unit} | {len(group)} | '+' | '.join(cells)+' |')
    pairs=[]
    for family in ['FT_A','KD_A','KD_B']:
        for unit in ['block3','block4','block5']:
            for seed in range(1,6):
                pair={r['weight']:r for r in rows if r['condition'].startswith(family+'_w') and r['condition'] in [family+'_w1',family+'_w4'] and r['unit']==unit and r['model_seed']==seed}
                if set(pair)!={1,4}: continue
                pairs.append(dict(family=family,unit=unit,model_seed=seed,weight4_minus_weight1_pp={key:pair[4]['metrics'][key]-pair[1]['metrics'][key] for key in ['target_accuracy','other_accuracy','overall_accuracy']}))
    paired_aggregate=[]
    for family in ['FT_A','KD_A','KD_B']:
        for unit in ['block3','block4','block5']:
            group=[r for r in pairs if r['family']==family and r['unit']==unit]
            if group:
                paired_aggregate.append(dict(family=family,unit=unit,seeds=[r['model_seed'] for r in group],metrics={key:dict(mean=float(np.mean([r['weight4_minus_weight1_pp'][key] for r in group])),std=float(np.std([r['weight4_minus_weight1_pp'][key] for r in group],ddof=1)) if len(group)>1 else None) for key in ['target_accuracy','other_accuracy','overall_accuracy']}))
    lines += ['', '## 시드별 상세 결과','', '| 조건 | 시드 | 블록 | 목표 정확도 (%) | 회복 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        m=r['metrics']
        lines.append(f'| {r["condition"]} | {r["model_seed"]} | {r["unit"]} | {m["target_accuracy"]:.3f} | {m["recovery"]:+.3f} | {m["other_change"]:+.3f} | {m["overall_change"]:+.3f} |')
    R.save(OUT/'summary.json',dict(plan_sha256=R.sha(PLAN),eval_split='test',updated_at=R.now(),completed_recovery_models=len(rows),expected_recovery_models=66,parents=parent_rows,runs=rows,aggregate=aggregate,pairs=pairs,paired_aggregate=paired_aggregate,std_ddof=1))
    REPORT.write_text('\n'.join(lines)+'\n')
    with (OUT/'runs.csv').open('w',newline='') as f:
        fields=['condition','model_seed','unit','weight','targets','checkpoint_sha256','target_accuracy','recovery','other_accuracy','other_change','overall_accuracy','overall_change']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            writer.writerow({k:r.get(k,r['metrics'].get(k)) for k in fields})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--check',action='store_true',help='Check locked inputs without reading any test images')
    args=parser.parse_args()
    if args.plan:
        make_plan();return
    plan=json.loads(PLAN.read_text())
    torch.set_num_threads(plan['environment']['threads'])
    check_inputs(plan)
    if args.check:
        print('Dependencies complete:',dependencies_ready(plan),'; test images not read.');return
    OUT.mkdir(exist_ok=True)
    with (ROOT/f'results/{PREFIX}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=dict(status='queued',pid=os.getpid(),created_at=R.now(),plan_sha256=R.sha(PLAN),expected_recovery_models=66,expected_parent_models=8,completed_recovery_models=0,completed_parent_models=0)
        R.save(STATUS,state)
        try:
            print('Waiting for remaining FT/KD training batch; target 1/3/13 excluded; no test data loaded.',flush=True)
            while not dependencies_ready(plan):
                time.sleep(60)
            # Wait for the uniform one-epoch training batch.
            with (ROOT/f'results/{R.PREFIX}.lock').open('a') as r_lock:
                fcntl.flock(r_lock,fcntl.LOCK_EX)
                assert dependencies_ready(plan)
                check_inputs(plan)
                entries,parents=freeze_inventory()
                state.update(status='evaluating',started_at=R.now(),manifest_sha256=R.sha(OUT/'frozen_checkpoint_manifest.json'))
                R.save(STATUS,state)
                x,labels,coarse,test_sha=load_test(plan)
                state.update(test_sha256=test_sha);R.save(STATUS,state)
                parent_correct={};parent_rows=[];rows=[]
                for name,path in sorted(parents.items()):
                    correct=evaluate_checkpoint(path,plan,x,labels,coarse,test_sha)
                    parent_correct[name]=correct
                    parent_rows.append(dict(model=name,checkpoint_sha256=R.sha(path),overall_accuracy=float(correct.mean()*100),per_superclass=[float(correct[coarse==g].mean()*100) for g in range(20)]))
                    state.update(completed_parent_models=len(parent_correct),updated_at=R.now());R.save(STATUS,state)
                    print(f'PARENT {name} ({len(parent_correct)}/8)',flush=True)
                for e in entries:
                    spec=e['spec'];correct=evaluate_checkpoint(e['checkpoint'],plan,x,labels,coarse,test_sha)
                    rows.append(dict(condition=e['condition'],model_seed=e['seed'],unit=spec.unit,weight=spec.weight,targets=list(spec.targets),checkpoint_sha256=e['checkpoint_sha256'],metrics=metrics(correct,parent_correct[spec.model],coarse,spec.targets)))
                    summarize(rows,parent_rows)
                    state.update(completed_recovery_models=len(rows),updated_at=R.now());R.save(STATUS,state)
                    print(f'TEST {len(rows)}/66 {spec.model} {spec.run_id}',flush=True)
                state.update(status='complete',finished_at=R.now());R.save(STATUS,state)
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_at=R.now());R.save(STATUS,state)
            raise


if __name__=='__main__':
    main()
