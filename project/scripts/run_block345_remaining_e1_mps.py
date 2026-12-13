"""Keep completed results, finish only missing runs with one epoch on MPS."""
import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import run_block345_five_seeds as R
import run_block345_remaining_e5_mps as PREVIOUS
from src import indicators_k as I

ROOT=R.ROOT
PREFIX='block345_remaining_e1_mps'
PLAN=ROOT.parent/f'predictions/{PREFIX}_v1.json'
STATUS=ROOT/f'results/{PREFIX}_status.json'
REPORT=ROOT/'docs/D_남은실험_1에폭_MPS_결과.md'
ORIGINAL_BATCHES=I._batches
ORIGINAL_SELECTION=R.G.selection_scores
SCORES={}


def specs(plan):
    for entry in plan['tasks']:
        values=dict(entry['spec']);values['targets']=tuple(values['targets'])
        yield entry['condition'],entry['model_seed'],R.G.Spec(**values)


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    old=json.loads(PREVIOUS.PLAN.read_text());tasks=[];existing=0;retained={}
    for condition,seed,spec in PREVIOUS.specs(old):
        condition=condition.rsplit("_e",1)[0]
        if R.result_path(spec).exists():
            R.verify(old,spec);existing+=1;retained[str(spec.max_epochs)]=retained.get(str(spec.max_epochs),0)+1
        else:
            values=R.G.asdict(spec);values['max_epochs']=1;spec=R.G.Spec(**values)
        tasks.append(dict(condition=condition+f'_e{spec.max_epochs:g}',model_seed=seed,spec=R.G.asdict(spec)))
    inputs=dict(old['input_sha256'])
    inputs[str(Path(__file__).resolve().relative_to(ROOT.parent))]=R.sha(__file__)
    inputs[str(PREVIOUS.PLAN.relative_to(ROOT.parent))]=R.sha(PREVIOUS.PLAN)
    plan=dict(version=1,created_at=R.now(),scope='User shortened all still-pending work to one epoch on MPS; preserve completed five/ten-epoch records separately',
        expected_runs=66,retained_runs=existing,retained_by_epochs=retained,new_e1_runs=66-existing,tasks=tasks,
        input_sha256=inputs,environment=dict(torch=str(torch.__version__),threads=4,new_training_device='mps',selection_device='cpu',batch_rng_device='cpu'),
        protocol='Same K=6498, target-gradient masks, weighted CE, BN momentum .1, SGD, data seed 0, fixed split; LR .001 to zero over each full 1-epoch run',
        comparison='Do not pool different epochs or devices in one mean or seed-stability estimate',
        eval_split='val',source_commit=old['source_commit'])
    R.save(PLAN,plan);print(f'Locked {existing} retained + {66-existing} new e1 runs',flush=True)


def batches(x,y,c,cfg,steps,seed,batch=128):
    device=x.device
    for xb,yb,cb in ORIGINAL_BATCHES(x.cpu(),y.cpu(),c.cpu(),cfg,steps,seed,batch):
        yield xb.to(device),yb.to(device),cb.to(device)


def fast_target_selection(model,val,targets):
    """Exact original mixed-BN gradients, omitting unused cell backward passes."""
    from src.indicators import make_cells
    from torch.nn import functional as F
    xv,yv,coarse=val;cells=make_cells(np.asarray(coarse));cnt=np.array([len(c) for c in cells])
    groups=list(targets) if targets is not None else list(range(20))
    selected=[h*20+int(g) for h in (0,1) for g in groups]
    cell_of=np.full(len(yv),-1)
    for c,ids in enumerate(cells):cell_of[ids]=c
    used=np.random.default_rng(0).permutation(np.concatenate(cells))
    names=[n for n,p in model.named_parameters()];params=list(model.parameters())
    acc={c:[torch.zeros_like(p) for p in params] for c in selected}
    saved={n:v.detach().clone() for n,v in model.state_dict().items()}
    model.train()
    for mod in model.modules():
        if isinstance(mod,torch.nn.BatchNorm2d):mod.momentum=0.
    for offset in range(0,len(used),125):
        ids=used[offset:offset+125]
        ce=F.cross_entropy(model(xv[ids]),yv[ids],reduction='none');cb=cell_of[ids]
        present=[int(c) for c in np.unique(cb) if int(c) in acc]
        for j,c in enumerate(present):
            w=torch.tensor((cb==c)/cnt[c],dtype=ce.dtype)
            grads=torch.autograd.grad((ce*w).sum(),params,retain_graph=j<len(present)-1)
            for a,g in zip(acc[c],grads):a+=g
    model.load_state_dict(saved);model.eval()
    weights=cnt[selected]/cnt[selected].sum()
    return {name:sum(w*acc[c][i] for w,c in zip(weights,selected)).detach().cpu() for i,name in enumerate(names)}


def selection(model,val,targets,device):
    # CPU selection and RNG preserve the original masks and data sequence.
    model=model.cpu()
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().numpy().tobytes())
    key=(digest.hexdigest(),tuple(targets) if targets is not None else None)
    if key not in SCORES:
        cache=ROOT/'results/selection_cache';cache.mkdir(exist_ok=True)
        cache_key=hashlib.sha256((str(key)+R.sha(__file__)).encode()).hexdigest()
        path=cache/f'{cache_key}.pt';meta=path.with_suffix('.json')
        if meta.exists():
            assert R.sha(path)==json.loads(meta.read_text())['sha256']
            SCORES[key]=torch.load(path,map_location='cpu',weights_only=True)
            print('Reusing verified disk selection cache',flush=True)
        else:
            SCORES[key]=fast_target_selection(model,val,targets)
            temp=path.with_suffix('.tmp');torch.save(SCORES[key],temp);temp.replace(path)
            R.save(meta,dict(sha256=R.sha(path),source_sha256=R.sha(__file__),key=str(key)))
    else:print('Reusing identical parent/target CPU gradient scores',flush=True)
    return SCORES[key]


def summarize(plan,verified):
    rows=[dict(condition=c,model_seed=seed,unit=unit,device=v['record']['device'],epochs=v['record']['spec']['max_epochs'],metrics=v['metrics'],record_path=v['record_path'],artifact_sha256=v['artifacts']) for (c,seed,unit),v in verified.items()]
    groups=[];lines=['# 남은 실험 1에폭·MPS 실행 결과','',f'검증 완료 {len(rows)}/66회. 기존 5·10에폭 결과와 새 1에폭 MPS는 별도 조건입니다.','',
      '| 조건 | 블록 | 완료 시드 | 목표 회복 (%p) | 나머지 변화 (%p) | 전체 변화 (%p) |','| --- | --- | --- | --- | --- | --- |']
    for condition in sorted({r['condition'] for r in rows}):
        for unit in ['block3','block4','block5']:
            group=[r for r in rows if r['condition']==condition and r['unit']==unit]
            if not group:continue
            metrics={k:dict(mean=float(np.mean([r['metrics'][k] for r in group])),std=float(np.std([r['metrics'][k] for r in group],ddof=1)) if len(group)>1 else None) for k in ['target','other','overall']}
            groups.append(dict(condition=condition,unit=unit,seeds=[r['model_seed'] for r in group],metrics=metrics))
            cells=[f'{v["mean"]:+.3f} ± {v["std"]:.3f}' if v['std'] is not None else f'{v["mean"]:+.3f}' for v in metrics.values()]
            lines.append(f'| {condition} | {unit} | {",".join(str(r["model_seed"]) for r in group)} | '+' | '.join(cells)+' |')
    # Paired comparisons are only legitimate at matching epochs and devices.
    pairs=[]
    for seed in range(1,6):
        for family in ['FT_A','KD_A','KD_B']:
            for unit in ['block3','block4','block5']:
                for epoch in [1,5,10]:
                    a=verified.get((f'{family}_w1_e{epoch}',seed,unit));b=verified.get((f'{family}_w4_e{epoch}',seed,unit))
                    if a is None or b is None:continue
                    assert a['record']['device']==b['record']['device']
                    assert a['record']['selected_energy']==b['record']['selected_energy']
                    assert all(torch.equal(a['changed'][n],b['changed'][n]) for n in a['changed'])
                    pairs.append(dict(family=family,model_seed=seed,unit=unit,epochs=epoch,weight4_minus_weight1_pp={k:b['metrics'][k]-a['metrics'][k] for k in a['metrics']}))
    R.save(ROOT/f'results/{PREFIX}_summary.json',dict(plan_sha256=R.sha(PLAN),expected_runs=66,completed_runs=len(rows),eval_split='val',runs=rows,aggregate=groups,pairs=pairs,updated_at=R.now()))
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',action='store_true');parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if args.plan:make_plan();return
    plan=json.loads(PLAN.read_text());torch.set_num_threads(4)
    for name,digest in plan['input_sha256'].items():assert R.sha(ROOT.parent/name)==digest,name
    if args.check:
        print(f"Checked locked inputs; {plan['new_e1_runs']} pending one-epoch runs; no training",flush=True);return
    assert torch.backends.mps.is_available(),'MPS requires GPU access outside the restricted sandbox'
    I._batches=batches;R.G.selection_scores=selection
    with (ROOT/f'results/{R.PREFIX}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verified={}
        for c,seed,spec in specs(plan):
            if R.result_path(spec).exists():verified[c,seed,spec.unit]=R.verify(plan,spec)
        summarize(plan,verified)
        state=dict(status='running',pid=os.getpid(),plan_sha256=R.sha(PLAN),expected_runs=66,completed_runs=len(verified),started_at=R.now(),device='mps',new_epochs=1)
        R.save(STATUS,state)
        try:
            for seed in range(1,6):
                for condition in dict.fromkeys(c for c,s,spec in specs(plan) if s==seed):
                    group=[spec for c,s,spec in specs(plan) if c==condition and s==seed]
                    todo=[spec for spec in group if (condition,seed,spec.unit) not in verified]
                    if not todo:continue
                    spec=todo[0];assert spec.max_epochs==1
                    state.update(condition=condition,model_seed=seed,updated_at=R.now());R.save(STATUS,state)
                    print(f'RUN {condition} seed={seed} MPS units={[s.unit for s in todo]}',flush=True)
                    start=time.perf_counter()
                    R.G.run(ROOT,spec.model,targets=spec.targets,units=[s.unit for s in todo],ks=[spec.k],lrs=[spec.lr],max_epochs=1,loss='weighted',weight=spec.weight,select='grad',device='mps',freeze_bn_stats=False,bn_momentum=.1,lr_schedule='linear')
                    torch.mps.synchronize()
                    for spec in todo:
                        path=R.result_path(spec);rec=json.loads(path.read_text());rec.update(execution_plan=str(PLAN.relative_to(ROOT.parent)),execution_plan_sha256=R.sha(PLAN),selection_device='cpu',batch_rng_device='cpu')
                        R.save(path,rec);verified[condition,seed,spec.unit]=R.verify(plan,spec)
                    summarize(plan,verified);state.update(completed_runs=len(verified),updated_at=R.now());R.save(STATUS,state)
                    print(f'Group wall seconds {time.perf_counter()-start:.1f}',flush=True)
            state.update(status='complete',finished_at=R.now());R.save(STATUS,state)
        except BaseException as error:
            state.update(status='failed',error=repr(error),updated_at=R.now());R.save(STATUS,state);raise


if __name__=='__main__':main()
