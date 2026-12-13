"""Matched ten-epoch MPS comparison from original parents, preserving CPU history."""
import json
import sys
from pathlib import Path
import run_block345_five_seeds as R
import run_block345_remaining_e1_mps as ADAPTER
import verify_block345_selected_masks as V

ROOT=R.ROOT
ORIGINAL_PLAN=R.PLAN
BASE_PLAN=ROOT.parent/'predictions/block345_uniform_e1_mps_v1.json'
PREFIX='block345_uniform_e10_mps'
PLAN=ROOT.parent/f'predictions/{PREFIX}_v1.json'
ORIGINAL_RUN=R.G.run
ORIGINAL_SUMMARIZE=R.summarize


def specs(plan):
    for e in plan['tasks']:
        values=dict(e['spec']);values['targets']=tuple(values['targets'])
        yield e['condition'],e['model_seed'],R.G.Spec(**values)


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    one=json.loads(BASE_PLAN.read_text());old=json.loads(ORIGINAL_PLAN.read_text())
    inputs=dict(one['input_sha256']);tasks=[];aliases={}
    for c,seed,spec in R.specs_original(old):
        alias=f'{spec.model}_mps_e10';source=ROOT/f'checkpoints/{spec.model}.pt';link=ROOT/f'checkpoints/{alias}.pt'
        if link.exists():assert R.sha(link)==R.sha(source)
        else:link.symlink_to(source.name)
        aliases[alias]=spec.model
        inputs[str(link.relative_to(ROOT.parent))]=R.sha(source)
        values=R.G.asdict(spec);values.update(model=alias,max_epochs=10)
        tasks.append(dict(condition=c,model_seed=seed,parent_model=spec.model,spec=values))
    for p in [Path(__file__).resolve(),Path(V.__file__).resolve(),Path(ADAPTER.__file__).resolve(),BASE_PLAN]:
        inputs[str(p.relative_to(ROOT.parent))]=R.sha(p)
    plan=dict(version=1,created_at=R.now(),scope='Matched 10-epoch counterpart to uniform one-epoch MPS comparison; original parents, no continuation from one-epoch final checkpoints',
        expected_runs=66,tasks=tasks,conditions=old['conditions'],model_seeds=[1,2,3,4,5],units=['block3','block4','block5'],
        k_candidate=6498,lr=.001,batch_size=128,data_seed=0,aliases=aliases,input_sha256=inputs,
        environment=dict(torch=one['environment']['torch'],threads=4,device='mps',selection_device='cpu',batch_rng_device='cpu'),
        protocol='All 66 runs: 10 epochs, 3520 steps, MPS, K=6498, BN momentum .1, weighted CE, SGD, LR .001 to zero, data seed 0',
        comparison='Same source parents and selection/data rules as the one-epoch MPS experiment; historical CPU runs are not pooled and their files are not overwritten',
        test_exposure='Existing one-epoch test results were already observed; this is a user-requested descriptive training-length comparison, not a blind protocol choice',
        eval_split='val')
    R.save(PLAN,plan);print('Locked 66 independent ten-epoch MPS runs; historical CPU results preserved under original model names',flush=True)


def run_mps(*args,**kwargs):
    kwargs['device']='mps'
    return ORIGINAL_RUN(*args,**kwargs)


def summarize(plan,verified):
    prepared={k:{**v,'changed':v['selected_masks']} for k,v in verified.items()}
    ORIGINAL_SUMMARIZE(plan,prepared)


# The original entrypoint remains unchanged and its source hash stays valid.
R.specs_original=R.specs
R.specs=specs
R.PREFIX=PREFIX;R.PLAN=PLAN;R.STATUS=ROOT/f'results/{PREFIX}_status.json'
R.REPORT=ROOT/'docs/D_block345_전체10에폭_MPS_검증결과.md'
R.verify=V.verify;R.summarize=summarize;R.G.run=run_mps
R.G.selection_scores=ADAPTER.selection
ADAPTER.I._batches=ADAPTER.batches

if __name__=='__main__':
    if '--plan' in sys.argv:make_plan()
    elif '--check' in sys.argv:R.main()
    else:
        import torch
        assert torch.backends.mps.is_available(),'MPS requires GPU access'
        R.main()
