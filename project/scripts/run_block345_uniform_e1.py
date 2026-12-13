"""All 66 primary comparisons use exactly one epoch on MPS."""
import json
import sys
from pathlib import Path
import resume_block345_e1_mps_v2 as F
import verify_block345_selected_masks as V

M=F.M
BASE_PLAN=F.PLAN
PREFIX='block345_uniform_e1_mps'
PLAN=M.ROOT.parent/f'predictions/{PREFIX}_v1.json'
M.PREFIX=PREFIX;M.PLAN=PLAN;M.STATUS=M.ROOT/f'results/{PREFIX}_status.json'
M.REPORT=M.ROOT/'docs/D_block345_전체1에폭_검증결과.md'


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    plan=json.loads(BASE_PLAN.read_text());original=json.loads(M.R.PLAN.read_text())
    tasks=[];reused=0
    for condition,seed,spec in M.R.specs(original):
        values=M.R.G.asdict(spec);values['max_epochs']=1;spec=M.R.G.Spec(**values)
        tasks.append(dict(condition=condition+'_e1',model_seed=seed,spec=M.R.G.asdict(spec)))
        if M.R.result_path(spec).exists():V.verify(plan,spec);reused+=1
    plan.update(version=1,created_at=M.R.now(),scope='User requested ALL 66 primary comparisons to use one epoch, then test; old longer-epoch results are excluded from this comparison',
                tasks=tasks,expected_runs=66,retained_runs=reused,new_e1_runs=66-reused,
                retained_by_epochs={'1':reused},comparison='All comparisons: one epoch, 352 steps, MPS, same K, BN, LR schedule, data seed and fixed split',
                test_exposure='Earlier mixed-epoch test evaluation was completed before this user-requested protocol unification; no test-driven setting search is performed',
                primary_groups='FT target 15/8/12 seeds 1-5; KD targets 15/8/12 and 0/15/16 separately seeds 1-3; each weight 1/4 and block 3/4/5')
    for path in [Path(__file__).resolve(),BASE_PLAN]:
        plan['input_sha256'][str(path.relative_to(M.ROOT.parent))]=M.R.sha(path)
    M.R.save(PLAN,plan)
    print(f'Locked uniform one-epoch comparison: {reused} reused, {66-reused} new; no mixed epochs',flush=True)


if __name__=='__main__':
    if '--plan' in sys.argv:make_plan()
    else:M.main()
