"""Evaluate the frozen retained-results/new-e1 inventory after remaining training."""
import json
from pathlib import Path
import sys
import evaluate_block345_test_excluding1313 as E
import run_block345_remaining_e1_mps as M

BASE_PLAN=E.PLAN
ORIGINAL_INVENTORY=E.inventory
PREFIX='block345_remaining_e1_final_test'
PLAN=E.ROOT.parent/f'predictions/{PREFIX}_v1.json'


def inventory():
    train_plan=json.loads(M.PLAN.read_text())
    rows=[dict(condition=c,seed=seed,spec=spec,training_plan=M.PLAN) for c,seed,spec in M.specs(train_plan)]
    rows.extend(e for e in ORIGINAL_INVENTORY() if e['spec'].freeze_bn_stats)
    assert len(rows)==72
    assert len({(e['spec'].model,e['spec'].run_id) for e in rows})==72
    return rows


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    plan=json.loads(BASE_PLAN.read_text());plan.update(created_at=E.R.now(),
        scope='Final test of preserved completed five/ten-epoch results and newly requested one-epoch results, plus six historical runs. Group epochs/devices separately; no test-driven tuning.',
        dependencies=[M.PREFIX],checkpoint_selection='Exact locked mixed-epoch inventory, last checkpoint of each independent run')
    for p in [Path(__file__).resolve(),M.PLAN,Path(M.__file__).resolve(),BASE_PLAN]:
        plan['input_sha256'][str(p.relative_to(E.ROOT.parent))]=E.R.sha(p)
    E.R.save(PLAN,plan)
    print('Locked final test: 72 recovery checkpoints + 8 parents; epochs/devices separated',flush=True)


if __name__=='__main__':
    if '--plan' in sys.argv:
        make_plan()
    else:
        E.PREFIX=PREFIX;E.PLAN=PLAN;E.STATUS=E.ROOT/f'results/{PREFIX}_status.json'
        E.OUT=E.ROOT/'results'/PREFIX
        E.REPORT=E.ROOT/'docs/D_1에폭변경후_최종테스트평가.md'
        E.inventory=inventory
        E.main()
