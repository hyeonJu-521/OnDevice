"""Evaluate the frozen retained-results/new-e1 inventory after remaining training."""
import json
from pathlib import Path
import sys
import re
import numpy as np
import evaluate_block345_test_excluding1313 as E
import run_block345_remaining_e1_mps as M

BASE_PLAN=E.PLAN
ORIGINAL_INVENTORY=E.inventory
ORIGINAL_SUMMARIZE=E.summarize
PREFIX='block345_remaining_e1_final_test'
PLAN=E.ROOT.parent/f'predictions/{PREFIX}_v2.json'


def inventory():
    train_plan=json.loads(M.PLAN.read_text())
    rows=[dict(condition=c,seed=seed,spec=spec,training_plan=M.PLAN) for c,seed,spec in M.specs(train_plan)]
    rows.extend(e for e in ORIGINAL_INVENTORY() if e['spec'].freeze_bn_stats)
    assert len(rows)==72
    assert len({(e['spec'].model,e['spec'].run_id) for e in rows})==72
    return rows


def summarize(rows,parents):
    ORIGINAL_SUMMARIZE(rows,parents)
    indexed={}
    for row in rows:
        match=re.fullmatch(r'(FT_A|KD_A|KD_B)_w([14])_e([0-9]+)',row['condition'])
        if match:
            family,weight,epoch=match.groups()
            indexed.setdefault((family,int(epoch),row['model_seed'],row['unit']),{})[int(weight)]=row
    pairs=[]
    for (family,epoch,seed,unit),entries in indexed.items():
        if set(entries)!={1,4}:continue
        a,b=entries[1],entries[4]
        pairs.append(dict(family=family,epochs=epoch,model_seed=seed,unit=unit,weight4_minus_weight1_pp={k:b['metrics'][k]-a['metrics'][k] for k in ['target_accuracy','other_accuracy','overall_accuracy']}))
    aggregates=[]
    for family,epoch,unit in sorted({(p['family'],p['epochs'],p['unit']) for p in pairs}):
        group=[p for p in pairs if (p['family'],p['epochs'],p['unit'])==(family,epoch,unit)]
        aggregates.append(dict(family=family,epochs=epoch,unit=unit,seeds=[p['model_seed'] for p in group],metrics={k:dict(mean=float(np.mean([p['weight4_minus_weight1_pp'][k] for p in group])),std=float(np.std([p['weight4_minus_weight1_pp'][k] for p in group],ddof=1)) if len(group)>1 else None) for k in ['target_accuracy','other_accuracy','overall_accuracy']}))
    path=E.OUT/'summary.json';summary=json.loads(path.read_text());summary.update(pairs=pairs,paired_aggregate=aggregates);E.R.save(path,summary)
    lines=['','## 동일 에폭 4배−1배 테스트 대응 차이','','| 묶음 | 에폭 | 블록 | 완료 시드 | 목표 (%p) | 나머지 (%p) | 전체 (%p) |','| --- | --- | --- | --- | --- | --- | --- |']
    for row in aggregates:
        cells=[f'{v["mean"]:+.3f} ± {v["std"]:.3f}' if v['std'] is not None else f'{v["mean"]:+.3f}' for v in row['metrics'].values()]
        lines.append(f'| {row["family"]} | {row["epochs"]} | {row["unit"]} | {row["seeds"]} | '+' | '.join(cells)+' |')
    with E.REPORT.open('a') as output:output.write('\n'.join(lines)+'\n')


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    plan=json.loads(BASE_PLAN.read_text());plan.update(version=2,created_at=E.R.now(),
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
        E.inventory=inventory;E.summarize=summarize
        E.main()
