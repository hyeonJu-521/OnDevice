"""Resume the same one-epoch inventory with explicit original-mask verification."""
import json
import sys
from pathlib import Path
import run_block345_remaining_e1_mps as M
import verify_block345_selected_masks as V

BASE_PLAN=M.PLAN
PREFIX='block345_remaining_e1_mps_v2'
PLAN=M.ROOT.parent/f'predictions/{PREFIX}_v1.json'
M.PREFIX=PREFIX;M.PLAN=PLAN;M.STATUS=M.ROOT/f'results/{PREFIX}_status.json'
M.R.verify=V.verify
ORIGINAL_SUMMARIZE=M.summarize


def summarize(plan,verified):
    # Compare selected masks, not the subset whose float values changed.
    prepared={key:{**v,'changed':v['selected_masks']} for key,v in verified.items()}
    return ORIGINAL_SUMMARIZE(plan,prepared)


M.summarize=summarize


def make_plan():
    if PLAN.exists():raise FileExistsError(PLAN)
    plan=json.loads(BASE_PLAN.read_text());plan.update(version=2,created_at=M.R.now(),
        verification='Exactly K selected entries; no outside-mask change; selected float32 entries may remain unchanged after rounding. Compare original selected masks between loss weights.')
    for path in [Path(__file__).resolve(),Path(V.__file__).resolve(),BASE_PLAN]:
        plan['input_sha256'][str(path.relative_to(M.ROOT.parent))]=M.R.sha(path)
    M.R.save(PLAN,plan)
    print('Locked verifier repair; training specs and saved results unchanged',flush=True)


if __name__=='__main__':
    if '--plan' in sys.argv:make_plan()
    else:M.main()
