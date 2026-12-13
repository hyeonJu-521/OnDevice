"""Final test with original-mask verification after resumed one-epoch training."""
import sys
import json
from pathlib import Path
import evaluate_block345_remaining_e1_test as T
import resume_block345_e1_mps_v2 as F
import verify_block345_selected_masks as V

PREFIX='block345_remaining_e1_verified_final_test'
PLAN=T.E.ROOT.parent/f'predictions/{PREFIX}_v1.json'
T.PREFIX=PREFIX;T.PLAN=PLAN

if __name__=='__main__':
    if '--plan' in sys.argv:
        T.make_plan()
        plan=json.loads(PLAN.read_text());plan['dependencies']=[F.PREFIX]
        for path in [Path(__file__).resolve(),Path(F.__file__).resolve(),Path(V.__file__).resolve()]:
            plan['input_sha256'][str(path.relative_to(T.E.ROOT.parent))]=T.E.R.sha(path)
        T.E.R.save(PLAN,plan)
    else:
        E=T.E
        E.PREFIX=PREFIX;E.PLAN=PLAN;E.STATUS=E.ROOT/f'results/{PREFIX}_status.json'
        E.OUT=E.ROOT/'results'/PREFIX;E.REPORT=E.ROOT/'docs/D_1에폭변경후_최종테스트평가.md'
        E.inventory=T.inventory;E.summarize=T.summarize
        E.main()
