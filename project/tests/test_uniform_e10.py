import json
import sys
import unittest
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_block345_uniform_e10 as U
import evaluate_block345_uniform_e10_test as E

class UniformTenEpochChecks(unittest.TestCase):
    def test_all_66_runs_are_independent_mps_ten_epoch_specs(self):
        plan=json.loads(U.PLAN.read_text());rows=list(U.specs(plan))
        self.assertEqual(len(rows),66)
        self.assertEqual(dict(Counter(c.rsplit('_w',1)[0] for c,seed,s in rows)),{'FT_A':30,'KD_A':18,'KD_B':18})
        self.assertEqual(len(plan['aliases']),8)
        for c,seed,spec in rows:
            self.assertEqual(spec.max_epochs,10)
            self.assertEqual(spec.k,6498)
            self.assertEqual(spec.lr_schedule,'linear')
            self.assertFalse(spec.freeze_bn_stats)
            self.assertTrue(spec.model.endswith('_mps_e10'))
            canonical=plan['aliases'][spec.model]
            self.assertEqual(U.R.sha(U.ROOT/f'checkpoints/{spec.model}.pt'),U.R.sha(U.ROOT/f'checkpoints/{canonical}.pt'))
            self.assertEqual(U.R.G.eval_steps(352,10)[3520],10)

    def test_test_inventory_and_dependency_match_ten_epoch_training(self):
        rows=E.inventory();self.assertEqual(len(rows),66)
        self.assertTrue(all(r['spec'].max_epochs==10 for r in rows))
        self.assertEqual(E.DEPENDENCIES,[U.PREFIX])
        self.assertEqual(len({r['spec'].model for r in rows}),8)
        plan=json.loads(E.PLAN.read_text());self.assertEqual(plan['expected_recovery_models'],66)
        self.assertEqual(plan['input_sha256']['project/configs/reference.json'],U.R.sha(U.ROOT/'configs/reference.json'))

if __name__=='__main__':unittest.main()
