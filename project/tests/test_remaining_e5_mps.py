import json
import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_block345_remaining_e5_mps as M
import evaluate_block345_mixed_epochs_test as E

class RemainingFiveEpochChecks(unittest.TestCase):
    def test_retained_results_and_pending_specs_are_separate(self):
        plan=json.loads(M.PLAN.read_text());rows=list(M.specs(plan))
        self.assertEqual(len(rows),66)
        self.assertEqual(sum(s.max_epochs==10 for c,seed,s in rows),37)
        self.assertEqual(sum(s.max_epochs==5 for c,seed,s in rows),29)
        self.assertTrue(all(s.lr_schedule=='linear' and not s.freeze_bn_stats and s.k==6498 for c,seed,s in rows))
        self.assertTrue(all(s.targets in [(15,8,12),(0,15,16)] for c,seed,s in rows))

    def test_batch_adapter_preserves_original_rng_and_augmentation(self):
        g=torch.Generator().manual_seed(12)
        x=torch.randint(0,256,(32,3,32,32),generator=g,dtype=torch.uint8)
        y=torch.arange(32)%100;c=torch.arange(32)%20
        cfg={'mean':[.5,.5,.5],'std':[.2,.2,.2]}
        expected=list(M.ORIGINAL_BATCHES(x,y,c,cfg,3,0,8))
        actual=list(M.batches(x,y,c,cfg,3,0,8))
        for a,b in zip(actual,expected):
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))

    def test_test_inventory_uses_exact_epoch_and_checkpoint_names(self):
        rows=E.inventory()
        self.assertEqual(len(rows),72)
        self.assertEqual(len({(r['spec'].model,r['spec'].run_id) for r in rows}),72)
        self.assertEqual(len({r['spec'].model for r in rows}),8)
        self.assertEqual(sum(r['spec'].max_epochs==5 and not r['spec'].freeze_bn_stats for r in rows),29)
        self.assertFalse(any(r['spec'].targets==(1,3,13) for r in rows))

if __name__=='__main__':unittest.main()
