import json
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_block345_remaining_e1_mps as M
import evaluate_block345_remaining_e1_test as E
from src.model import ResNet18
from src.update_mask import make_masks

class RemainingOneEpochChecks(unittest.TestCase):
    def test_selected_gradients_and_masks_are_exactly_unchanged(self):
        torch.set_num_threads(2);torch.manual_seed(0)
        model=ResNet18(1);x=torch.randn(80,3,32,32);y=torch.arange(80)%100;c=np.arange(80)%20
        a=M.ORIGINAL_SELECTION(model,(x,y,c),[15,8,12],torch.device('cpu'))
        b=M.fast_target_selection(model,(x,y,c),[15,8,12])
        self.assertTrue(all(torch.equal(a[n],b[n]) for n in a))
        for unit in ['block3','block4','block5']:
            ma=make_masks(model,unit,1,scores=a);mb=make_masks(model,unit,1,scores=b)
            self.assertTrue(all(torch.equal(ma[n],mb[n]) for n in ma))

    def test_new_epoch_inventory_retains_existing_checkpoints(self):
        p=json.loads(M.PLAN.read_text());rows=list(M.specs(p))
        self.assertEqual(len(rows),66)
        self.assertEqual(sum(s.max_epochs==1 for c,seed,s in rows),28)
        self.assertEqual(sum(s.max_epochs==5 for c,seed,s in rows),1)
        self.assertEqual(sum(s.max_epochs==10 for c,seed,s in rows),37)
        self.assertTrue(all(s.lr_schedule=='linear' and not s.freeze_bn_stats and s.k==6498 for c,seed,s in rows))
        test_rows=E.inventory()
        self.assertEqual(len(test_rows),72)
        self.assertEqual(len({(r['spec'].model,r['spec'].run_id) for r in test_rows}),72)
        self.assertFalse(any(r['spec'].targets==(1,3,13) for r in test_rows))

if __name__=='__main__':unittest.main()
