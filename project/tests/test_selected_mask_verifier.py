import sys
import unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify_block345_selected_masks import validate_selected_changes

class SelectedMaskChecks(unittest.TestCase):
    def test_selected_value_may_remain_unchanged(self):
        validate_selected_changes({'w':torch.tensor([True,False,False])},{'w':torch.tensor([True,True,False])},2)

    def test_any_outside_mask_change_is_rejected(self):
        with self.assertRaisesRegex(AssertionError,'Outside selected mask'):
            validate_selected_changes({'w':torch.tensor([False,False,True])},{'w':torch.tensor([True,True,False])},2)

    def test_selected_budget_must_equal_k(self):
        with self.assertRaises(AssertionError):
            validate_selected_changes({'w':torch.tensor([True,False])},{'w':torch.tensor([True,False])},2)

if __name__=='__main__':unittest.main()
