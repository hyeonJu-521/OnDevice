"""Synthetic checks: never open CIFAR test data before the training gate."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_block345_test_excluding1313 as E


class FinalTestChecks(unittest.TestCase):
    def test_inventory_has_72_unique_recoveries_and_eight_parents(self):
        rows=E.inventory()
        self.assertEqual(len(rows),72)
        self.assertEqual(len({(r['spec'].model,r['spec'].run_id) for r in rows}),72)
        self.assertEqual(len({r['spec'].model for r in rows}),8)
        self.assertEqual(sum(r['condition'].startswith('FT_A_w') and not r['spec'].freeze_bn_stats for r in rows),30)
        self.assertEqual(sum(r['condition'].startswith('FT_C_w') for r in rows),0)
        self.assertEqual(sum(r['condition'].startswith('KD_A_w') for r in rows),18)
        self.assertEqual(sum(r['condition'].startswith('KD_B_w') for r in rows),18)
        self.assertEqual(sum(r['spec'].freeze_bn_stats for r in rows),6)

    def test_pending_training_blocks_test_file_access(self):
        with patch.object(E,'dependencies_ready',return_value=False), patch.object(E.tarfile,'open',side_effect=RuntimeError('Test data accessed')):
            with self.assertRaisesRegex(AssertionError,'All training must finish'):
                E.load_test({})

    def test_inference_uses_eval_and_preserves_bn(self):
        model=torch.nn.Sequential(torch.nn.BatchNorm2d(3),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,100))
        model.train()
        before={name:t.clone() for name,t in model.state_dict().items()}
        scores=E.infer(model,torch.randn(7,3,4,4),3)
        self.assertEqual(scores.shape,(7,100))
        self.assertFalse(model.training)
        self.assertTrue(all(torch.equal(before[n],v) for n,v in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_test_recovery_uses_1500_target_images(self):
        coarse=np.repeat(np.arange(20),500)
        targets=[1,3,13]
        correct=np.isin(coarse,targets)
        parent=np.zeros(10000,dtype=bool)
        m=E.metrics(correct,parent,coarse,targets)
        self.assertEqual(m['target_accuracy'],100)
        self.assertEqual(m['recovery'],100)
        self.assertEqual(m['other_change'],0)
        self.assertAlmostEqual(m['overall_change'],15)

    def test_prediction_cache_rejects_corrupt_output(self):
        class FakeModel(torch.nn.Module):
            def forward(self,x):
                return torch.zeros(len(x),100)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);checkpoint=root/'fake.pt';checkpoint.write_bytes(b'fixed-checkpoint')
            out=root/'out';out.mkdir();planfile=root/'plan.json';planfile.write_text('{}')
            x=torch.zeros(10000,1);labels=np.zeros(10000,dtype=np.int64);coarse=np.repeat(np.arange(20),500)
            with patch.object(E,'ROOT',root),patch.object(E,'OUT',out),patch.object(E,'PLAN',planfile),patch.object(E.R.G,'load_model',return_value=FakeModel()) as load:
                a=E.evaluate_checkpoint(checkpoint,{'batch_size':256},x,labels,coarse,'test-hash')
                b=E.evaluate_checkpoint(checkpoint,{'batch_size':256},x,labels,coarse,'test-hash')
                self.assertEqual(load.call_count,1)
                self.assertTrue(np.array_equal(a,b))
                (out/'fake.npz').write_bytes(b'corrupted')
                with self.assertRaises(AssertionError):
                    E.evaluate_checkpoint(checkpoint,{'batch_size':256},x,labels,coarse,'test-hash')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
