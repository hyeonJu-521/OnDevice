"""Exercise the recovery protocol with synthetic data, without CIFAR/test access."""
import copy
import unittest

import numpy as np
import torch

from src.gt_setup import Spec, _select, train_one
from src.model import ResNet18


class RecoveryProtocolTest(unittest.TestCase):
    def test_bn_update_and_linear_decay_preserve_mask(self):
        torch.manual_seed(17)
        model = ResNet18(2)
        before = copy.deepcopy(model.state_dict())
        # Four optimizer steps, with validation interleaved between training steps.
        train = (torch.randint(0, 256, (128, 3, 32, 32), dtype=torch.uint8),
                 torch.arange(128) % 20, torch.arange(128) % 20)
        val = (torch.randn(40, 3, 32, 32), torch.arange(40) % 20,
               np.arange(40) % 20)
        cfg = {'mean': [0.5] * 3, 'std': [0.25] * 3}
        spec = Spec('fake', 'fc', 10, 0.001, (0, 1), max_epochs=1, select='random')
        result = train_one(model, spec, train, val, cfg, torch.device('cpu'), 4)
        self.assertEqual(result['steps'], 4)
        self.assertEqual(result['final_lr'], 0)
        for row in result['curve']:
            self.assertAlmostEqual(row['lr'], 0.001 * (1 - row['step'] / 4))
        self.assertTrue(any(v > 0 for n, v in result['bn_buffer_max_abs_changes'].items()
                            if n.endswith('running_mean')))
        for n, v in model.named_buffers():
            if n.endswith('num_batches_tracked'):
                self.assertEqual(int(v - before[n]), 4)
        self.assertTrue(all(m.momentum == 0.1 for m in model.modules()
                            if isinstance(m, torch.nn.BatchNorm2d)))
        self.assertTrue(torch.equal(model.conv1.weight, before['conv1.weight']))
        self.assertFalse(torch.equal(model.fc.weight, before['fc.weight']))

        legacy = Spec('fake', 'fc', 10, 0.001, (0, 1), max_epochs=1, select='random',
                      freeze_bn_stats=True, lr_schedule='constant')
        result = train_one(ResNet18(2), legacy, train, val, cfg, torch.device('cpu'), 4)
        self.assertEqual(result['final_lr'], 0.001)
        self.assertTrue(all(v == 0 for v in result['bn_buffer_max_abs_changes'].values()))
        self.assertNotEqual(spec.run_id, legacy.run_id)
        self.assertEqual(legacy.run_id, 'fc_k10_lr0.001_w4_t0-1_e1')

    def test_mixed_protocol_results_are_rejected(self):
        base = dict(targets=[0, 1], loss='weighted', weight=4, select='grad', max_epochs=10)
        runs = [{'spec': base}, {'spec': dict(base, freeze_bn_stats=False,
                                             bn_momentum=0.1, lr_schedule='linear')}]
        with self.assertRaisesRegex(ValueError, 'BN/LR'):
            _select(runs)
        self.assertEqual(len(_select([runs[0]])[0]), 1)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
