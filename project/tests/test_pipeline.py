import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from src.common import atomic_torch_save, file_hash
from src.data import loaders, prepare, validate_split
from src.final_eval import final_evaluate
from src.model import ResNet18, parameter_count
from src.prune import prune_model
from src.run import run_chain, validate_config
from src.train import kd_loss, load_checkpoint, train_stage
from src.verify import verify


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = json.loads(Path("configs/reference.json").read_text(encoding="utf-8"))
        cls.config.update(epochs=2, batch_size=4, base_width=8, pruned_width=4,
                          protocol="synthetic_smoke_only")

    def test_model_size_pruning_and_residual_identity(self):
        full = ResNet18(64)
        self.assertEqual(parameter_count(full), 11220132)
        compressed = prune_model(full, 32)
        self.assertEqual(parameter_count(compressed), 2820740)
        compressed.eval()
        self.assertEqual(tuple(compressed(torch.randn(2, 3, 32, 32)).shape), (2, 100))
        self.assertTrue(torch.equal(full.fc.bias, compressed.fc.bias))
        # Zeroing the residual branch must leave the shared identity channels intact.
        block = compressed.layer1[0]
        block.conv2.weight.data.zero_()
        x = torch.rand(2, 32, 32, 32)
        self.assertTrue(torch.equal(block(x), x))

    def test_kd_formula_and_teacher_is_frozen(self):
        student = torch.randn(4, 100, requires_grad=True)
        teacher = torch.randn(4, 100, requires_grad=True)
        labels = torch.tensor([1, 3, 4, 9])
        self.assertTrue(torch.allclose(kd_loss(student, teacher, labels, 4, 0),
                                       F.cross_entropy(student, labels)))
        loss = kd_loss(student, teacher, labels, 4, 0.7)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    def test_split_rejects_overlap_and_duplicates(self):
        labels = np.arange(10)
        validate_split(np.arange(8), np.array([8, 9]), labels, smoke=True)
        for bad in (np.array([7, 9]), np.array([8, 8]), np.array([-1, 9])):
            with self.assertRaises(ValueError):
                validate_split(np.arange(8), bad, labels, smoke=True)

    def test_invalid_config_rejected(self):
        for key, value in (("temperature", 0), ("alpha_kd", 1.1), ("epochs", 0)):
            bad = dict(self.config, **{key: value})
            with self.assertRaises(ValueError):
                validate_config(bad)

    def test_smoke_does_not_replace_existing_team_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "splits").mkdir()
            path = root / "splits/split_v1.npz"
            np.savez(path, train_idx=np.arange(10), val_idx=np.arange(10, 15))
            before = file_hash(path)
            with self.assertRaises(ValueError):
                run_chain(root, self.config, "config", [2], "cpu", smoke=True)
            self.assertEqual(before, file_hash(path))

    def test_missing_team_split_fails_before_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.data.download_train") as download:
                with self.assertRaises(FileNotFoundError):
                    prepare(directory)
                download.assert_not_called()

    def test_chain_handoff_idempotency_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A training entry point must never ask for a test loader.
            from src import data
            original = data.datasets.CIFAR100
            with patch.object(data.datasets, "CIFAR100", side_effect=AssertionError("Unexpected real/test dataset")):
                run_chain(root, self.config, "synthetic-config", [2, 3], "cpu", smoke=True)
            with patch.object(data.datasets, "CIFAR100", original):
                final_evaluate(root, [2], "cpu", smoke=True)
                final_evaluate(root, [3], "cpu", smoke=True)
            combined = json.loads((root / "results/final_evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(len(combined["models"]), 6)
            first = verify(root, [2, 3], smoke=True)
            self.assertEqual(len(first["models"]), 6)
            before = {p.name: file_hash(p) for p in (root / "checkpoints").glob("*.pt")}
            run_chain(root, self.config, "synthetic-config", [2, 3], "cpu", smoke=True)
            second = verify(root, [2, 3], smoke=True)
            self.assertEqual(first, second)
            self.assertEqual(before, {p.name: file_hash(p) for p in (root / "checkpoints").glob("*.pt")})
            path = root / "logits/base_s2_val.npy"
            bad = np.load(path)
            bad[0, 0] = np.nan
            np.save(path, bad)
            with self.assertRaises(ValueError):
                verify(root, [2, 3], smoke=True)

    def test_resume_matches_uninterrupted_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            finished = root / "finished"
            interrupted = root / "interrupted"
            for target in (finished, interrupted):
                (target / "splits").mkdir(parents=True)
            train, val = loaders(root, self.config, smoke=True)
            args = ("base", 2, self.config, "config", "split", train, val, "cpu")
            expected_path = train_stage(finished, *args)

            def save_then_interrupt(value, path):
                atomic_torch_save(value, path)
                if value["epoch"] == 1:
                    raise InterruptedError("Simulated session loss after epoch checkpoint")

            with patch("src.train.atomic_torch_save", side_effect=save_then_interrupt):
                with self.assertRaises(InterruptedError):
                    train_stage(interrupted, *args)
            actual_path = train_stage(interrupted, *args)
            expected = load_checkpoint(expected_path)
            actual = load_checkpoint(actual_path)
            self.assertEqual(actual["epoch"], 2)
            self.assertEqual(actual["history"], expected["history"])
            for name, tensor in expected["model"].items():
                self.assertTrue(torch.equal(tensor, actual["model"][name]), name)
            changed = copy.deepcopy(self.config)
            changed["alpha_kd"] = 0.1
            with self.assertRaises(ValueError):
                train_stage(interrupted, "base", 2, changed, "different-config", "split", train, val, "cpu")


if __name__ == "__main__":
    unittest.main()
