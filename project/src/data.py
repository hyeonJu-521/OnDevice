import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from .common import file_hash, write_json


def validate_split(train_idx, val_idx, labels, smoke=False):
    n = len(labels)
    for indices in (train_idx, val_idx):
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
            raise ValueError("Split indices must be nonempty 1D integers")
        if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= n:
            raise ValueError("Duplicate or out-of-range split indices")
    if len(np.intersect1d(train_idx, val_idx)) or len(train_idx) + len(val_idx) != n:
        raise ValueError("Train/val overlap or incomplete coverage")
    if not smoke:
        if len(train_idx) != 45000 or len(val_idx) != 5000:
            raise ValueError("Required sizes are train 45000 and val 5000")
        if not np.all(np.bincount(labels[val_idx], minlength=100) == 50):
            raise ValueError("Validation needs exactly 50 examples per fine class")


def download_train(root):
    return datasets.CIFAR100(str(Path(root) / "data"), train=True, download=True)


def prepare(root, create_reference_split=False):
    root = Path(root)
    split = root / "splits/split_v1.npz"
    if not split.exists() and not create_reference_split:
        raise FileNotFoundError("Copy the team's splits/split_v1.npz first; do not recreate it per seed")
    train = download_train(root)
    labels = np.array(train.targets, dtype=np.int64)
    if not split.exists():
        rng = np.random.default_rng(20261019)
        val = np.concatenate([rng.permutation(np.flatnonzero(labels == k))[:50] for k in range(100)])
        val.sort()
        indices = np.setdiff1d(np.arange(50000), val)
        split.parent.mkdir(parents=True, exist_ok=True)
        np.savez(split, train_idx=indices, val_idx=val)
        write_json({"origin": "new_reference_split_not_original_s1", "seed": 20261019},
                   root / "splits/reference_split_origin.json")
    with np.load(split, allow_pickle=False) as z:
        train_idx, val_idx = z["train_idx"], z["val_idx"]
    validate_split(train_idx, val_idx, labels)
    # Only read the official training pickle. Test is reserved for final_eval.py.
    with (root / "data/cifar-100-python/train").open("rb") as f:
        raw = pickle.load(f, encoding="bytes")
    coarse = np.asarray(raw[b"coarse_labels"], dtype=np.int64)
    mapping = {}
    for k in range(100):
        values = np.unique(coarse[labels == k])
        if len(values) != 1:
            raise ValueError("Inconsistent official fine/coarse labels")
        mapping[str(k)] = int(values[0])
    coarse_path = root / "splits/coarse_map.json"
    if coarse_path.exists() and json.loads(coarse_path.read_text(encoding="utf-8")) != mapping:
        raise ValueError("Existing coarse_map.json differs; reconcile its schema with B")
    write_json(mapping, coarse_path)
    np.save(root / "splits/val_indices.npy", val_idx)
    np.save(root / "splits/val_labels.npy", labels[val_idx])
    np.save(root / "splits/val_coarse_labels.npy", coarse[val_idx])
    return file_hash(split)


def loaders(root, config, test=False, smoke=False):
    root = Path(root)
    batch = config["batch_size"]
    if smoke:
        g = torch.Generator().manual_seed(333)
        x = torch.randn(24, 3, 32, 32, generator=g)
        y = torch.arange(24) % 100
        if test:
            return DataLoader(TensorDataset(x[20:], y[20:]), batch_size=batch)
        return (DataLoader(TensorDataset(x[:16], y[:16]), batch_size=batch, shuffle=True),
                DataLoader(TensorDataset(x[16:20], y[16:20]), batch_size=batch))
    normalize = transforms.Normalize(config["mean"], config["std"])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    if test:
        ds = datasets.CIFAR100(str(root / "data"), train=False, download=False,
                               transform=eval_transform)
        return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    with np.load(root / "splits/split_v1.npz", allow_pickle=False) as z:
        train_idx, val_idx = z["train_idx"], z["val_idx"]
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                         transforms.RandomHorizontalFlip(),
                                         transforms.ToTensor(), normalize])
    augmented = datasets.CIFAR100(str(root / "data"), train=True, download=False,
                                 transform=train_transform)
    plain = datasets.CIFAR100(str(root / "data"), train=True, download=False,
                             transform=eval_transform)
    validate_split(train_idx, val_idx, np.array(plain.targets))
    return (DataLoader(Subset(augmented, train_idx.tolist()), batch_size=batch,
                       shuffle=True, num_workers=0),
            DataLoader(Subset(plain, val_idx.tolist()), batch_size=batch,
                       shuffle=False, num_workers=0))
