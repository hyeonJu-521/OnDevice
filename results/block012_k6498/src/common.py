import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


LOG_FIELDS = ["model", "seed", "epochs", "val_acc", "test_acc", "train_seconds",
              "parameters", "macs", "config_sha256", "split_sha256", "checkpoint_sha256",
              "initial_checkpoint_sha256", "protocol", "torch_version", "device"]


def upsert_log(path, row):
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != LOG_FIELDS:
                raise ValueError("Existing log.csv schema differs; do not overwrite the team's log")
            rows = list(reader)
    rows = [r for r in rows if r["model"] != row["model"]]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu().float().numpy())
        labels.append(y.numpy())
    scores = np.concatenate(logits).astype(np.float32)
    truth = np.concatenate(labels).astype(np.int64)
    if scores.shape != (len(truth), 100) or not np.isfinite(scores).all():
        raise ValueError("Invalid logits")
    return scores, truth, float((scores.argmax(1) == truth).mean() * 100)


@torch.no_grad()
def count_macs(model):
    """Conv2d and Linear MACs for one 3x32x32 input; excludes BN/ReLU/pool/add."""
    total = 0
    handles = []

    def count(module, inputs, output):
        nonlocal total
        if isinstance(module, torch.nn.Conv2d):
            total += output.numel() * module.weight[0].numel()
        else:
            total += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(module.register_forward_hook(count))
    was_training = model.training
    model.eval()
    try:
        model(torch.zeros(1, 3, 32, 32, device=next(model.parameters()).device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return total
