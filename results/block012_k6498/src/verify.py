"""Check A -> B files, provenance, paired row order, and reported accuracies."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import file_hash, write_json
from .model import ResNet18, parameter_count
from .train import load_checkpoint


def verify(root, seeds, smoke=False):
    root = Path(root)
    with (root / "results/log.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["model"] for r in rows}) != len(rows):
        raise ValueError("Duplicate model rows in log.csv")
    log = {r["model"]: r for r in rows}
    split_hash = file_hash(root / "splits/split_v1.npz")
    with np.load(root / "splits/split_v1.npz", allow_pickle=False) as split:
        if not np.array_equal(split["val_idx"], np.load(root / "splits/val_indices.npy")):
            raise ValueError("Validation index order changed")
    report, config_hashes = [], {"base": set(), "compressed": set()}
    for seed in seeds:
        initial_hash = file_hash(root / "checkpoints" / f"prune_init_s{seed}.pt")
        initial = load_checkpoint(root / "checkpoints" / f"prune_init_s{seed}.pt")
        if (initial["source_sha256"] != file_hash(root / "checkpoints" / f"base_s{seed}.pt")
                or initial["split_sha256"] != split_hash or initial["seed"] != seed):
            raise ValueError(f"Wrong pruning source/split/seed: s{seed}")
        for stage in ("base", "prune_ft", "prune_kd"):
            name = f"{stage}_s{seed}"
            checkpoint_path = root / "checkpoints" / f"{name}.pt"
            checkpoint = load_checkpoint(checkpoint_path)
            row = log[name]
            protocol = checkpoint["config"]["protocol"]
            if smoke != (protocol == "synthetic_smoke_only"):
                raise ValueError("Synthetic and real results must not be mixed")
            expected_epochs = 2 if smoke else 60
            if checkpoint["name"] != name or checkpoint["seed"] != seed or checkpoint["epoch"] != expected_epochs:
                raise ValueError(f"Wrong identity or incomplete epochs: {name}")
            expected_width = checkpoint["config"]["base_width" if stage == "base" else "pruned_width"]
            if (checkpoint["width"] != expected_width
                    or checkpoint["parameters"] != parameter_count(ResNet18(expected_width))):
                raise ValueError(f"Wrong model size: {name}")
            if stage != "base" and (initial["config_sha256"] != checkpoint["config_sha256"]
                                     or initial["width"] != expected_width):
                raise ValueError(f"Wrong pruning config/width: {name}")
            if stage != "base" and checkpoint["initial_checkpoint_sha256"] != initial_hash:
                raise ValueError(f"FT/KD did not start from the same prune_init: {name}")
            if checkpoint["split_sha256"] != split_hash or row["split_sha256"] != split_hash:
                raise ValueError(f"Wrong split: {name}")
            if row["checkpoint_sha256"] != file_hash(checkpoint_path):
                raise ValueError(f"Checkpoint hash mismatch: {name}")
            if row["config_sha256"] != checkpoint["config_sha256"]:
                raise ValueError(f"Config hash mismatch: {name}")
            config_hashes["base" if stage == "base" else "compressed"].add(checkpoint["config_sha256"])
            for partition, expected in (("val", 4 if smoke else 5000), ("test", 4 if smoke else 10000)):
                scores = np.load(root / "logits" / f"{name}_{partition}.npy", allow_pickle=False)
                labels = np.load(root / "splits" / f"{partition}_labels.npy", allow_pickle=False)
                if scores.shape != (expected, 100) or scores.dtype != np.float32 or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid logits: {name}/{partition}")
                if labels.shape != (expected,) or labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() > 99:
                    raise ValueError("Invalid labels")
                acc = float((scores.argmax(1) == labels).mean() * 100)
                if abs(acc - float(row[f"{partition}_acc"])) > 1e-6:
                    raise ValueError(f"Log accuracy mismatch: {name}/{partition}")
            report.append(dict(model=name, parameters=checkpoint["parameters"],
                               val_acc=float(row["val_acc"]), test_acc=float(row["test_acc"]),
                               checkpoint_sha256=row["checkpoint_sha256"]))
    if any(len(hashes) != 1 for hashes in config_hashes.values()):
        raise ValueError("Requested base or compressed models used different experiment configs")
    if not smoke:
        import json
        mapping = json.loads((root / "splits/coarse_map.json").read_text(encoding="utf-8"))
        if set(mapping) != {str(i) for i in range(100)} or sorted(set(mapping.values())) != list(range(20)):
            raise ValueError("Invalid coarse mapping")
        coarse = np.load(root / "splits/val_coarse_labels.npy")
        labels = np.load(root / "splits/val_labels.npy")
        if not np.array_equal(coarse, [mapping[str(i)] for i in labels]):
            raise ValueError("Coarse labels are not aligned with validation rows")
    result = dict(status="PASS", synthetic=smoke, split_sha256=split_hash, models=report)
    write_json(result, root / "results/handoff_check.json")
    print(f"PASS: {len(report)} checkpoints and {len(report) * 2} logits; synthetic={smoke}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3], choices=range(1, 6))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.seeds, args.smoke)


if __name__ == "__main__":
    main()
