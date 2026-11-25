"""The only entry point that loads CIFAR-100 test images and test labels."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .common import file_hash, predict, upsert_log, write_json
from .data import loaders
from .train import log_row, model_from_checkpoint


def final_evaluate(root, seeds, device, smoke=False):
    root = Path(root)
    records = []
    for seed in seeds:
        for stage in ("base", "prune_ft", "prune_kd"):
            name = f"{stage}_s{seed}"
            path = root / "checkpoints" / f"{name}.pt"
            model, checkpoint = model_from_checkpoint(path, device)
            if checkpoint["name"] != name or checkpoint["epoch"] != checkpoint["config"]["epochs"]:
                raise ValueError(f"Incomplete/misnamed checkpoint: {name}")
            if smoke != (checkpoint["config"]["protocol"] == "synthetic_smoke_only"):
                raise ValueError("Synthetic and real evaluation modes must not be mixed")
            if checkpoint["split_sha256"] != file_hash(root / "splits/split_v1.npz"):
                raise ValueError("Split has changed since training")
            loader = loaders(root, checkpoint["config"], test=True, smoke=smoke)
            scores, labels, acc = predict(model, loader, device)
            expected = 4 if smoke else 10000
            if scores.shape != (expected, 100):
                raise ValueError("Unexpected test shape")
            np.save(root / "logits" / f"{name}_test.npy", scores)
            np.save(root / "splits/test_labels.npy", labels)
            np.save(root / "splits/test_indices.npy", np.arange(expected))
            row = log_row(checkpoint, path, device, acc)
            upsert_log(root / "results/log.csv", row)
            records.append(row)
            print(f"{name} test={acc:.2f}%", flush=True)
    report_path = root / "results/final_evaluation.json"
    evaluation = "synthetic_smoke_only" if smoke else "final_test_evaluation"
    previous = {}
    if report_path.exists():
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved["evaluation"] != evaluation:
            raise ValueError("Cannot combine synthetic and real evaluation reports")
        previous = {row["model"]: row for row in saved["models"]}
    previous.update({row["model"]: row for row in records})
    write_json({"evaluation": evaluation, "models": list(previous.values())}, report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3], choices=range(1, 6))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    final_evaluate(args.root, args.seeds, device, args.smoke)


if __name__ == "__main__":
    main()
