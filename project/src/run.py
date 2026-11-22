"""Train base -> prune_init -> two independent FT/KD branches; never load test."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .common import atomic_torch_save, file_hash, seed_all, write_json
from .data import loaders, prepare
from .model import parameter_count
from .prune import prune_model
from .train import load_checkpoint, model_from_checkpoint, train_stage


def validate_config(c):
    for key in ("epochs", "batch_size", "base_width", "pruned_width"):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"Invalid positive integer: {key}")
    if c["temperature"] <= 0 or not 0 <= c["alpha_kd"] <= 1:
        raise ValueError("KD requires T > 0 and alpha_kd in [0,1]")
    if c["learning_rate"] <= 0 or c["weight_decay"] < 0 or not 0 <= c["momentum"] < 1:
        raise ValueError("Invalid SGD settings")
    if c["checkpoint_selection"] != "last_epoch":
        raise ValueError("This reference implementation uses the last epoch")
    if len(c["mean"]) != 3 or len(c["std"]) != 3 or min(c["std"]) <= 0:
        raise ValueError("Invalid normalization")
    if not 0 < c["pruned_width"] < c["base_width"]:
        raise ValueError("Invalid pruning widths")


def run_chain(root, config, config_hash, seeds, device, smoke=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if smoke:
        marker = root / "smoke_config.json"
        if (root / "splits/split_v1.npz").exists() and not marker.exists():
            raise ValueError("Refusing to replace an existing split with synthetic data")
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8"))["protocol"] != "synthetic_smoke_only":
            raise ValueError("Smoke output directory contains a different experiment")
        write_json(config, marker)
        (root / "splits").mkdir(exist_ok=True)
        np.savez(root / "splits/split_v1.npz", train_idx=np.arange(16), val_idx=np.arange(16, 20))
        np.save(root / "splits/val_indices.npy", np.arange(16, 20))
        split_hash = file_hash(root / "splits/split_v1.npz")
    else:
        split_hash = prepare(root)
    train_loader, val_loader = loaders(root, config, smoke=smoke)
    for seed in seeds:
        base = train_stage(root, "base", seed, config, config_hash, split_hash,
                           train_loader, val_loader, device)
        initial = root / "checkpoints" / f"prune_init_s{seed}.pt"
        if not initial.exists():
            seed_all(seed)
            original, _ = model_from_checkpoint(base, "cpu")
            compressed = prune_model(original, config["pruned_width"])
            if not smoke and parameter_count(compressed) != 2820740:
                raise ValueError("Compressed model does not match the guide's 2,820,740 parameters")
            atomic_torch_save(dict(model=compressed.state_dict(), width=compressed.width,
                                   source_sha256=file_hash(base), config_sha256=config_hash,
                                   split_sha256=split_hash, seed=seed,
                                   method="reference_shared_stage_l1"), initial)
        saved = load_checkpoint(initial)
        if (saved["source_sha256"] != file_hash(base) or saved["config_sha256"] != config_hash
                or saved["split_sha256"] != split_hash or saved["seed"] != seed):
            raise ValueError("prune_init provenance differs from current run")
        for stage in ("prune_ft", "prune_kd"):
            train_stage(root, stage, seed, config, config_hash, split_hash,
                        train_loader, val_loader, device, initial=initial,
                        teacher_path=base if stage == "prune_kd" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/reference.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3], choices=range(1, 6))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--create-reference-split", action="store_true")
    parser.add_argument("--new-experiment", "--reference-experiment", dest="reference_experiment", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    validate_config(config)
    if args.smoke:
        config.update(epochs=2, batch_size=4, base_width=8, pruned_width=4, protocol="synthetic_smoke_only")
        if Path(args.root).resolve() == Path(".").resolve():
            parser.error("Use a separate --root smoke_runs/demo for smoke data")
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    else:
        if not args.reference_experiment:
            parser.error("Use --new-experiment for the documented new baseline; see README.md")
        if config["epochs"] != 60 or config["base_width"] != 64 or config["pruned_width"] != 32:
            parser.error("The guide requires 60 epochs and the documented model size")
        config_hash = file_hash(args.config)
        if args.prepare_only:
            prepare(args.root, args.create_reference_split)
            print("Data/split validation complete. No training or test evaluation performed.")
            return
        if args.create_reference_split:
            parser.error("Create a new shared reference split with --prepare-only first")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, protocol={config['protocol']}", flush=True)
    run_chain(args.root, config, config_hash, args.seeds, device, smoke=args.smoke)


if __name__ == "__main__":
    main()
