import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import (atomic_torch_save, count_macs, file_hash, predict,
                     seed_all, upsert_log)
from .model import ResNet18, parameter_count


def kd_loss(student, teacher, labels, temperature, alpha):
    ce = F.cross_entropy(student, labels)
    kl = F.kl_div(F.log_softmax(student / temperature, dim=1),
                  F.softmax(teacher.detach() / temperature, dim=1),
                  reduction="batchmean") * temperature**2
    return (1 - alpha) * ce + alpha * kl


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def model_from_checkpoint(path, device):
    checkpoint = load_checkpoint(path)
    model = ResNet18(checkpoint["width"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device), checkpoint


def log_row(checkpoint, path, device, test_acc=""):
    return dict(model=checkpoint["name"], seed=checkpoint["seed"],
                epochs=checkpoint["epoch"], val_acc=checkpoint["val_acc"],
                test_acc=test_acc, train_seconds=checkpoint["train_seconds"],
                parameters=checkpoint["parameters"], macs=checkpoint["macs"],
                config_sha256=checkpoint["config_sha256"],
                split_sha256=checkpoint["split_sha256"],
                checkpoint_sha256=file_hash(path),
                initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
                protocol=checkpoint["config"]["protocol"],
                torch_version=checkpoint["torch_version"], device=str(device))


def train_stage(root, stage, seed, config, config_hash, split_hash,
                train_loader, val_loader, device, initial=None, teacher_path=None):
    root = Path(root)
    name = f"{stage}_s{seed}"
    final = root / "checkpoints" / f"{name}.pt"
    latest = root / "checkpoints" / f"{name}_last.pt"
    seed_all(seed)
    width = config["base_width"] if stage == "base" else config["pruned_width"]
    model = ResNet18(width).to(device)
    initial_hash = file_hash(initial) if initial else "random_initialization"
    if initial:
        model.load_state_dict(load_checkpoint(initial)["model"], strict=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    start, elapsed, history = 0, 0.0, []
    resume = final if final.exists() else latest
    if resume.exists():
        state = load_checkpoint(resume, device)
        for key, expected in (("name", name), ("config_sha256", config_hash),
                              ("split_sha256", split_hash),
                              ("initial_checkpoint_sha256", initial_hash)):
            if state[key] != expected:
                raise ValueError(f"Resume mismatch {key}: {resume}")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, elapsed, history = state["epoch"], state["train_seconds"], state["history"]
    teacher = None
    if teacher_path and start < config["epochs"]:
        teacher, _ = model_from_checkpoint(teacher_path, device)
        teacher.eval().requires_grad_(False)
    macs = count_macs(model)
    for epoch in range(start, config["epochs"]):
        # Epoch-specific randomness reproduces shuffle and augmentation after resume (workers=0).
        seed_all(seed * 10000 + epoch)
        model.train()
        begin = time.perf_counter()
        losses, samples = 0.0, 0
        lr_used = optimizer.param_groups[0]["lr"]
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(x)
            if teacher is None:
                loss = F.cross_entropy(scores, y)
            else:
                with torch.no_grad():
                    teacher_scores = teacher(x)
                loss = kd_loss(scores, teacher_scores, y, config["temperature"], config["alpha_kd"])
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss in {name}, epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            losses += loss.item() * len(y)
            samples += len(y)
        _, _, val_acc = predict(model, val_loader, device)
        elapsed += time.perf_counter() - begin
        scheduler.step()
        history.append(dict(epoch=epoch + 1, loss=losses / samples,
                            val_acc=val_acc, learning_rate=lr_used))
        state = dict(name=name, seed=seed, width=width, epoch=epoch + 1,
                     model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), config=config,
                     config_sha256=config_hash, split_sha256=split_hash,
                     initial_checkpoint_sha256=initial_hash,
                     val_acc=val_acc, train_seconds=elapsed, history=history,
                     parameters=parameter_count(model), macs=macs,
                     torch_version=str(torch.__version__))
        atomic_torch_save(state, latest)
        print(f"{name} {epoch + 1}/{config['epochs']} loss={losses / samples:.4f} val={val_acc:.2f}%", flush=True)
    if not final.exists():
        atomic_torch_save(state, final)
    checkpoint = load_checkpoint(final)
    scores, labels, _ = predict(model, val_loader, device)
    (root / "logits").mkdir(parents=True, exist_ok=True)
    np.save(root / "logits" / f"{name}_val.npy", scores)
    np.save(root / "splits/val_labels.npy", labels)
    # Evaluation alone fills test_acc. Never use test to select a checkpoint.
    log_path = root / "results/log.csv"
    # Preserve a completed final evaluation when rerunning an already completed chain.
    test_acc = ""
    if log_path.exists():
        import csv
        with log_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["model"] == name and row["checkpoint_sha256"] == file_hash(final):
                    test_acc = row["test_acc"]
    upsert_log(log_path, log_row(checkpoint, final, device, test_acc))
    return final
