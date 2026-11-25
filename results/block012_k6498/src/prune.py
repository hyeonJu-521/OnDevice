"""Reference L1 channel pruning with shared residual channel indices.

This is a concrete reference method, not a reconstruction of the missing s1 code.
"""
import torch
from .model import ResNet18


@torch.no_grad()
def prune_model(base, width):
    if not 0 < width < base.width:
        raise ValueError("pruned_width must be smaller than base_width")
    source = base.cpu().state_dict()
    target = ResNet18(width).state_dict()
    stage_ids = []
    for stage in range(4):
        prefix = f"layer{stage + 1}"
        score = sum(source[f"{prefix}.{b}.conv2.weight"].abs().sum((1, 2, 3))
                    for b in range(2))
        if stage == 0:
            score += source["conv1.weight"].abs().sum((1, 2, 3))
        else:
            score += source[f"{prefix}.0.shortcut.0.weight"].abs().sum((1, 2, 3))
        # Sorted retained indices preserve a single channel basis at each residual add.
        stage_ids.append(score.argsort(descending=True, stable=True)[:width * 2**stage].sort().values)

    def conv(key, out_ids, in_ids):
        target[key] = source[key][out_ids][:, in_ids].clone()

    def bn(prefix, ids):
        for field in ("weight", "bias", "running_mean", "running_var"):
            key = f"{prefix}.{field}"
            target[key] = source[key][ids].clone()
        key = f"{prefix}.num_batches_tracked"
        target[key] = source[key].clone()

    conv("conv1.weight", stage_ids[0], torch.arange(3))
    bn("bn1", stage_ids[0])
    for stage, out_ids in enumerate(stage_ids):
        for block in range(2):
            prefix = f"layer{stage + 1}.{block}"
            in_ids = stage_ids[stage - 1] if stage > 0 and block == 0 else out_ids
            score = source[f"{prefix}.conv1.weight"].abs().sum((1, 2, 3))
            mid = score.argsort(descending=True, stable=True)[:len(out_ids)].sort().values
            conv(f"{prefix}.conv1.weight", mid, in_ids)
            bn(f"{prefix}.bn1", mid)
            conv(f"{prefix}.conv2.weight", out_ids, mid)
            bn(f"{prefix}.bn2", out_ids)
            if stage > 0 and block == 0:
                conv(f"{prefix}.shortcut.0.weight", out_ids, in_ids)
                bn(f"{prefix}.shortcut.1", out_ids)
    target["fc.weight"] = source["fc.weight"][:, stage_ids[-1]].clone()
    target["fc.bias"] = source["fc.bias"].clone()
    pruned = ResNet18(width)
    pruned.load_state_dict(target, strict=True)
    return pruned
