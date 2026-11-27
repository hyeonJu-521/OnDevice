"""Paired weight-one/four validation controls from the pruning-0.7 KD s3 parent."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.gt_setup import run

ROOT = Path(__file__).resolve().parents[1]


def main():
    plan = json.loads((ROOT.parent / 'predictions/block345_kd_p07_s3_v1.json').read_text())
    files = {
        ROOT / 'checkpoints/prune_kd_p07_s3.pt': plan['parent_sha256'],
        ROOT / 'splits/split_v1.npz': plan['split_sha256'],
        Path(__file__): plan['runner_sha256'],
        **{ROOT / 'src' / n: h for n, h in plan['source_sha256'].items()},
    }
    for path, digest in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    torch.set_num_threads(4)
    for weight in plan['weights']:
        run(ROOT, plan['parent_model'], targets=plan['targets'],
            units=plan['units'], ks=[plan['k_candidate']], lrs=[plan['lr']],
            max_epochs=plan['epochs'], loss='weighted', weight=weight,
            select='grad', device='cpu', freeze_bn_stats=False,
            bn_momentum=0.1, lr_schedule='linear')


if __name__ == '__main__':
    main()
