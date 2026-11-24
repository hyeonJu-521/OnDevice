"""Run weight-one controls with the same target-gradient masks as weight four."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.gt_setup import run

torch.set_num_threads(4)
run(Path(__file__).resolve().parents[1], 'prune_ft_p07_s1', targets=[15, 8, 12],
    units=['block3', 'block4', 'block5'], ks=[6498], lrs=[0.001], max_epochs=10,
    loss='weighted', weight=1.0, select='grad', device='cpu',
    freeze_bn_stats=False, bn_momentum=0.1, lr_schedule='linear')
