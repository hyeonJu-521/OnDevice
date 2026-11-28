"""Run the recorded, paired KD s1/s2/s3 recovery experiment; validation only."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import argparse
import fcntl
import hashlib
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import gt_setup as G

PREFIX = 'block345_kd_p07_s123_t0-15-16_bn01_linear'
PLAN = ROOT.parent / f'predictions/{PREFIX}_v1.json'
STATUS = ROOT / f'results/{PREFIX}_status.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def specs(plan):
    for seed in plan['model_seeds']:
        for weight in plan['weights']:
            for unit in plan['units']:
                yield seed, G.Spec(
                    model=f'prune_kd_p07_s{seed}', unit=unit,
                    k=plan['k_candidate'], lr=plan['lr'], targets=tuple(plan['targets']),
                    loss='weighted', weight=weight, max_epochs=plan['epochs'],
                    select='grad', freeze_bn_stats=False,
                    bn_momentum=plan['bn_momentum'], lr_schedule='linear')


def result_path(spec):
    return ROOT / G.OUT_DIR / spec.model / f'{spec.run_id}.json'


def preflight(plan):
    for name, digest in plan['input_sha256'].items():
        path = ROOT.parent / name
        if sha(path) != digest:
            raise ValueError(f'Input changed since plan lock: {path}')
    assert str(torch.__version__) == plan['environment']['torch']
    assert G.DATA_SEED == plan['data_seed'] and G.BATCH == plan['batch_size']
    with np.load(ROOT / 'splits/split_v1.npz') as split:
        train_idx, val_idx = split['train_idx'], split['val_idx']
        assert len(train_idx) == 45000 and len(val_idx) == 5000
        assert len(np.unique(train_idx)) == 45000 and len(np.unique(val_idx)) == 5000
        assert not np.intersect1d(train_idx, val_idx).size
        assert np.array_equal(np.sort(np.r_[train_idx, val_idx]), np.arange(50000))
    assert np.array_equal(val_idx, np.load(ROOT / 'splits/val_indices.npy'))
    with (ROOT / 'data/cifar-100-python/train').open('rb') as handle:
        raw = pickle.load(handle, encoding='bytes')
    for field, filename in [('fine_labels', 'val_labels.npy'), ('coarse_labels', 'val_coarse_labels.npy')]:
        assert np.array_equal(np.asarray(raw[field.encode()])[val_idx], np.load(ROOT / 'splits' / filename))
    assert np.all(np.bincount(np.load(ROOT / 'splits/val_coarse_labels.npy'), minlength=20) == 250)
    from src.units import build_units
    for seed in plan['model_seeds']:
        model = G.load_model(ROOT / f'checkpoints/prune_kd_p07_s{seed}.pt', 'cpu')
        sizes = {unit['name']: unit['params'] for unit in build_units(model.width)[0]}
        assert all(sizes[unit] >= plan['k_candidate'] for unit in plan['units'])
    print(f'Preflight OK: {len(list(specs(plan)))} runs, targets={plan["targets"]}, validation only', flush=True)


def verify_record(plan, spec):
    path = result_path(spec)
    rec = json.loads(path.read_text())
    assert rec['spec'] == json.loads(json.dumps(G.asdict(spec))), path
    assert rec['status'] == 'ok' and rec['invariants_verified'], path
    assert rec['parent_checkpoint_sha256'] == plan['input_sha256'][f'project/checkpoints/{spec.model}.pt']
    assert rec['split_sha256'] == plan['input_sha256']['project/splits/split_v1.npz']
    assert rec['eval_split'] == 'val' and rec['data_seed'] == plan['data_seed']
    assert rec['steps'] == math.ceil(45000 / plan['batch_size']) * plan['epochs']
    assert rec['final_lr'] == 0 and rec['n_target_images'] == 750
    assert Path(rec['checkpoint_path']).exists()
    assert sha(rec['checkpoint_path']) == rec['checkpoint_sha256']
    assert path.with_suffix('.npz').exists()
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate locked inputs without training')
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    torch.set_num_threads(plan['environment']['threads'])
    if args.check:
        preflight(plan)
        return
    with (ROOT / f'results/{PREFIX}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {'status': 'preflight', 'pid': os.getpid(), 'plan_sha256': sha(PLAN),
                 'started_at': datetime.now(timezone.utc).isoformat(),
                 'expected_runs': len(list(specs(plan))), 'completed_runs': 0}
        save_json(STATUS, state)
        try:
            preflight(plan)
            for seed in plan['model_seeds']:
                for weight in plan['weights']:
                    group = [spec for s, spec in specs(plan) if s == seed and spec.weight == weight]
                    # Verify existing successes before allowing the original runner to skip them.
                    for spec in group:
                        if result_path(spec).exists():
                            verify_record(plan, spec)
                    state.update(status='running', model_seed=seed, weight=weight,
                                 units=plan['units'], updated_at=datetime.now(timezone.utc).isoformat())
                    save_json(STATUS, state)
                    spec = group[0]
                    print(f'RUN seed={seed} weight={weight} units={plan["units"]}', flush=True)
                    G.run(ROOT, spec.model, targets=plan['targets'], units=plan['units'],
                          ks=[spec.k], lrs=[spec.lr], max_epochs=spec.max_epochs,
                          loss=spec.loss, weight=weight, select=spec.select,
                          device='cpu', freeze_bn_stats=spec.freeze_bn_stats,
                          bn_momentum=spec.bn_momentum, lr_schedule=spec.lr_schedule)
                    for spec in group:
                        verify_record(plan, spec)
                        state['completed_runs'] += 1
                    save_json(STATUS, state)
            from summarize_block345_kd_targets01516 import main as summarize
            summarize()
            state.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat())
            save_json(STATUS, state)
        except BaseException as error:
            state.update(status='failed', error=repr(error),
                         updated_at=datetime.now(timezone.utc).isoformat())
            save_json(STATUS, state)
            raise


if __name__ == '__main__':
    main()
