"""Rerun block 0–2 with unit loss weights and target-based channel selection."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / 'block012_k6498'))
from src import block_ft

EXPERIMENTS = (
    ('prune_kd', 'block012_k6498_kd07', 'prune_kd_s', (15, 8, 12), range(1, 4)),
    ('prune_kd', 'block012_k6498_kd07', 'prune_kd_s', (0, 15, 16), range(1, 4)),
    ('prune_ft', 'block012_k6498', 'prune_ft_p07_s', (15, 8, 12), range(1, 6)),
)
BLOCKS = ('block0', 'block1', 'block2')
EPOCHS = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=PACKAGE.parent)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)

    results = PACKAGE / 'results'
    index = results / 'per_seed_requested_test.csv'
    with index.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    replacements = {}
    for model, directory, prefix, targets, seeds in EXPERIMENTS:
        target_key = '-'.join(map(str, targets))
        root = args.workspace / directory
        for seed in seeds:
            checkpoint = f'{prefix}{seed}'
            block_ft.run(root, checkpoint, BLOCKS, EPOCHS, targets, args.data_dir,
                         weight=1, device=args.device, basis='targets')
            source = root / block_ft.OUT_DIR / checkpoint
            destination = results / model / 'p07' / f't{target_key}' / f's{seed}'
            destination.mkdir(parents=True, exist_ok=True)
            for block in BLOCKS:
                stem = block_ft.run_id(block, EPOCHS, targets, 1, basis='targets')
                record = json.loads((source / f'{stem}.json').read_text(encoding='utf-8'))
                if (record['status'], record['select_basis'], record['weight'],
                    record['targets'], record['k'], record['unit'], record['epochs']) != (
                    'ok', 'targets', 1, list(targets), block_ft.K_DEFAULT, block, EPOCHS
                ):
                    raise RuntimeError(f'Invalid result metadata: {source / stem}')
                with np.load(source / f'{stem}.npz') as data:
                    if data['test_corrects'].shape != (2, 10000):
                        raise RuntimeError(f'Invalid test predictions: {source / stem}')
                for suffix in ('.json', '.npz', '_delta.pt', '_bn.pt'):
                    name = stem + suffix
                    shutil.copyfile(source / name, destination / name)
                relative = (destination / stem).relative_to(results).as_posix()
                test = record['test']
                start, final = test['start'], test['final']
                replacements[model, target_key, block, str(seed)] = {
                    'selection': 'sgt',
                    'target_start_pct': start['target'], 'target_final_pct': final['target'],
                    'other_start_pct': start['other'], 'other_final_pct': final['other'],
                    'overall_start_pct': start['overall'], 'overall_final_pct': final['overall'],
                    'target_change_pp': final['recovery'], 'other_change_pp': final['other_change'],
                    'overall_change_pp': final['overall_change'],
                    'result_json': f'{relative}.json', 'result_npz': f'{relative}.npz',
                }

    for row in rows:
        if row['weight'] == '1':
            key = tuple(row[field] for field in ('model', 'targets', 'block', 'seed'))
            row.update(replacements.pop(key))
    if replacements:
        raise RuntimeError(f'Missing index rows: {list(replacements)}')
    for path, columns in ((PACKAGE / 'test_results_66.csv', fields[:-2]), (index, fields)):
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


if __name__ == '__main__':
    main()
