"""Verify selected K independently from actual float32 value changes."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import run_block345_five_seeds as R
ROOT=R.ROOT
sha=R.sha
result_path=R.result_path
G=R.G
asdict=R.asdict


def validate_selected_changes(changed,masks,k):
    assert sum(int(v.sum()) for v in masks.values())==k
    assert sum(int(v.sum()) for v in changed.values())<=k
    for name,mask in changed.items():
        selected=masks.get(name,torch.zeros_like(mask,dtype=torch.bool))
        assert not bool((mask & ~selected).any()),f'Outside selected mask changed: {name}'


def load_selected_masks(plan,spec):
    from src.update_mask import make_masks
    model=G.load_model(ROOT/f'checkpoints/{spec.model}.pt','cpu')
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().numpy().tobytes())
    key=str((digest.hexdigest(),tuple(spec.targets)))
    valid_sources=set(plan['input_sha256'].values())
    for meta in (ROOT/'results/selection_cache').glob('*.json'):
        rec=json.loads(meta.read_text())
        if rec['key']!=key:continue
        assert rec['source_sha256'] in valid_sources,meta
        assert sha(meta.with_suffix('.pt'))==rec['sha256'],meta
        scores=torch.load(meta.with_suffix('.pt'),map_location='cpu',weights_only=True)
        masks=make_masks(model,spec.unit,spec.k,scores=scores)
        return {n:masks.get(n,torch.zeros_like(p,dtype=torch.bool)) for n,p in model.named_parameters()}
    raise FileNotFoundError(f'No verified selection cache for {spec.model} targets={spec.targets}')

def verify(plan, spec):
    path = result_path(spec)
    rec = json.loads(path.read_text())
    actual = dict(rec['spec'])
    # The original November-18 records predate explicit BN/LR metadata fields.
    actual.setdefault('freeze_bn_stats', True)
    actual.setdefault('bn_momentum', 0.1)
    actual.setdefault('lr_schedule', 'constant')
    assert actual == json.loads(json.dumps(asdict(spec))), path
    assert rec['status'] == 'ok' and rec['invariants_verified']
    assert rec['eval_split'] == 'val' and rec['data_seed'] == 0
    assert rec['parent_checkpoint_sha256'] == plan['input_sha256'][f'project/checkpoints/{spec.model}.pt']
    assert rec['split_sha256'] == plan['input_sha256']['project/splits/split_v1.npz']
    steps = math.ceil(45000 / G.BATCH) * spec.max_epochs
    assert rec['steps'] == steps and rec['curve'][-1]['epoch'] == spec.max_epochs
    checkpoint = ROOT / 'checkpoints' / Path(rec['checkpoint_path']).name
    assert sha(checkpoint) == rec['checkpoint_sha256']
    parent = torch.load(ROOT / f'checkpoints/{spec.model}.pt', map_location='cpu', weights_only=False)['model']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    from src.units import unit_of
    changed = {}
    for name, value in parent.items():
        delta = state[name] != value
        if name.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            if spec.freeze_bn_stats:
                assert torch.equal(state[name], value), name
            else:
                assert abs(float((state[name] - value).abs().max()) - rec['bn_buffer_max_abs_changes'][name]) < 1e-7
                if name.endswith('num_batches_tracked'):
                    assert float((state[name] - value).item()) == steps
        else:
            changed[name] = delta
            if unit_of(name) != spec.unit:
                assert not delta.any(), name
    changed_count=sum(int(v.sum()) for v in changed.values())
    if rec.get('device')=='mps':
        verified_masks=load_selected_masks(plan,spec)
        validate_selected_changes(changed,verified_masks,spec.k)
    else:
        assert changed_count==spec.k
        verified_masks=changed
    coarse = np.load(ROOT / 'splits/val_coarse_labels.npy')
    masks = dict(target=np.isin(coarse, spec.targets), other=~np.isin(coarse, spec.targets), overall=np.ones(5000, dtype=bool))
    with np.load(path.with_suffix('.npz')) as data:
        correct = data['corrects'].copy()
        assert correct.shape == (len(rec['curve']), 5000)
        for i, row in enumerate(rec['curve']):
            assert row['epoch'] == data['epochs'][i]
            if 'lr' in row:
                expected = spec.lr if spec.lr_schedule == 'constant' else spec.lr * (1 - row['step'] / steps)
                assert abs(row['lr'] - expected) < 1e-12
            for key, mask in masks.items():
                assert abs(correct[i][mask].mean() * 100 - row[key]) < .00051
                delta_key = 'recovery' if key == 'target' else key + '_change'
                assert abs((correct[i][mask].mean() - correct[0][mask].mean()) * 100 - row[delta_key]) < .00051
            for group in range(20):
                assert abs(correct[i][coarse == group].mean() * 100 - row['per_superclass'][group]) < .00051
    if not spec.freeze_bn_stats:
        assert rec['final_lr'] == 0
    metrics = {key: float((correct[-1][mask].mean() - correct[0][mask].mean()) * 100) for key, mask in masks.items()}
    return dict(record=rec, record_path=str(path.relative_to(ROOT)), metrics=metrics, correct=correct, changed=changed, selected_masks=verified_masks, selected_parameters=spec.k, changed_parameters=changed_count,
                artifacts={str(p.relative_to(ROOT)): sha(p) for p in [path, path.with_suffix('.npz'), checkpoint]})
