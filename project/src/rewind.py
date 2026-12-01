import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src import gt_setup as G
from src.indicators_k import _batches
from src.units import unit_of

UNITS = [f'block{i}' for i in range(8)] + ['fc']
TARGETS = (15, 8, 12)
RATIOS = (0.0065, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
SPEC_FRACS = (0.1, 0.3, 0.5, 0.7, 0.9)
ORDERS = ('mag', 'mag_rms', 'diffract', 'diffract_rms', 'params')
N_RANDOM = 5
RAND_SEED = 0
RECAL_STEPS = 200
K_BUDGET = 6498
K_CRITS = ('mag', 'diffract', 'rand')
OUT_DIR = 'results/rewind'

MODELS = {
    'prune_ft': ('prune_ft_s{s}', 'recover_weighted_ep10_s{s}_e10', 'recover_plain_ep10_s{s}_e10'),
    'prune_kd': ('prune_kd_s{s}', 'kd_recover_weighted_ep10_s{s}_e10', 'kd_recover_plain_ep10_s{s}_e10'),
}
TAG = 'prune_ft'
NAME = TAG
START, WEIGHTED, PLAIN = MODELS[TAG]


def use_model(tag, targets=None):
    global TAG, NAME, START, WEIGHTED, PLAIN, TARGETS
    TAG = tag
    START, WEIGHTED, PLAIN = MODELS[tag]
    if targets:
        TARGETS = tuple(targets)
    if TARGETS != (15, 8, 12):
        t = '-'.join(map(str, TARGETS))
        NAME = f'{tag}_t{t}'
        WEIGHTED = WEIGHTED.replace('_ep10', f'_t{t}_ep10')
    else:
        NAME = tag


def _state(root, name):
    ck = torch.load(Path(root) / 'checkpoints' / f'{name}.pt', map_location='cpu', weights_only=False)
    return ck['model'] if isinstance(ck, dict) and 'model' in ck else ck


def unit_names(model):
    out = {u: [] for u in UNITS}
    for n, _ in model.named_parameters():
        if unit_of(n) in out:
            out[unit_of(n)].append(n)
    return out


def _minmax(d):
    lo, hi = min(d.values()), max(d.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in d.items()}


def unit_scores(dw, dp, names):
    raw = {}
    for u, ns in names.items():
        n = sum(dw[k].numel() for k in ns)
        nw = math.sqrt(sum(float(dw[k].pow(2).sum()) for k in ns))
        np_ = math.sqrt(sum(float(dp[k].pow(2).sum()) for k in ns))
        r = math.sqrt(n)
        raw[u] = {'params': n, 'mag': nw, 'mag_rms': nw / r, 'plain': np_, 'plain_rms': np_ / r}
    for suf in ('', '_rms'):
        a = _minmax({u: raw[u]['mag' + suf] for u in raw})
        b = _minmax({u: raw[u]['plain' + suf] for u in raw})
        for u in raw:
            raw[u]['diffract' + suf] = a[u] - b[u]
    return raw


def _unit_keys(names):
    return [k for u in UNITS for k in names[u]]


def keep_mag(dw, names, ratio):
    ns = _unit_keys(names)
    flat = torch.cat([dw[k].abs().reshape(-1) for k in ns])
    budget = round(ratio * flat.numel())
    if budget == 0:
        return {}, 0
    thr = torch.topk(flat, budget, sorted=True).values[-1]
    kept = {k: dw[k] * (dw[k].abs() >= thr) for k in ns}
    return kept, int(sum(int((v != 0).sum()) for v in kept.values()))


def keep_rand(dw, names, ratio, seed):
    ns = _unit_keys(names)
    sizes = [dw[k].numel() for k in ns]
    total = sum(sizes)
    budget = round(ratio * total)
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(total, dtype=torch.bool)
    mask[torch.randperm(total, generator=g)[:budget]] = True
    kept, i = {}, 0
    for k, s in zip(ns, sizes):
        kept[k] = dw[k] * mask[i:i + s].reshape(dw[k].shape)
        i += s
    return kept, budget


def keep_spec(dw, names, frac):
    kept, cost = {}, 0
    for k in _unit_keys(names):
        d = dw[k]
        if d.dim() == 1:
            kept[k] = d
            cost += d.numel()
            continue
        m = d.reshape(d.shape[0], -1)
        rows, cols = m.shape
        r = int(frac * min(rows, cols))
        if r == 0:
            continue
        U, S, Vh = torch.linalg.svd(m.double(), full_matrices=False)
        kept[k] = ((U[:, :r] * S[:r]) @ Vh[:r]).to(d.dtype).reshape(d.shape)
        cost += r * (rows + cols)
    return kept, cost


def keep_k(dw, dp, names, unit, k, crit, seed):
    items = []
    for n in names[unit]:
        d = dw[n]
        for c in range(d.shape[0]) if d.dim() > 1 else range(d.numel()):
            items.append((n, c, d[c].numel() if d.dim() > 1 else 1))
    total = sum(s for _, _, s in items)
    if not 0 < k <= total:
        raise ValueError(f'K={k}는 단위 {unit} 크기 {total} 범위 밖')

    def _ch(t, n, c):
        return t[n][c].reshape(-1) if t[n].dim() > 1 else t[n].reshape(-1)[c:c + 1]

    if crit == 'rand':
        order = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
    else:
        ew = torch.tensor([float(_ch(dw, n, c).norm()) for n, c, _ in items])
        if crit == 'mag':
            s = ew
        elif crit == 'diffract':
            ep = torch.tensor([float(_ch(dp, n, c).norm()) for n, c, _ in items])
            mm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else torch.zeros_like(x)
            s = mm(ew) - mm(ep)
        else:
            raise ValueError(crit)
        order = torch.argsort(s, descending=True).tolist()
    masks = {n: torch.zeros_like(dw[n], dtype=torch.bool) for n in names[unit]}
    left = k
    for i in order:
        n, c, size = items[i]
        take = min(size, left)
        m = masks[n]
        if m.dim() > 1 and take < size and crit != 'rand':
            m[c].view(-1)[torch.argsort(dw[n][c].reshape(-1).abs(), descending=True)[:take]] = True
        elif m.dim() > 1:
            m[c].view(-1)[:take] = True
        else:
            m.view(-1)[c] = True
        left -= take
        if left == 0:
            break
    kept = {n: dw[n] * masks[n] for n in names[unit]}
    assert sum(int(m.sum()) for m in masks.values()) == k
    return kept, k


@torch.no_grad()
def recalibrate_bn(model, train, cfg, steps=RECAL_STEPS, seed=G.DATA_SEED):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    moms = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    xt, yt, ct = train
    for xb, _, _ in _batches(xt, yt, ct, cfg, steps, seed, G.BATCH):
        model(xb)
    for m, mom in zip(bns, moms):
        m.momentum = mom
    model.eval()


def compose(theta0, kept):
    sd = {k: v.clone() for k, v in theta0.items()}
    for k, d in kept.items():
        sd[k] = theta0[k] + d
    return sd


def _row(cur, start, recal_base=None):
    row = {'overall': round(cur['overall'], 3), 'target': round(cur['target'], 3), 'other': round(cur['other'], 3),
           'recovery': round(cur['target'] - start['target'], 3),
           'other_change': round(cur['other'] - start['other'], 3),
           'overall_change': round(cur['overall'] - start['overall'], 3),
           'per_superclass': cur['per_superclass']}
    if recal_base is not None:
        row.update(recovery_recal=round(cur['target'] - recal_base['target'], 3),
                   other_change_recal=round(cur['other'] - recal_base['other'], 3),
                   overall_change_recal=round(cur['overall'] - recal_base['overall'], 3))
    return row


def _set_id(units_kept):
    return 'set_' + ('-'.join(u.replace('block', 'b') for u in UNITS if u in units_kept) or 'none')


def run_seed(root, seed, data_dir=None, device=None, ratios=RATIOS, spec_fracs=SPEC_FRACS, orders=ORDERS,
             n_random=N_RANDOM, recal_steps=RECAL_STEPS, test=False, out_dir=None, only=None, verbose=True):
    root = Path(root)
    dev = G.pick_device(device)
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    data = G.load_data(root, data_dir, dev)
    xv, yv, cv = data['val']
    tst = None
    if test:
        from src.block_ft import load_test
        tst = load_test(root, data_dir)
    out = Path(out_dir) if out_dir else root / OUT_DIR / f'{NAME}_s{seed}'
    out.mkdir(parents=True, exist_ok=True)

    theta0 = _state(root, START.format(s=seed))
    thetaw = _state(root, WEIGHTED.format(s=seed))
    thetap = _state(root, PLAIN.format(s=seed))
    model = G.load_model(root / 'checkpoints' / f'{START.format(s=seed)}.pt', dev)
    names = unit_names(model)
    params = {n for n, _ in model.named_parameters()}
    dw = {k: (thetaw[k] - theta0[k]).float() for k in params}
    dp = {k: (thetap[k] - theta0[k]).float() for k in params}
    n_units = sum(dw[k].numel() for k in _unit_keys(names))

    start = G.evaluate(model, xv, yv, cv, TARGETS, dev)
    t_start = G.evaluate(model, *tst, TARGETS, dev) if tst else None
    scores = unit_scores(dw, dp, names)
    (out / 'unit_scores.json').write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding='utf-8')

    base = {}

    def measure(run_id, sd, kept_params, info=None, recal=True):
        if only and not any(run_id.startswith(o) for o in only):
            return None
        f = out / f'{run_id}.json'
        if f.exists():
            res = json.loads(f.read_text(encoding='utf-8'))
            if run_id == 'ref_theta0':
                base.update({k: res[k] for k in ('val', 'test') if k in res})
            return res
        t0 = time.perf_counter()
        model.load_state_dict(sd)
        if recal:
            recalibrate_bn(model, data['train'], cfg, recal_steps)
        cur = G.evaluate(model, xv, yv, cv, TARGETS, dev)
        res = {'run_id': f'rew_{run_id}_s{seed}', 'seed': seed, 'kept_params': int(kept_params),
               'kept_ratio': round(kept_params / n_units, 6), 'bn_recalibrated': recal, 'recal_steps': recal_steps,
               'val': _row(cur, start, cur if run_id == 'ref_theta0' else base.get('val')), **(info or {})}
        arrays = {'corrects': cur['correct'], 'start_corrects': start['correct']}
        if tst:
            tc = G.evaluate(model, *tst, TARGETS, dev)
            res['test'] = _row(tc, t_start, tc if run_id == 'ref_theta0' else base.get('test'))
            arrays.update(test_corrects=tc['correct'], test_start_corrects=t_start['correct'])
        res['seconds'] = round(time.perf_counter() - t0, 1)
        if run_id == 'ref_theta0':
            base.update({k: res[k] for k in ('val', 'test') if k in res})
        f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.savez_compressed(out / f'{run_id}.npz', **arrays)
        if verbose:
            v = res['val']
            print(f'[s{seed}] {run_id:26s} 유지 {res["kept_ratio"]:7.2%} | 회복 {v["recovery"]:+.2f} | '
                  f'다른 범주 {v["other_change"]:+.2f} | 전체 {v["overall_change"]:+.2f} | {res["seconds"]}초')
        return res

    def measure_set(units_kept):
        kept = {k: dw[k] for u in units_kept for k in names[u]}
        n = sum(scores[u]['params'] for u in units_kept)
        return measure(_set_id(units_kept), compose(theta0, kept), n, {'units': [u for u in UNITS if u in units_kept]})

    measure('ref_theta0', compose(theta0, {}), 0)
    measure('ref_full_w', thetaw, n_units, {'note': 'θw 전체(stem·BN 포함), 재계산'})
    measure('ref_full_w_orig', thetaw, n_units, {'note': 'θw 원래 통계 (재계산 검증용)'}, recal=False)

    for u in UNITS:
        measure(f'one_{u}', compose(theta0, {k: dw[k] for k in names[u]}), scores[u]['params'], {'unit': u})

    full = measure_set(set(UNITS))
    drop = {}
    for u in UNITS:
        r = measure_set(set(UNITS) - {u})
        if full and r:
            drop[u] = full['val']['recovery'] - r['val']['recovery']
    order_lists = {o: sorted(UNITS, key=lambda u: scores[u][o]) for o in orders}
    if len(drop) == len(UNITS):
        order_lists['greedy'] = sorted(UNITS, key=lambda u: drop[u])
    rng = random.Random(RAND_SEED + seed)
    for i in range(n_random):
        order_lists[f'random{i}'] = rng.sample(UNITS, len(UNITS))
    (out / 'orders.json').write_text(json.dumps({'orders': order_lists, 'greedy_drop': drop}, ensure_ascii=False,
                                                indent=1), encoding='utf-8')
    for o, seq in order_lists.items():
        directions = (('asc', seq),) if o.startswith('random') else (('asc', seq), ('desc', seq[::-1]))
        for _, s in directions:
            for k in range(1, len(UNITS)):
                measure_set(set(UNITS) - set(s[:k]))

    for p in ratios:
        tag = f'p{p * 100:g}'
        kept, used = keep_mag(dw, names, p)
        measure(f'mag_{tag}', compose(theta0, kept), used, {'method': 'mag', 'ratio': p})
        kept, used = keep_rand(dw, names, p, RAND_SEED + seed)
        measure(f'rand_{tag}', compose(theta0, kept), used, {'method': 'rand', 'ratio': p})
    for f in spec_fracs:
        kept, used = keep_spec(dw, names, f)
        measure(f'spec_f{f * 100:g}', compose(theta0, kept), used, {'method': 'spec', 'sv_frac': f})

    for u in UNITS:
        if scores[u]['params'] <= K_BUDGET:
            continue
        for crit in K_CRITS:
            kept, used = keep_k(dw, dp, names, u, K_BUDGET, crit, RAND_SEED + seed)
            measure(f'k{K_BUDGET}_{crit}_{u}', compose(theta0, kept), used, {'unit': u, 'k': K_BUDGET, 'crit': crit})
    return out


def _curve(out, seq, theta0_rec):
    ys = []
    for k in range(len(UNITS) + 1):
        if k == len(UNITS):
            ys.append(theta0_rec)
            continue
        f = out / f'{_set_id(set(UNITS) - set(seq[:k]))}.json'
        ys.append(json.loads(f.read_text(encoding='utf-8'))['val']['recovery'] if f.exists() else float('nan'))
    return ys


def _auc(ys):
    n = len(ys) - 1
    return sum((ys[i] + ys[i + 1]) / 2 for i in range(n)) / n


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize(root, seeds=(1, 2, 3, 4, 5), write=True):
    root = Path(root)
    res = {'per_seed': {}, 'mean': {}}
    for s in seeds:
        out = root / OUT_DIR / f'{NAME}_s{s}'
        if not (out / 'orders.json').exists():
            continue
        od = json.loads((out / 'orders.json').read_text(encoding='utf-8'))
        sc = json.loads((out / 'unit_scores.json').read_text(encoding='utf-8'))
        t0 = json.loads((out / 'ref_theta0.json').read_text(encoding='utf-8'))['val']['recovery']
        row = {}
        for o, seq in od['orders'].items():
            asc = _curve(out, seq, t0)
            r = {'asc': asc, 'auc_asc': _auc(asc)}
            if not o.startswith('random'):
                desc = _curve(out, seq[::-1], t0)
                r.update(desc=desc, auc_desc=_auc(desc), auc_diff=_auc(asc) - _auc(desc))
            if od['greedy_drop'] and o in sc[UNITS[0]]:
                g = [od['greedy_drop'][u] for u in UNITS]
                v = [sc[u][o] for u in UNITS]
                r['spearman_vs_greedy'] = _spearman(v, g)
                top = lambda x: set(np.argsort(x)[-3:])
                r['top3_hit'] = len(top(v) & top(g))
            row[o] = r
        rnd = [row[o]['auc_asc'] for o in row if o.startswith('random')]
        row['random_auc_mean'], row['random_auc_std'] = (float(np.mean(rnd)), float(np.std(rnd))) if rnd else (None, None)
        res['per_seed'][s] = row
    keys = {k for row in res['per_seed'].values() for k in row if not k.startswith('random')}
    for k in sorted(keys):
        vals = [row[k].get('auc_diff') for row in res['per_seed'].values() if k in row and 'auc_diff' in row[k]]
        rhos = [row[k]['spearman_vs_greedy'] for row in res['per_seed'].values()
                if k in row and 'spearman_vs_greedy' in row[k]]
        res['mean'][k] = {'auc_diff': float(np.mean(vals)) if vals else None,
                          'auc_diff_std': float(np.std(vals)) if vals else None,
                          'spearman_vs_greedy': float(np.mean(rhos)) if rhos else None, 'n_seeds': len(vals)}
    sweep = {}
    for p in RATIOS:
        tag = f'p{p * 100:g}'
        a, b, used = [], [], []
        for s in res['per_seed']:
            out = root / OUT_DIR / f'{NAME}_s{s}'
            fa, fb = out / f'mag_{tag}.npz', out / f'rand_{tag}.npz'
            if fa.exists() and fb.exists():
                a.append(np.load(fa)['corrects']); b.append(np.load(fb)['corrects']); used.append(s)
        if a:
            cv = _val_coarse(root)
            tm = np.isin(cv, TARGETS)
            A = np.stack(a)[:, tm].astype(float); B = np.stack(b)[:, tm].astype(float)
            sweep[tag] = {'mag_minus_rand': float((A - B).mean() * 100),
                          'detection_limit': G.detection_limit(B.ravel(), A.ravel(), n_seeds=len(used)),
                          'seeds': used}
    res['sweep_mag_vs_rand'] = sweep
    runs = {}
    ids = (['ref_theta0', 'ref_full_w_orig', 'ref_full_w', _set_id(set(UNITS))] + [f'one_{u}' for u in UNITS]
           + [f'{m}_p{p * 100:g}' for p in RATIOS for m in ('mag', 'rand')] + [f'spec_f{f * 100:g}' for f in SPEC_FRACS])
    for i in ids:
        vs = [json.loads(f.read_text(encoding='utf-8'))['val'] for s in res['per_seed']
              for f in [root / OUT_DIR / f'{NAME}_s{s}' / f'{i}.json'] if f.exists()]
        if vs:
            runs[i] = {k: {'mean': float(np.mean([v[k] for v in vs])), 'std': float(np.std([v[k] for v in vs]))}
                       for k in ('recovery', 'recovery_recal', 'other_change', 'other_change_recal') if k in vs[0]}
            runs[i]['n_seeds'] = len(vs)
    res['runs'] = runs
    kb = {}
    for crit in K_CRITS:
        for u in UNITS:
            vs = []
            for s in res['per_seed']:
                d = root / OUT_DIR / f'{NAME}_s{s}'
                fk, fo = d / f'k{K_BUDGET}_{crit}_{u}.json', d / f'one_{u}.json'
                if fk.exists():
                    vs.append(json.loads(fk.read_text(encoding='utf-8'))['val'])
                elif fo.exists():
                    r = json.loads(fo.read_text(encoding='utf-8'))
                    if r['kept_params'] <= K_BUDGET:
                        vs.append(r['val'])
            if vs:
                kb.setdefault(crit, {})[u] = {k: {'mean': float(np.mean([v[k] for v in vs])),
                                                  'std': float(np.std([v[k] for v in vs]))}
                                              for k in ('recovery', 'recovery_recal', 'other_change') if k in vs[0]}
                kb[crit][u]['n_seeds'] = len(vs)
    res['k_budget'] = kb
    if write:
        (root / OUT_DIR / ('summary.json' if NAME == 'prune_ft' else f'summary_{NAME}.json')).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    return res


def add_recal_baseline(root, seeds=(1, 2, 3, 4, 5)):
    root = Path(root)
    for s in seeds:
        out = root / OUT_DIR / f'{NAME}_s{s}'
        fb = out / 'ref_theta0.json'
        if not fb.exists():
            continue
        b = json.loads(fb.read_text(encoding='utf-8'))
        for f in out.glob('*.json'):
            if f.name in ('unit_scores.json', 'orders.json'):
                continue
            r = json.loads(f.read_text(encoding='utf-8'))
            for k in ('val', 'test'):
                if k in r and k in b:
                    r[k].update(recovery_recal=round(r[k]['target'] - b[k]['target'], 3),
                                other_change_recal=round(r[k]['other'] - b[k]['other'], 3),
                                overall_change_recal=round(r[k]['overall'] - b[k]['overall'], 3))
            f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')


def _val_coarse(root):
    return np.load(Path(root) / 'splits/val_coarse_labels.npy')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1])
    ap.add_argument('--recal-steps', type=int, default=RECAL_STEPS)
    ap.add_argument('--test', action='store_true', help='최종 평가 때만')
    ap.add_argument('--device', default=None)
    ap.add_argument('--summarize', action='store_true', help='실행 없이 요약만')
    ap.add_argument('--backfill', action='store_true', help='기존 결과에 재계산 기준 값(*_recal) 채운 뒤 요약')
    ap.add_argument('--model', default='prune_ft', choices=list(MODELS))
    ap.add_argument('--targets', type=int, nargs='+', default=None)
    a = ap.parse_args()
    use_model(a.model, a.targets)
    if a.backfill:
        add_recal_baseline(a.root)
    elif not a.summarize:
        for s in a.seeds:
            run_seed(a.root, s, a.data_dir, a.device, recal_steps=a.recal_steps, test=a.test)
    print(json.dumps(summarize(a.root)['mean'], ensure_ascii=False, indent=1))
