import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, '.')
from src import gt_setup as G
from src import rewind as R
from src.indicators import make_cells

U = R.UNITS


class Ctx:
    def __init__(self, root, seed, data_dir, dev, out):
        self.root, self.seed, self.dev = Path(root), seed, dev
        self.cfg = json.loads((self.root / 'configs/reference.json').read_text(encoding='utf-8'))
        self.data = G.load_data(self.root, data_dir, dev)
        self.xv, self.yv, self.cv = self.data['val']
        self.theta0 = R._state(root, R.START.format(s=seed))
        self.thetaw = R._state(root, R.WEIGHTED.format(s=seed))
        self.thetap = R._state(root, R.PLAIN.format(s=seed))
        self.model = G.load_model(self.root / 'checkpoints' / f'{R.START.format(s=seed)}.pt', dev)
        self.names = R.unit_names(self.model)
        params = {n for n, _ in self.model.named_parameters()}
        self.dw = {k: (self.thetaw[k] - self.theta0[k]).float() for k in params}
        self.dp = {k: (self.thetap[k] - self.theta0[k]).float() for k in params}
        self.scores = R.unit_scores(self.dw, self.dp, self.names)
        self.cache = self.root / R.OUT_DIR / f'{R.NAME}_s{seed}'
        self.out = Path(out) / f'{R.NAME}_s{seed}'
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = G.evaluate(self.model, self.xv, self.yv, self.cv, R.TARGETS, dev)
        self.base = json.loads((self.cache / 'ref_theta0.json').read_text(encoding='utf-8'))['val']

    def _find(self, name):
        for d in (self.cache, self.out):
            if (d / f'{name}.json').exists():
                return d
        return None

    def run(self, name, sd, recal=None, info=None):
        d = self._find(name)
        if d is not None:
            return json.loads((d / f'{name}.json').read_text(encoding='utf-8'))
        t0 = time.perf_counter()
        self.model.load_state_dict(sd)
        (recal or (lambda m: R.recalibrate_bn(m, self.data['train'], self.cfg)))(self.model)
        cur = G.evaluate(self.model, self.xv, self.yv, self.cv, R.TARGETS, self.dev)
        res = {'name': name, 'seed': self.seed, 'val': R._row(cur, self.start, self.base), **(info or {}),
               'seconds': round(time.perf_counter() - t0, 1)}
        (self.out / f'{name}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        np.savez_compressed(self.out / f'{name}.npz', corrects=cur['correct'])
        v = res['val']
        print(f'[s{self.seed}] {name:34s} 회복(재계산 기준) {v["recovery_recal"]:+.2f} | 원래 기준 {v["recovery"]:+.2f} | '
              f'다른 범주 {v["other_change"]:+.2f} | {res["seconds"]}초', flush=True)
        return res

    def corrects(self, name):
        return np.load(self._find(name) / f'{name}.npz')['corrects'].astype(bool)

    def set_run(self, keep):
        kept = {k: self.dw[k] for u in keep for k in self.names[u]}
        return self.run(R._set_id(set(keep)), R.compose(self.theta0, kept))


def curve_names(seq):
    return [R._set_id(set(U) - set(seq[:k])) for k in range(len(U))]


def curve(ctx, seq, img_mask=None):
    ys = []
    tmask = np.isin(ctx.cv, R.TARGETS)
    m = tmask if img_mask is None else (tmask & img_mask)
    b = ctx.corrects('ref_theta0')[m].mean() * 100
    for k in range(len(U)):
        ctx.set_run(set(U) - set(seq[:k]))
        ys.append(ctx.corrects(R._set_id(set(U) - set(seq[:k])))[m].mean() * 100 - b)
    ys.append(0.0 if img_mask is None else ctx.corrects('ref_theta0')[m].mean() * 100 - b)
    return ys


def auc_diff(ctx, seq, img_mask=None):
    a = curve(ctx, seq, img_mask)
    d = curve(ctx, seq[::-1], img_mask)
    return R._auc(a) - R._auc(d), a, d


def order_of(score):
    return sorted(U, key=lambda u: score[u])


def save(out, name, obj):
    Path(out).mkdir(parents=True, exist_ok=True)
    name = name if R.NAME == 'prune_ft' else f'{name}_{R.NAME}'
    (Path(out) / f'{name}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding='utf-8')


def part_size(root, seeds, out):
    rows = {}
    for s in seeds:
        sc = json.loads((Path(root) / R.OUT_DIR / f'{R.NAME}_s{s}' / 'unit_scores.json').read_text(encoding='utf-8'))
        p = [sc[u]['params'] for u in U]
        get = lambda k: [sc[u][k] for u in U]
        rows[s] = {
            'params_vs_mag': R._spearman(p, get('mag')),
            'params_vs_plain': R._spearman(p, get('plain')),
            'mag_vs_plain': R._spearman(get('mag'), get('plain')),
            'params_vs_mag_rms': R._spearman(p, get('mag_rms')),
            'mag_ratio_w_over_p': {u: sc[u]['mag'] / sc[u]['plain'] for u in U},
            'mag': dict(zip(U, get('mag'))), 'plain': dict(zip(U, get('plain'))),
        }
    save(out, 'size', rows)
    print('[size] 완료', {s: {k: round(v, 2) for k, v in r.items() if isinstance(v, float)} for s, r in rows.items()})


def mm_variants(ctx):
    sc = ctx.scores
    raw = {u: sc[u]['mag'] - sc[u]['plain'] for u in U}
    ratio = {u: sc[u]['mag'] / sc[u]['plain'] for u in U}
    z = lambda d: {k: (v - np.mean(list(d.values()))) / np.std(list(d.values())) for k, v in d.items()}
    zw, zp = z({u: sc[u]['mag'] for u in U}), z({u: sc[u]['plain'] for u in U})
    layers = [k for u in U for k in ctx.names[u] if ctx.dw[k].dim() > 1]
    lw = R._minmax({k: float(ctx.dw[k].norm()) for k in layers})
    lp = R._minmax({k: float(ctx.dp[k].norm()) for k in layers})
    lay = {u: float(np.mean([lw[k] - lp[k] for k in ctx.names[u] if k in lw])) for u in U}
    return {'mm_block (현재)': {u: sc[u]['diffract'] for u in U}, 'raw': raw, 'ratio': ratio,
            'zscore': {u: zw[u] - zp[u] for u in U}, 'mm_layer_mean': lay}


def greedy_drop(ctx, img_mask=None):
    tm = np.isin(ctx.cv, R.TARGETS)
    m = tm if img_mask is None else (tm & img_mask)
    full = ctx.corrects(R._set_id(set(U)))[m].mean()
    return {u: (full - ctx.corrects(R._set_id(set(U) - {u}))[m].mean()) * 100 for u in U}


def part_depth_mm(root, seeds, data_dir, dev, out):
    res = {}
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        g = greedy_drop(ctx)
        orders = {'depth (앞 블록부터 되돌림)': U[:], 'greedy': order_of(g)}
        for k, v in mm_variants(ctx).items():
            orders[f'diffract_{k}'] = order_of(v)
        row = {}
        for name, seq in orders.items():
            d, a, b = auc_diff(ctx, seq)
            row[name] = {'order': seq, 'auc_diff': d, 'asc': a, 'desc': b,
                         'spearman_vs_greedy': R._spearman([seq.index(u) for u in U], [g[u] for u in U])}
            print(f'[s{s}] {name:34s} 점수 {d:+.2f} | 정답과 일치 {row[name]["spearman_vs_greedy"]:+.2f} | 순서 {seq}', flush=True)
        res[s] = row
        save(out, 'depth_mm', res)


def part_split(root, seeds, data_dir, dev, out):
    res = {}
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        cells = make_cells(ctx.cv)
        half = [np.zeros(len(ctx.cv), bool), np.zeros(len(ctx.cv), bool)]
        for h in (0, 1):
            for gidx in range(G.N_COARSE):
                half[h][cells[h * G.N_COARSE + gidx]] = True
        row = {}
        for a, b in ((0, 1), (1, 0)):
            g_in = greedy_drop(ctx, half[b])
            g_out = greedy_drop(ctx, half[a])
            dif = order_of({u: ctx.scores[u]['diffract'] for u in U})
            r = {}
            for name, seq in (('greedy_같은반', order_of(g_in)), ('greedy_다른반', order_of(g_out)), ('diffract', dif)):
                d, _, _ = auc_diff(ctx, seq, half[b])
                r[name] = {'order': seq, 'auc_diff': d}
            row[f'순서{a}_평가{b}'] = r
            print(f'[s{s}] 평가 반 {b}: ' + ' | '.join(f'{k} {v["auc_diff"]:+.2f}' for k, v in r.items()), flush=True)
        res[s] = row
        save(out, 'split', res)


def keep_k_raw(ctx, unit, k):
    items = []
    for n in ctx.names[unit]:
        d = ctx.dw[n]
        for c in range(d.shape[0]) if d.dim() > 1 else range(d.numel()):
            items.append((n, c, d[c].numel() if d.dim() > 1 else 1))
    ch = lambda t, n, c: t[n][c].reshape(-1) if t[n].dim() > 1 else t[n].reshape(-1)[c:c + 1]
    s = torch.tensor([float(ch(ctx.dw, n, c).norm()) - float(ch(ctx.dp, n, c).norm()) for n, c, _ in items])
    order = torch.argsort(s, descending=True).tolist()
    masks = {n: torch.zeros_like(ctx.dw[n], dtype=torch.bool) for n in ctx.names[unit]}
    left = k
    for i in order:
        n, c, size = items[i]
        take = min(size, left)
        m = masks[n]
        if m.dim() > 1 and take < size:
            m[c].view(-1)[torch.argsort(ctx.dw[n][c].reshape(-1).abs(), descending=True)[:take]] = True
        elif m.dim() > 1:
            m[c].view(-1)[:take] = True
        else:
            m.view(-1)[c] = True
        left -= take
        if left == 0:
            break
    assert sum(int(m.sum()) for m in masks.values()) == k
    return {n: ctx.dw[n] * masks[n] for n in ctx.names[unit]}


def part_kraw(root, seeds, data_dir, dev, out):
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        for u in U:
            if ctx.scores[u]['params'] <= R.K_BUDGET:
                continue
            ctx.run(f'k{R.K_BUDGET}_diffractraw_{u}', R.compose(ctx.theta0, keep_k_raw(ctx, u, R.K_BUDGET)),
                    info={'unit': u, 'crit': 'diffract_raw'})


def batches_noaug(x, cfg, steps, seed, batch):
    g = torch.Generator(device=x.device).manual_seed(seed)
    mean = torch.tensor(cfg['mean'], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], device=x.device).view(1, 3, 1, 1)
    for _ in range(steps):
        idx = torch.randint(0, x.size(0), (batch,), device=x.device, generator=g)
        yield (x[idx].float() / 255 - mean) / std


def batches_imgaug(x, cfg, steps, seed, batch):
    g = torch.Generator(device=x.device).manual_seed(seed)
    mean = torch.tensor(cfg['mean'], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], device=x.device).view(1, 3, 1, 1)
    ar = torch.arange(32, device=x.device)
    for _ in range(steps):
        idx = torch.randint(0, x.size(0), (batch,), device=x.device, generator=g)
        xb = torch.nn.functional.pad(x[idx].float() / 255, (4, 4, 4, 4))
        dy = torch.randint(0, 9, (batch,), device=x.device, generator=g)
        dx = torch.randint(0, 9, (batch,), device=x.device, generator=g)
        rows = (dy[:, None] + ar)[:, None, :, None].expand(batch, 3, 32, 40)
        cols = (dx[:, None] + ar)[:, None, None, :].expand(batch, 3, 32, 32)
        xb = xb.gather(2, rows).gather(3, cols)
        flip = torch.rand(batch, device=x.device, generator=g) < 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        yield (xb - mean) / std


@torch.no_grad()
def recal(model, train, cfg, steps, mode, cumulative=True, reset=True, seed=G.DATA_SEED):
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    moms = [m.momentum for m in bns]
    for m in bns:
        if reset:
            m.reset_running_stats()
        m.momentum = None if cumulative else 0.1
    model.train()
    xt, yt, ct = train
    if mode == 'batchaug':
        gen = (xb for xb, _, _ in R._batches(xt, yt, ct, cfg, steps, seed, G.BATCH))
    elif mode == 'noaug':
        gen = batches_noaug(xt, cfg, steps, seed, G.BATCH)
    else:
        gen = batches_imgaug(xt, cfg, steps, seed, G.BATCH)
    for xb in gen:
        model(xb)
    for m, mom in zip(bns, moms):
        m.momentum = mom
    model.eval()


BN_VARIANTS = {
    'cum50_batchaug': dict(steps=50, mode='batchaug'),
    'cum352_batchaug': dict(steps=352, mode='batchaug'),
    'cum200_noaug': dict(steps=200, mode='noaug'),
    'cum352_noaug': dict(steps=352, mode='noaug'),
    'cum200_imgaug': dict(steps=200, mode='imgaug'),
    'cum352_imgaug': dict(steps=352, mode='imgaug'),
    'ema200_batchaug_keep': dict(steps=200, mode='batchaug', cumulative=False, reset=False),
}


def part_bn(root, seeds, data_dir, dev, out):
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        for model_name, sd in (('theta0', ctx.theta0), ('full_w', ctx.thetaw), ('units_all', None)):
            if sd is None:
                sd = R.compose(ctx.theta0, {k: ctx.dw[k] for u in U for k in ctx.names[u]})
            for vname, kw in BN_VARIANTS.items():
                ctx.run(f'bn_{model_name}_{vname}', sd,
                        recal=lambda m, kw=kw: recal(m, ctx.data['train'], ctx.cfg, **kw), info={'bn': vname})


def part_fcrows(root, seeds, data_dir, dev, out, n_rand=3):
    cmap = json.loads((Path(root) / 'splits/coarse_map.json').read_text(encoding='utf-8'))
    tgt = sorted(int(k) for k, v in cmap.items() if v in R.TARGETS)
    rest = [c for c in range(100) if c not in tgt]
    share = {}
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        def rows(cls):
            idx = torch.tensor(cls)
            kept = {}
            for n in ctx.names['fc']:
                m = torch.zeros_like(ctx.dw[n], dtype=torch.bool)
                m[idx] = True
                kept[n] = ctx.dw[n] * m
            return kept
        sq = sum(ctx.dw[n].pow(2).sum(dim=tuple(range(1, ctx.dw[n].dim()))) if ctx.dw[n].dim() > 1 else ctx.dw[n].pow(2)
                 for n in ctx.names['fc'])
        share[s] = round(float(sq[tgt].sum() / sq.sum()), 4)
        ctx.run('fcrow_target', R.compose(ctx.theta0, rows(tgt)), info={'rows': tgt})
        ctx.run('fcrow_other', R.compose(ctx.theta0, rows(rest)), info={'rows': rest})
        g = np.random.default_rng(1000 + s)
        for r in range(n_rand):
            pick = sorted(g.choice(rest, size=len(tgt), replace=False).tolist())
            ctx.run(f'fcrow_rand{r}', R.compose(ctx.theta0, rows(pick)), info={'rows': pick})
    save(out, 'fcrows_share', {'target_classes': tgt, 'target_share_of_fc_change': share})
    print('fc 변화 중 약한 범주 줄 비율', share, flush=True)


def part_nobn(root, seeds, data_dir, dev, out):
    models = {'one_fc': ['fc'], 'one_block7': ['block7'], 'one_block6': ['block6'],
              'set_b7-fc': ['block7', 'fc'], 'units_all': list(U)}
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        bn_keys = [k for k in ctx.theta0 if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
        for mname, keep in models.items():
            sd = R.compose(ctx.theta0, {k: ctx.dw[k] for u in keep for k in ctx.names[u]})
            ctx.run(f'nobn_{mname}_stats0', sd, recal=lambda m: None, info={'bn': 'theta0_stats'})
            sdw = dict(sd)
            for k in bn_keys:
                sdw[k] = ctx.thetaw[k].clone()
            ctx.run(f'nobn_{mname}_statsw', sdw, recal=lambda m: None, info={'bn': 'thetaw_stats'})


def part_extra(root, seeds, data_dir, dev, out):
    for s in seeds:
        ctx = Ctx(root, s, data_dir, dev, out)
        inside = {k for u in U for k in ctx.names[u]}
        extra = [k for k in ctx.dw if k not in inside]
        conv = [k for k in extra if k == 'conv1.weight']
        bn = [k for k in extra if k not in conv]
        late = [k for k in bn if k.startswith('layer4.')]
        sets = {'units_conv1': sorted(inside) + conv, 'units_bn': sorted(inside) + bn,
                'units_bn_layer4': sorted(inside) + late, 'only_conv1': conv, 'only_bn': bn}
        info = {'n_conv1': sum(ctx.dw[k].numel() for k in conv), 'n_bn': sum(ctx.dw[k].numel() for k in bn),
                'n_bn_layer4': sum(ctx.dw[k].numel() for k in late)}
        for name, keys in sets.items():
            ctx.run(f'extra_{name}', R.compose(ctx.theta0, {k: ctx.dw[k] for k in keys}), info=info)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--parts', nargs='+', default=['size', 'depth', 'split', 'kraw', 'bn'])
    ap.add_argument('--model', default='prune_ft', choices=list(R.MODELS))
    ap.add_argument('--targets', type=int, nargs='+', default=None)
    a = ap.parse_args()
    R.use_model(a.model, a.targets)
    dev = G.pick_device()
    for p in a.parts:
        print(f'===== {p} =====', flush=True)
        if p == 'size':
            part_size(a.root, a.seeds, a.out)
        elif p == 'depth':
            part_depth_mm(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'split':
            part_split(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'kraw':
            part_kraw(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'bn':
            part_bn(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'extra':
            part_extra(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'nobn':
            part_nobn(a.root, a.seeds, a.data_dir, dev, a.out)
        elif p == 'fcrows':
            part_fcrows(a.root, a.seeds, a.data_dir, dev, a.out)
