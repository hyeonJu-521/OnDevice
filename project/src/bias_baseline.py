import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

import src.rewind as R
from src import gt_setup as G

GRID = np.round(np.arange(-3, 10.001, 0.02), 3)
LEVELS = (-0.5, -1.0, -1.5, -2.0)
N_SPLIT = 20


def dump_logits(root, seed, data, cfg, dev, cache):
    f = cache / f'{R.NAME}_s{seed}.npz'
    if f.exists():
        return dict(np.load(f))
    theta0 = R._state(root, R.START.format(s=seed))
    thetaw = R._state(root, R.WEIGHTED.format(s=seed))
    model = G.load_model(root / 'checkpoints' / f'{R.START.format(s=seed)}.pt', dev)
    names = R.unit_names(model)
    params = {n for n, _ in model.named_parameters()}
    dw = {k: (thetaw[k] - theta0[k]).float() for k in params}
    sds = {'theta0': theta0, 'full_w': R.compose(theta0, dw),
           'fc': R.compose(theta0, {k: dw[k] for k in names['fc']})}
    xv, yv, _ = data['val']
    out = {}
    for nm, sd in sds.items():
        model.load_state_dict(sd)
        R.recalibrate_bn(model, data['train'], cfg, R.RECAL_STEPS)
        with torch.no_grad():
            out[nm] = torch.cat([model(xv[i:i + 1000].to(dev)).cpu()
                                 for i in range(0, len(yv), 1000)]).numpy().astype(np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def detection_limit(a, b):
    m = (np.asarray(b, float) - np.asarray(a, float)).mean(0)
    return 2 * math.sqrt((m ** 2).mean() / m.size) * 100


def analyze_seed(lg, y, tm, tcls):
    tset = np.where(tcls)[0]
    ok_b = np.stack([(lg['theta0'] + b * tcls).argmax(1) == y for b in GRID])
    i0 = int(np.where(GRID == 0)[0][0])
    p0 = ok_b[i0]
    base_t, base_o, base_a = p0[tm].mean() * 100, p0[~tm].mean() * 100, p0.mean() * 100
    oc_b = ok_b[:, ~tm].mean(1) * 100 - base_o
    tg_b = ok_b[:, tm].mean(1) * 100 - base_t
    res = {}
    for m in ('full_w', 'fc'):
        pm = lg[m].argmax(1)
        ok = pm == y
        t, o, a = ok[tm].mean() * 100 - base_t, ok[~tm].mean() * 100 - base_o, ok.mean() * 100 - base_a
        j = max(i for i in range(len(GRID)) if GRID[i] >= 0 and oc_b[i] >= o)
        pb = (lg['theta0'] + GRID[j] * tcls).argmax(1)
        front = {}
        ok_m = np.stack([(lg[m] + b * tcls).argmax(1) == y for b in GRID])
        oc_m = ok_m[:, ~tm].mean(1) * 100 - base_o
        tg_m = ok_m[:, tm].mean(1) * 100 - base_t
        for lv in LEVELS:
            front[str(lv)] = {'bias_only': float(tg_b[oc_b >= lv].max()), 'trained_bias': float(tg_m[oc_m >= lv].max())}
        res[m] = {'trained': [t, o, a], 'bias': [float(tg_b[j]), float(oc_b[j]), float(ok_b[j].mean() * 100 - base_a)],
                  'b': float(GRID[j]), 'frontier': front,
                  'wrong_into_target': [int(((~tm) & np.isin(lg['theta0'].argmax(1), tset)).sum()),
                                        int(((~tm) & np.isin(pm, tset)).sum()), int(((~tm) & np.isin(pb, tset)).sum())],
                  'corrects': ok[tm], 'bias_corrects': ok_b[j][tm]}
        rng = np.random.default_rng(0)
        hs = []
        pos = np.where(GRID >= 0)[0]
        for _ in range(N_SPLIT):
            h = rng.random(len(y)) < 0.5
            mo, mt = ~tm & h, tm & ~h
            o_h = ok[mo].mean() - p0[mo].mean()
            oc_h = ok_b[pos][:, mo].mean(1) - p0[mo].mean()
            jj = pos[np.where(oc_h >= o_h)[0].max()]
            hs.append(((ok[mt].mean() - p0[mt].mean()) - (ok_b[jj, mt].mean() - p0[mt].mean())) * 100)
        res[m]['half_split_diff'] = float(np.mean(hs))
    return res


def run(root, seeds, data_dir, device, out_dir, cache_dir):
    root = Path(root)
    dev = G.pick_device(device)
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    data = G.load_data(root, data_dir, dev)
    _, yv, cv = data['val']
    y = yv.numpy() if hasattr(yv, 'numpy') else np.asarray(yv)
    c = np.asarray(cv)
    f2c = np.zeros(100, int)
    f2c[y] = c
    tcls = np.isin(f2c, R.TARGETS).astype(np.float32)
    tm = np.isin(c, R.TARGETS)
    per = {s: analyze_seed(dump_logits(root, s, data, cfg, dev, Path(cache_dir)), y, tm, tcls) for s in seeds}
    summary = {'model': R.NAME, 'targets': list(R.TARGETS), 'seeds': list(seeds)}
    for m in ('full_w', 'fc'):
        rows = [per[s][m] for s in seeds]
        summary[m] = {
            'trained': np.mean([r['trained'] for r in rows], 0).round(3).tolist(),
            'bias': np.mean([r['bias'] for r in rows], 0).round(3).tolist(),
            'diff': round(float(np.mean([r['trained'][0] - r['bias'][0] for r in rows])), 3),
            'detection_limit': round(detection_limit(np.stack([r['bias_corrects'] for r in rows]),
                                                     np.stack([r['corrects'] for r in rows])), 3),
            'half_split_diff': round(float(np.mean([r['half_split_diff'] for r in rows])), 3),
            'wrong_into_target': np.mean([r['wrong_into_target'] for r in rows], 0).round(1).tolist(),
            'frontier': {lv: {k: round(float(np.mean([r['frontier'][lv][k] for r in rows])), 3)
                              for k in ('bias_only', 'trained_bias')} for lv in rows[0]['frontier']},
            'per_seed': {s: {k: per[s][m][k] for k in ('trained', 'bias', 'b', 'half_split_diff')} for s in seeds},
        }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'bias_{R.NAME}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for m in ('full_w', 'fc'):
        s = summary[m]
        print(f"{R.NAME} {m}: 학습 {s['trained'][0]:+.2f}/{s['trained'][1]:+.2f} | 점수만 {s['bias'][0]:+.2f}/{s['bias'][1]:+.2f} "
              f"| 차이 {s['diff']:+.2f} (검출 한계 {s['detection_limit']:.2f}) | 절반 나눔 {s['half_split_diff']:+.2f}")
    return summary


BFT_DIR = 'results/block_ft'
BFT_MODELS = {'prune_ft': ('prune_ft_s{s}', (1, 2, 3, 4, 5)), 'prune_kd': ('prune_kd_s{s}', (1, 2, 3))}


def _logits(model, xv, dev):
    with torch.no_grad():
        return torch.cat([model(xv[i:i + 1000].to(dev)).cpu() for i in range(0, len(xv), 1000)]).numpy()


def _pick(oc, o):
    w = np.where(oc >= o - 1e-9)[0]
    return int(w.max()) if len(w) else int(oc.argmax())


def compare(l0, l1, y, tm, tcls):
    tset = np.where(tcls)[0]
    ok_b = np.stack([(l0 + b * tcls).argmax(1) == y for b in GRID])
    p0 = ok_b[int(np.where(GRID == 0)[0][0])]
    bt, bo, ba = p0[tm].mean() * 100, p0[~tm].mean() * 100, p0.mean() * 100
    oc_b = ok_b[:, ~tm].mean(1) * 100 - bo
    pm = l1.argmax(1)
    ok = pm == y
    t, o, a = ok[tm].mean() * 100 - bt, ok[~tm].mean() * 100 - bo, ok.mean() * 100 - ba
    j = _pick(oc_b, o)
    pb = (l0 + GRID[j] * tcls).argmax(1)
    rng = np.random.default_rng(0)
    hs = []
    for _ in range(N_SPLIT):
        h = rng.random(len(y)) < 0.5
        mo, mt = ~tm & h, tm & ~h
        jj = _pick(ok_b[:, mo].mean(1) - p0[mo].mean(), ok[mo].mean() - p0[mo].mean())
        hs.append((ok[mt].mean() - ok_b[jj, mt].mean()) * 100)
    wrong = lambda p: int(((~tm) & np.isin(p, tset)).sum())
    return {'trained': [t, o, a], 'bias': [ok_b[j][tm].mean() * 100 - bt, oc_b[j], ok_b[j].mean() * 100 - ba],
            'b': float(GRID[j]), 'half_split_diff': float(np.mean(hs)),
            'wrong_into_target': [wrong(l0.argmax(1)), wrong(pm), wrong(pb)],
            'corrects': ok[tm], 'bias_corrects': ok_b[j][tm]}


def run_block_ft(root, data_dir, device, out_dir):
    root = Path(root)
    dev = G.pick_device(device)
    data = G.load_data(root, data_dir, dev)
    xv, yv, cv = data['val']
    y = yv.cpu().numpy() if hasattr(yv, 'cpu') else np.asarray(yv)
    c = np.asarray(cv)
    f2c = np.zeros(100, int)
    f2c[y] = c
    res = {}
    for mname, (ck, seeds) in BFT_MODELS.items():
        per = {}
        for s in seeds:
            d_run = root / BFT_DIR / f'{mname}_p07_s{s}'
            model = G.load_model(root / 'checkpoints' / f'{ck.format(s=s)}.pt', dev)
            model.eval()
            sd0 = {k: v.clone() for k, v in model.state_dict().items()}
            l0 = _logits(model, xv, dev)
            for f in sorted(d_run.glob('*.json')):
                rid = f.stem
                d = torch.load(d_run / f'{rid}_delta.pt', map_location='cpu')
                bn = torch.load(d_run / f'{rid}_bn.pt', map_location='cpu')
                z = np.load(d_run / f'{rid}.npz')['corrects']
                sd = {k: v + d[k].to(v.device) if k in d else v for k, v in sd0.items()}
                sd.update({k: v.to(dev) for k, v in bn.items()})
                model.load_state_dict(sd)
                l1 = _logits(model, xv, dev)
                diff0 = int(((l0.argmax(1) == y) != z[0]).sum())
                assert diff0 <= 5, (mname, s, rid, diff0)
                T = [int(t) for t in re.search(r'_t([\d-]+)_', rid).group(1).split('-')]
                r = compare(l0, l1, y, np.isin(c, T), np.isin(f2c, T).astype(np.float32))
                r['match'] = float(((l1.argmax(1) == y) == z[-1]).mean())
                r['start_diff'] = diff0
                per.setdefault(rid, {})[s] = r
        for rid, rows in per.items():
            ss = sorted(rows)
            R = [rows[s] for s in ss]
            res[f'{mname}/{rid}'] = {
                'seeds': ss,
                'trained': np.mean([r['trained'] for r in R], 0).round(3).tolist(),
                'bias': np.mean([r['bias'] for r in R], 0).round(3).tolist(),
                'diff': round(float(np.mean([r['trained'][0] - r['bias'][0] for r in R])), 3),
                'detection_limit': round(detection_limit(np.stack([r['bias_corrects'] for r in R]),
                                                         np.stack([r['corrects'] for r in R])), 3),
                'half_split_diff': round(float(np.mean([r['half_split_diff'] for r in R])), 3),
                'wrong_into_target': np.mean([r['wrong_into_target'] for r in R], 0).round(1).tolist(),
                'min_match': round(min(r['match'] for r in R), 4),
                'max_start_diff': max(r['start_diff'] for r in R),
                'per_seed': {s: {k: rows[s][k] for k in ('trained', 'bias', 'b', 'half_split_diff')} for s in ss},
            }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bias_block_ft.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for k, v in res.items():
        print(f"{k}: 학습 {v['trained'][0]:+.2f}/{v['trained'][1]:+.2f} | 점수만 {v['bias'][0]:+.2f} "
              f"| 차이 {v['diff']:+.2f} (검출 한계 {v['detection_limit']:.2f}) | 절반 나눔 {v['half_split_diff']:+.2f}")
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--data-dir', default=None)
    p.add_argument('--device', default=None)
    p.add_argument('--model', default='prune_ft', choices=list(R.MODELS))
    p.add_argument('--targets', type=int, nargs='+', default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--out', default='results/rewind/bias')
    p.add_argument('--cache', default='logits/rewind_bias')
    p.add_argument('--block-ft', action='store_true')
    a = p.parse_args()
    if a.block_ft:
        run_block_ft(a.root, a.data_dir, a.device, a.out)
    else:
        R.use_model(a.model, a.targets)
        run(a.root, a.seeds, a.data_dir, a.device, a.out, a.cache)
