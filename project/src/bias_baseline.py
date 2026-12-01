import argparse
import json
import math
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
    a = p.parse_args()
    R.use_model(a.model, a.targets)
    run(a.root, a.seeds, a.data_dir, a.device, a.out, a.cache)
