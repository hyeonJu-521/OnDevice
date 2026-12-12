import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

import src.rewind as R
from src import gt_setup as G
from src.block_ft import load_test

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


def _side(l0, l1, y, tm, tcls):
    ok_b = np.stack([(l0 + b * tcls).argmax(1) == y for b in GRID])
    p0 = ok_b[int(np.where(GRID == 0)[0][0])]
    ok = l1.argmax(1) == y
    oc_b = ok_b[:, ~tm].mean(1) * 100 - p0[~tm].mean() * 100
    return ok_b, p0, ok, oc_b, ok[~tm].mean() * 100 - p0[~tm].mean() * 100


def compare_test(v, t, yv, yt, tmv, tmt, tcls):
    ok_bv, p0v, okv, ocv, ov = _side(v[0], v[1], yv, tmv, tcls)
    ok_bt, p0t, okt, oct_, ot = _side(t[0], t[1], yt, tmt, tcls)
    j, jt = _pick(ocv, ov), _pick(oct_, ot)
    tg = lambda ok, p0: ok[tmt].mean() * 100 - p0[tmt].mean() * 100
    al = lambda ok, p0: ok.mean() * 100 - p0.mean() * 100
    tset = np.where(tcls)[0]
    wrong = lambda p: int(((~tmt) & np.isin(p, tset)).sum())
    return {'trained': [tg(okt, p0t), ot, al(okt, p0t)],
            'bias_valb': [tg(ok_bt[j], p0t), oct_[j], al(ok_bt[j], p0t)], 'b_val': float(GRID[j]),
            'bias_testb': [tg(ok_bt[jt], p0t), oct_[jt], al(ok_bt[jt], p0t)], 'b_test': float(GRID[jt]),
            'val_trained': [okv[tmv].mean() * 100 - p0v[tmv].mean() * 100, ov],
            'wrong_into_target': [wrong(t[0].argmax(1)), wrong(t[1].argmax(1)), wrong((t[0] + GRID[j] * tcls).argmax(1))],
            'corrects': okt[tmt], 'bias_corrects': ok_bt[j][tmt], 'bias_corrects_t': ok_bt[jt][tmt]}


def _summary_test(rows):
    ss = sorted(rows)
    rr = [rows[s] for s in ss]
    m = lambda k, i=0: [r[k][i] for r in rr]
    ms = lambda v: [round(float(np.mean(v)), 3), round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else 0.0]
    dl = lambda k: round(detection_limit(np.stack([r[k] for r in rr]), np.stack([r['corrects'] for r in rr])), 3)
    return {'seeds': ss,
            'trained': ms(m('trained')), 'trained_other': ms(m('trained', 1)), 'trained_all': ms(m('trained', 2)),
            'bias': ms(m('bias_valb')), 'bias_other': ms(m('bias_valb', 1)), 'bias_all': ms(m('bias_valb', 2)),
            'diff': ms([a - b for a, b in zip(m('trained'), m('bias_valb'))]),
            'diff_testb': ms([a - b for a, b in zip(m('trained'), m('bias_testb'))]),
            'detection_limit': dl('bias_corrects'), 'detection_limit_testb': dl('bias_corrects_t'),
            'wrong_into_target': np.mean([r['wrong_into_target'] for r in rr], 0).round(1).tolist(),
            'per_seed_diff': [round(a - b, 3) for a, b in zip(m('trained'), m('bias_valb'))],
            'per_seed': {s: {k: rows[s][k] for k in ('trained', 'bias_valb', 'b_val', 'bias_testb', 'b_test', 'val_trained')} for s in ss}}


def run_test(root, data_dir, device, out_dir, cache_dir):
    root = Path(root)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    dev = G.pick_device(device)
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    data = G.load_data(root, data_dir, dev)
    xv, yv, cv = data['val']
    xt, yt, ct = load_test(root, data_dir)
    yv = yv.cpu().numpy() if hasattr(yv, 'cpu') else np.asarray(yv)
    yt = yt.cpu().numpy() if hasattr(yt, 'cpu') else np.asarray(yt)
    cv, ct = np.asarray(cv), np.asarray(ct)
    f2c = np.zeros(100, int)
    f2c[yv] = cv
    res = {}
    for tag, targets, seeds in (('prune_ft', None, (1, 2, 3, 4, 5)), ('prune_kd', None, (1, 2, 3)),
                                ('prune_kd', (0, 15, 16), (1, 2, 3))):
        R.TARGETS = (15, 8, 12)
        R.use_model(tag, targets)
        T = R.TARGETS
        tcls = np.isin(f2c, T).astype(np.float32)
        per = {'full_w': {}, 'fc': {}}
        for s in seeds:
            f = cache / f'{R.NAME}_s{s}.npz'
            if f.exists():
                L = dict(np.load(f))
            else:
                theta0 = R._state(root, R.START.format(s=s))
                thetaw = R._state(root, R.WEIGHTED.format(s=s))
                model = G.load_model(root / 'checkpoints' / f'{R.START.format(s=s)}.pt', dev)
                names = R.unit_names(model)
                params = {n for n, _ in model.named_parameters()}
                dw = {k: (thetaw[k] - theta0[k]).float() for k in params}
                sds = {'theta0': theta0, 'full_w': R.compose(theta0, dw),
                       'fc': R.compose(theta0, {k: dw[k] for k in names['fc']})}
                L = {}
                for nm, sd in sds.items():
                    model.load_state_dict(sd)
                    R.recalibrate_bn(model, data['train'], cfg, R.RECAL_STEPS)
                    L[nm + '_v'], L[nm + '_t'] = _logits(model, xv, dev), _logits(model, xt, dev)
                np.savez_compressed(f, **L)
            for m in per:
                per[m][s] = compare_test((L['theta0_v'], L[m + '_v']), (L['theta0_t'], L[m + '_t']),
                                         yv, yt, np.isin(cv, T), np.isin(ct, T), tcls)
            print(R.NAME, s, 'done', flush=True)
        for m in per:
            res[f'rewind/{R.NAME}/{m}'] = _summary_test(per[m])
    for mname, (ck, seeds) in BFT_MODELS.items():
        per = {}
        for s in seeds:
            d_run = root / BFT_DIR / f'{mname}_p07_s{s}'
            model = G.load_model(root / 'checkpoints' / f'{ck.format(s=s)}.pt', dev)
            model.eval()
            sd0 = {k: v.clone() for k, v in model.state_dict().items()}
            l0v, l0t = _logits(model, xv, dev), _logits(model, xt, dev)
            for jf in sorted(d_run.glob('*.json')):
                rid = jf.stem
                d = torch.load(d_run / f'{rid}_delta.pt', map_location='cpu')
                bn = torch.load(d_run / f'{rid}_bn.pt', map_location='cpu')
                zt = np.load(d_run / f'{rid}.npz')['test_corrects']
                sd = {k: v + d[k].to(v.device) if k in d else v for k, v in sd0.items()}
                sd.update({k: v.to(dev) for k, v in bn.items()})
                model.load_state_dict(sd)
                l1v, l1t = _logits(model, xv, dev), _logits(model, xt, dev)
                d0 = int(((l0t.argmax(1) == yt) != zt[0]).sum())
                d1 = int(((l1t.argmax(1) == yt) != zt[1]).sum())
                assert d0 <= 5 and d1 <= 20, (mname, s, rid, d0, d1)
                T = [int(x) for x in re.search(r'_t([\d-]+)_', rid).group(1).split('-')]
                r = compare_test((l0v, l1v), (l0t, l1t), yv, yt, np.isin(cv, T), np.isin(ct, T),
                                 np.isin(f2c, T).astype(np.float32))
                r['test_diff'] = [d0, d1]
                per.setdefault(rid, {})[s] = r
            print(mname, s, 'done', flush=True)
        for rid, rows in per.items():
            res[f'block_ft/{mname}/{rid}'] = _summary_test(rows)
            res[f'block_ft/{mname}/{rid}']['max_test_diff'] = max(max(r['test_diff']) for r in rows.values())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bias_test.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for k, v in res.items():
        if '_w1_' in k:
            continue
        print(f"{k}: 학습 {v['trained'][0]:+.2f}/{v['trained_other'][0]:+.2f} | 점수만 {v['bias'][0]:+.2f}/{v['bias_other'][0]:+.2f} "
              f"| 차이 {v['diff'][0]:+.2f} (검출 한계 {v['detection_limit']:.2f}) | 테스트 기준 {v['diff_testb'][0]:+.2f}")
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
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    if a.test:
        run_test(a.root, a.data_dir, a.device, a.out, a.cache + '_test')
    elif a.block_ft:
        run_block_ft(a.root, a.data_dir, a.device, a.out)
    else:
        R.use_model(a.model, a.targets)
        run(a.root, a.seeds, a.data_dir, a.device, a.out, a.cache)
