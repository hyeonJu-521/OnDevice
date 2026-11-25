"""indicators_k.py — C-04 보강: K 예산에 맞춘 지표(방법 1)와 짧은 학습 후 델타 지표(방법 2).

O1(약한 범주 기준 순위 ≠ 전체 기준 순위)이 단위 '전체' 노름으로는 성립하지 않아(구조가 순위를 정함) 지표 설계를 바꾼다.
이 변경은 O1을 본 뒤에 한 것이므로 기록·보고한다(정답 실험 전이라 예측의 공정성에는 문제 없음).

방법 1  topk_grad(PROJECT, 'prune_ft_s1')       [재학습 없음, GPU 권장]
  단위마다 '그래디언트 에너지가 큰 출력 채널부터 K개'(C-03 마스킹과 같은 채널 단위, 마지막 채널은 일부)를 골랐을 때
  그 K개의 그래디언트 노름. 정답 실험이 '단위마다 같은 K개만 학습'하므로 같은 조건으로 잰다.
방법 2  short_delta(PROJECT, 'prune_ft_s1')     [짧은 학습 22회, GPU 필수]
  상위범주 g를 가중한 짧은 FT(20회) + 일반 짧은 FT(1회) + 순서만 바꾼 일반 짧은 FT(1회, 노이즈 기준)를 하고,
  실제로 생긴 델타를 단위·K 기준으로 잰다. '목표 변화 − 기준 변화'(가중 − 일반)는 문서의 Diffract 순위 기준과 같은 꼴.
  ※ 엄밀히는 '학습 전'이 아니라 '짧은 탐색 학습 후' 예측이다. 탐색 비용(스텝 수)을 함께 보고한다.
결과 보는 법 (3줄을 같이 본다): ① 범주 g 기준 대 전체(일반) 기준 순위 상관, ② 안정성, ③ 서로 다른 범주끼리 상관.
  ①이 낮고 ②가 높고 ③이 낮아야 '범주마다 다른 단위를 가리킨다'.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .indicators import N_COARSE, DEPTH, load_val, make_cells
from .units import build_units, k_rule, unit_of

# 방법 2 설정 [임의] — D의 정답 실험 설정(학습률·에폭)이 정해지면 맞춘다
SHORT_STEPS = 200        # [임의] 짧은 FT 스텝 수 (배치 128 → 25,600장 ≈ 학습셋의 0.57에폭)
SHORT_LR = 0.01          # [임의] 수렴한 모델을 조금만 움직이는 값 (문서 D의 후보 0.01, 0.001 중 큰 쪽)
WEAK_WEIGHT = 4.0        # [임의] 가중 FT에서 상위범주 g 이미지의 손실 가중치 (예전 계획의 2~5배 범위)
DATA_SEED = 0            # [임의] 배치 순서 난수. 모든 범주 실행이 같은 순서를 써서 가중치 차이만 남게 한다(짝지은 비교)
NOISE_SEED = 1           # [임의] 노이즈 기준용 일반 FT의 배치 순서
N_NULL = 200             # [임의] O1 비교용 무작위 상위범주 묶음 수 (약한 범주와 같은 개수로 뽑음)
NULL_SEED = 0            # [임의] 무작위 묶음 난수 시드


# ----------------------------------------------------------------------------- 공통: 단위·K 에너지
def _unit_params(model):
    """단위 이름 → 그 단위의 파라미터 이름 목록 (units.py 순서)."""
    units = [u['name'] for u in build_units(model.width)[0]]
    out = {u: [] for u in units}
    for n, _ in model.named_parameters():
        out[unit_of(n)].append(n)
    return units, out


def topk_energy(vec, names, k):
    """vec: {파라미터 이름: 텐서}. 출력 채널(1차원 텐서는 원소) 단위로 제곱합이 큰 순서로 k개를 채운 뒤 그 제곱합.
    마지막 채널은 그 안에서 큰 원소부터 일부만 넣는다(C-03의 'K 정확히 맞추기'와 같은 규칙)."""
    rows = []
    for n in names:
        v = vec[n]
        rows += list(v.reshape(v.shape[0], -1)) if v.dim() > 1 else list(v.reshape(-1, 1))
    energy = torch.stack([r.pow(2).sum() for r in rows])
    order = torch.argsort(energy, descending=True)
    total, left = 0.0, k
    for i in order.tolist():
        r = rows[i]
        if r.numel() <= left:
            total += energy[i].item(); left -= r.numel()
        else:
            total += torch.sort(r.pow(2), descending=True).values[:left].sum().item(); left = 0
        if left == 0:
            break
    return total


def _measure(vec, units, uparams, sizes, ks):
    """단위별 {'full': 노름, K: K개 노름}. K보다 작은 단위는 해당 K에서 NaN."""
    res = {'full': np.array([np.sqrt(sum(vec[n].pow(2).sum().item() for n in uparams[u])) for u in units])}
    for k in ks:
        res[k] = np.array([np.sqrt(topk_energy(vec, uparams[u], k)) if sizes[u] >= k else np.nan for u in units])
    return res


def _rho(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    from scipy.stats import spearmanr
    return float(spearmanr(a[ok], b[ok]).statistic)


def _report(title, units, per_g, ref, stab, extra=None):
    """per_g: [20개 범주 값], ref: 비교 기준(전체/일반), stab: 안정성 상관 목록."""
    f = lambda r: f'최소 {np.nanmin(r):.3f} | 중앙 {np.nanmedian(r):.3f} | 최대 {np.nanmax(r):.3f}'
    d_ok = np.array([u in DEPTH for u in units])
    depth = np.array([DEPTH.get(u, np.nan) for u in units], dtype=float)
    r_ref = [_rho(v, ref) for v in per_g]
    pair = [_rho(per_g[a], per_g[b]) for a in range(len(per_g)) for b in range(a + 1, len(per_g))]
    r_dep = [_rho(np.where(d_ok, v, np.nan), depth) for v in per_g]
    bad = [g for g, v in enumerate(per_g) if np.all(np.isnan(v))]
    if bad:                                                        # 값이 전부 NaN이면 학습 발산 또는 K가 모든 단위보다 큼
        raise ValueError(f'{title}: 범주 {bad}의 값이 전부 NaN (델타·그래디언트에 NaN이 있거나 K가 모든 단위보다 큼)')
    tops = [units[int(np.nanargmax(v))] for v in per_g]
    print(f'--- {title} (비교 단위 {int((~np.isnan(ref)).sum())}개) ---')
    print('  ① 범주 g 기준 대 기준 순위 :', f(r_ref))
    print('  ② 안정성                  :', f(stab))
    print('  ③ 서로 다른 범주끼리      :', f(pair))
    print('  깊이순과의 상관           :', f(r_dep))
    print('  1위 단위 (범주별)         :', {u: tops.count(u) for u in sorted(set(tops))})
    if extra:
        print('  ' + extra)
    return dict(ref=r_ref, stab=list(stab), pair=pair, depth=r_dep, top=tops, units=list(units),
                values=[[None if np.isnan(a) else float(a) for a in v] for v in per_g])   # 범주별 단위 값 (방법 비교용)


# ----------------------------------------------------------------------------- 방법 1: K 기준 그래디언트
def _cell_grads_train(model, x, y, cells, device, batch=125, seed=0):
    """BN을 학습 모드(배치 통계, running 통계는 고정)로 두고 칸별 평균 손실의 그래디언트를 구한다.
    한 상위범주만 모은 배치는 BN 통계가 치우치므로, 검증 이미지를 섞은 배치(시드 고정)로 순전파하고
    각 칸의 이미지에만 손실 가중치를 준다(방법 2의 가중 FT와 같은 조건)."""
    n_cells = len(cells)
    cell_of = np.full(len(y), -1)
    for c, ids in enumerate(cells):
        cell_of[ids] = c
    cnt = np.array([len(c) for c in cells], dtype=float)
    used = np.random.default_rng(seed).permutation(np.concatenate(cells))
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    acc = [[torch.zeros_like(p) for p in params] for _ in range(n_cells)]
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.momentum = 0.0
    for s in range(0, len(used), batch):
        b = used[s:s + batch]
        ce = F.cross_entropy(model(x[b].to(device)), y[b].to(device), reduction='none')
        cb = cell_of[b]
        present = np.unique(cb)
        for j, c in enumerate(present):
            w = torch.tensor((cb == c) / cnt[c], dtype=ce.dtype, device=device)
            gs = torch.autograd.grad((ce * w).sum(), params, retain_graph=j < len(present) - 1)
            for a, g_ in zip(acc[c], gs):
                a += g_
    model.load_state_dict(saved)                                   # 버퍼(횟수 포함)를 원래대로
    model.eval()
    return [{n: a.detach().cpu() for n, a in zip(names, cell)} for cell in acc]

def topk_grad(root, model_name, data_dir=None, device=None, ks=None, weak=None, bn_mode='train'):
    """weak: B가 정한 약한 상위범주 번호 목록. 주면 O1(약한 묶음 기준 대 전체 기준 순위 상관)도 출력·저장.
    bn_mode: 'train'(기본) = BN 배치 통계·running 통계 고정 → 방법 2·정답 실험(C-03 마스킹)과 같은 조건
             'eval' = 기존 방식(평가 모드). running_var≈0 채널이 증폭될 수 있음 → 비교용으로만 [임의]"""
    from .train import model_from_checkpoint
    root = Path(root)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, _ = model_from_checkpoint(root / 'checkpoints' / f'{model_name}.pt', device)
    model.eval()
    x, y, coarse = load_val(root, data_dir)
    cells = make_cells(coarse)
    units, uparams = _unit_params(model)
    sizes = {u['name']: u['params'] for u in build_units(model.width)[0]}
    ks = ks or k_rule(model.width)                                # 기본: 폭에 맞는 문서 규칙 K
    print(f'모델 {model_name}: 폭 {model.width}, K 후보 {ks}')
    if bn_mode == 'train':
        cell_g = _cell_grads_train(model, x, y, cells, device)
    else:
        cell_g = []                                             # 칸(40개)별 평균 손실 그래디언트 (CPU에 보관, 약 0.45GB)
        for ids in cells:
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[ids].to(device)), y[ids].to(device)).backward()
            cell_g.append({n: p.grad.detach().cpu().clone() for n, p in model.named_parameters()})
    cnt = np.array([len(c) for c in cells])

    def grad_of(groups, halves=(0, 1)):
        cs = [h * N_COARSE + g for h in halves for g in groups]
        w = cnt[cs] / cnt[cs].sum()
        return {n: sum(wi * cell_g[c][n] for wi, c in zip(w, cs)) for n in cell_g[0]}

    allg = range(N_COARSE)
    ref = {h: _measure(grad_of(allg, hv), units, uparams, sizes, ks) for h, hv in (('all', (0, 1)), (0, (0,)), (1, (1,)))}
    per = {hv: [_measure(grad_of([g], hv), units, uparams, sizes, ks) for g in allg] for hv in ((0, 1), (0,), (1,))}
    print(f'===== 방법 1: K 기준 그래디언트 ({model_name}, 검증셋, BN {bn_mode} 모드) =====')
    out = {}
    for key in ['full'] + list(ks):
        title = '단위 전체 노름(기존)' if key == 'full' else f'K={key:,} (그래디언트 큰 채널부터 K개)'
        stab = [_rho(per[(0,)][g][key], per[(1,)][g][key]) for g in allg]
        out[str(key)] = _report(title, units, [p[key] for p in per[(0, 1)]], ref['all'][key], stab)
    if weak:
        weak = [int(g) for g in weak]
        rest = [g for g in allg if g not in weak]
        W = {hv: _measure(grad_of(weak, hv), units, uparams, sizes, ks) for hv in ((0, 1), (0,), (1,))}
        Rm = _measure(grad_of(rest), units, uparams, sizes, ks)
        rng = np.random.default_rng(NULL_SEED)                     # 무작위 묶음(같은 개수) 대 나머지 → 비교 분포
        null = {str(k): [] for k in ['full'] + list(ks)}
        for _ in range(N_NULL):
            b = sorted(rng.choice(N_COARSE, len(weak), replace=False).tolist())
            mb = _measure(grad_of(b), units, uparams, sizes, ks)
            mc = _measure(grad_of([g for g in allg if g not in b]), units, uparams, sizes, ks)
            for k in ['full'] + list(ks):
                null[str(k)].append(_rho(mb[k], mc[k]))
        out['O1'] = {'weak': weak}
        print(f'===== O1: 약한 상위범주 {weak} 묶음 (문서 기준: 0.8 미만이면 자명하지 않음) =====')
        print(f'  [보완] 약한 묶음 대 나머지 {len(rest)}개 묶음, 무작위 {len(weak)}개 묶음 {N_NULL}회와 비교 (백분위가 낮을수록 약한 범주가 특히 다름)')
        for key in ['full'] + list(ks):
            r1 = _rho(W[(0, 1)][key], ref['all'][key]); st = _rho(W[(0,)][key], W[(1,)][key])
            r2 = _rho(W[(0, 1)][key], Rm[key])
            nl = np.array(null[str(key)]); pct = float(np.mean(nl <= r2))
            out['O1'][str(key)] = {'rho_weak_vs_all': r1, 'stability_weak': st, 'rho_weak_vs_rest': r2,
                                   'null_median': float(np.median(nl)), 'null_percentile': pct}
            lab = '단위 전체' if key == 'full' else f'K={key:,}'
            print(f"  {lab}: 대 전체 {r1:.3f} | 안정성 {st:.3f} | 대 나머지 {r2:.3f} "
                  f"(무작위 묶음 중앙 {np.median(nl):.3f}, 백분위 {100 * pct:.0f}%)")
    path = root / 'indicators' / f'topk_grad_{model_name}{"" if bn_mode == "train" else "_evalbn"}.json'   # [임의]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    model.zero_grad(set_to_none=True)
    return out


# ----------------------------------------------------------------------------- 방법 2: 짧은 학습 후 델타
def _load_train(root, data_dir, device):
    """A의 split_v1.npz 학습 인덱스로 학습 이미지(uint8, device)·fine 라벨·상위범주 라벨."""
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / 'data'
    with np.load(root / 'splits/split_v1.npz') as z:
        idx = z['train_idx']
    with open(data_dir / 'cifar-100-python/train', 'rb') as f:
        raw = pickle.load(f, encoding='bytes')
    x = torch.from_numpy(raw[b'data'][idx].reshape(-1, 3, 32, 32)).to(device)
    y = torch.tensor(np.asarray(raw[b'fine_labels'])[idx], device=device)
    c = torch.tensor(np.asarray(raw[b'coarse_labels'])[idx], device=device)
    return x, y, c


def _batches(x, y, c, cfg, steps, seed, batch=128):
    """A와 같은 증강(padding 4 random crop + 좌우 반전)을 GPU에서. 시드가 같으면 배치 순서·증강이 같다."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    mean = torch.tensor(cfg['mean'], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std'], device=x.device).view(1, 3, 1, 1)
    n = x.size(0)
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), device=x.device, generator=g)
        xb = F.pad(x[idx].float() / 255, (4, 4, 4, 4))
        dy, dx = torch.randint(0, 9, (2,), generator=g, device=x.device).tolist()
        xb = xb[:, :, dy:dy + 32, dx:dx + 32]                       # [임의] 배치 단위 crop 위치 (속도용 단순화)
        if torch.rand(1, generator=g, device=x.device).item() < 0.5:
            xb = xb.flip(3)
        yield (xb - mean) / std, y[idx], c[idx]


def _short_ft(model, base_state, x, y, c, cfg, weak_g, seed, steps):
    """base 상태에서 짧은 FT 후 델타 {이름: θ_후 − θ_전}. BN 통계는 고정(C-03 마스킹 학습과 같은 조건)."""
    model.load_state_dict(base_state)
    model.train()                                                  # BN은 배치 통계로 정규화하되 running 통계는 고정(momentum=0)
    for mod in model.modules():                                    # (eval 모드 학습은 running_var≈0 채널에서 발산해 NaN)
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.momentum = 0.0
    opt = torch.optim.SGD(model.parameters(), lr=SHORT_LR, momentum=cfg.get('momentum', 0.9),
                          weight_decay=cfg.get('weight_decay', 5e-4))
    for xb, yb, cb in _batches(x, y, c, cfg, steps, seed):
        loss = F.cross_entropy(model(xb), yb, reduction='none')
        if weak_g is not None:
            w = torch.where(cb == weak_g, WEAK_WEIGHT, 1.0)
            loss = (loss * w).sum() / w.sum()
        else:
            loss = loss.mean()
        if not torch.isfinite(loss):                               # 발산하면 즉시 멈추고 알린다
            raise FloatingPointError(f'짧은 FT 손실이 NaN/inf (가중 범주 {weak_g}, 시드 {seed}) → SHORT_LR을 낮춰야 함')
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return {n: (p.detach() - base_state[n]).cpu() for n, p in model.named_parameters()}


def short_delta(root, model_name, data_dir=None, device=None, ks=None, steps=SHORT_STEPS):
    from .train import model_from_checkpoint
    root = Path(root)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, _ = model_from_checkpoint(root / 'checkpoints' / f'{model_name}.pt', device)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    x, y, c = _load_train(root, data_dir, device)
    units, uparams = _unit_params(model)
    sizes = {u['name']: u['params'] for u in build_units(model.width)[0]}
    ks = ks or k_rule(model.width)
    plain = _short_ft(model, base_state, x, y, c, cfg, None, DATA_SEED, steps)
    plain2 = _short_ft(model, base_state, x, y, c, cfg, None, NOISE_SEED, steps)     # 배치 순서만 다름
    weighted = []
    for g in range(N_COARSE):
        weighted.append(_short_ft(model, base_state, x, y, c, cfg, g, DATA_SEED, steps))
        print(f'  짧은 FT 범주 {g + 1}/{N_COARSE} 완료', end='\r')
    model.load_state_dict(base_state)
    m = lambda d: _measure(d, units, uparams, sizes, ks)
    M_plain, M_plain2 = m(plain), m(plain2)
    M_w = [m(d) for d in weighted]
    M_diff = [m({n: weighted[g][n] - plain[n] for n in plain}) for g in range(N_COARSE)]   # 목표 − 기준 (Diffract 꼴)
    print(f'\n===== 방법 2: 짧은 FT 후 델타 ({model_name}, {steps}스텝, lr {SHORT_LR}, 가중 {WEAK_WEIGHT}배) =====')
    out = {}
    for key in ['full'] + list(ks):
        lab = '단위 전체' if key == 'full' else f'K={key:,}'
        noise = _rho(M_plain[key], M_plain2[key])
        stab = [noise] * N_COARSE                                   # 안정성 = 배치 순서만 바꾼 일반 FT끼리
        out[f'weighted_{key}'] = _report(f'{lab} | 가중 FT 델타 대 일반 FT 델타', units, [w[key] for w in M_w],
                                         M_plain[key], stab, extra=f'(②는 배치 순서만 바꾼 일반 FT 두 번의 순위 상관 {noise:.3f})')
        out[f'diff_{key}'] = _report(f'{lab} | (가중 − 일반) 델타 대 일반 FT 델타', units, [d[key] for d in M_diff],
                                     M_plain[key], stab)
    path = root / 'indicators' / f'short_delta_{model_name}.json'     # [임의]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


# ----------------------------------------------------------------------------- 방법 1 대 방법 2
def compare_methods(root, model_name):
    """학습 전 그래디언트(방법 1) 순위가 짧은 학습 후 실제 델타(방법 2) 순위를 얼마나 맞히는가 (범주별, K별).
    두 방법 모두 BN 학습 모드로 잰 결과(topk_grad_{모델}.json, short_delta_{모델}.json)를 쓴다."""
    root = Path(root) / 'indicators'
    m1 = json.loads((root / f'topk_grad_{model_name}.json').read_text(encoding='utf-8'))
    m2 = json.loads((root / f'short_delta_{model_name}.json').read_text(encoding='utf-8'))
    f = lambda r: f'최소 {np.nanmin(r):.3f} | 중앙 {np.nanmedian(r):.3f} | 최대 {np.nanmax(r):.3f}'
    print(f'===== 방법 1(학습 전 그래디언트) 대 방법 2(짧은 학습 델타) 순위 일치 ({model_name}, 20개 범주) =====')
    out = {}
    for key in [k for k in m1 if k != 'O1']:
        for kind in ('weighted', 'diff'):
            k2 = f'{kind}_{key}'
            if k2 not in m2 or 'values' not in m1[key] or 'values' not in m2[k2]:
                continue
            a = [np.array(v, dtype=float) for v in m1[key]['values']]
            b = [np.array(v, dtype=float) for v in m2[k2]['values']]
            rho = [_rho(x, z) for x, z in zip(a, b)]
            hit = sum(int(np.nanargmax(x) == np.nanargmax(z)) for x, z in zip(a, b))
            lab = ('단위 전체' if key == 'full' else f'K={int(key):,}') + (' | 가중 델타' if kind == 'weighted' else ' | (가중−일반) 델타')
            print(f'  {lab:28s} 순위 상관 {f(rho)} | 1위 일치 {hit}/20')
            out[k2] = dict(rho=rho, top1_hit=hit)
    (root / f'method1_vs_2_{model_name}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out
