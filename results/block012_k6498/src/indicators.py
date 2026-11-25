"""indicators.py — C-04: 학습 전 지표(단위별 그래디언트 노름·피셔)와 관찰 O1.

실행 (GPU 권장, T4 기준 수 분 추정 / CPU도 가능하지만 느림):
    from src import indicators as I
    I.run(PROJECT, 'prune_ft_s1')            # 체크포인트 → indicators/raw_prune_ft_s1.npz + 요약 csv + O1
    I.run(PROJECT, 'prune_kd_s1')
    I.summarize(PROJECT, 'prune_ft_s1', weak=[3, 11])   # B의 약한 상위범주 번호가 오면 '재계산 없이' 다시 요약
- 검증셋만 사용(테스트셋은 읽지 않음) [문서]. 모델은 eval 모드(BN 통계 고정) → C-03 마스킹 학습과 같은 조건.
- B 결과와 무관하게 계산한다: 상위범주(20) × 검증셋 절반(2) = 40칸마다 그래디언트를 구해 단위별 내적표(Gram)로 저장.
  어떤 상위범주 묶음이든 그 묶음 평균 손실의 그래디언트 노름 = √(wᵀGw)로 정확히 다시 계산된다(재학습·재계산 불필요).
- 그래디언트 노름 = ‖∂(평균 CE)/∂θ_단위‖₂ ,  피셔 = 이미지별 그래디언트 제곱합의 평균(단위 안 합) [문서: 제곱 그래디언트 평균]
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .units import build_units, unit_of

N_COARSE = 20          # [문서] 상위범주 20개
HALF_SEED = 0          # [임의] 검증셋을 상위범주마다 반으로 나누는 난수 시드 (지표 안정성 확인용, 문서: 검증셋을 반으로 나눠 비교)
FISHER_CHUNK = 25      # [임의] 이미지별 그래디언트를 한 번에 계산할 장 수 (GPU 메모리 약 0.3GB)
# [문서] 2-5 ③ 판단 기준
O1_THRESHOLD = 0.8     # 약한 범주 기준 대 전체 기준 순위 상관이 이보다 낮으면 '자명하지 않음'
DEPTH_THRESHOLD = 0.9  # 지표 순위 대 깊이순 상관이 이 이상이면 '깊이와 같은 정보'
STABLE_THRESHOLD = 0.9 # 검증셋 절반끼리 순위 상관이 이 이상이면 지표 자체가 안정
DEPTH = {'stem': 0, **{f'block{i}': i + 1 for i in range(8)}, 'fc': 9}   # [임의] BN은 모든 깊이에 걸쳐 있어 깊이 비교에서 제외


# ----------------------------------------------------------------------------- 데이터
def load_val(root, data_dir=None):
    """A의 분할 파일 순서 그대로 검증 이미지(정규화)·라벨·상위범주. data_dir: cifar-100-python 폴더가 들어 있는 경로."""
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / 'data'
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    idx = np.load(root / 'splits/val_indices.npy')
    y = np.load(root / 'splits/val_labels.npy')
    coarse = np.load(root / 'splits/val_coarse_labels.npy')
    with open(data_dir / 'cifar-100-python/train', 'rb') as f:
        raw = pickle.load(f, encoding='bytes')
    assert (np.asarray(raw[b'fine_labels'])[idx] == y).all(), 'val_labels.npy와 원본 라벨 불일치 (분할 파일 확인)'
    x = torch.from_numpy(raw[b'data'][idx].reshape(-1, 3, 32, 32)).float() / 255
    mean = torch.tensor(cfg['mean']).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std']).view(1, 3, 1, 1)
    return (x - mean) / std, torch.from_numpy(y).long(), coarse


def make_cells(coarse, max_per_cell=None, seed=HALF_SEED):
    """칸 c = 절반h*20 + 상위범주g → 이미지 인덱스 배열. 상위범주마다 250장을 무작위 125/125로 나눈다."""
    rng = np.random.default_rng(seed)
    cells = [None] * (2 * N_COARSE)
    for g in range(N_COARSE):
        ids = rng.permutation(np.flatnonzero(coarse == g))
        half = len(ids) // 2
        for h, part in enumerate((ids[:half], ids[half:])):
            cells[h * N_COARSE + g] = part[:max_per_cell] if max_per_cell else part
    return cells


# ----------------------------------------------------------------------------- 계산
def collect(model, x, y, cells, device):
    """칸별 그래디언트로 단위별 Gram(40×40)과 칸별 피셔(40×단위)를 계산."""
    from torch.func import functional_call, grad, vmap
    units = [u['name'] for u in build_units(model.width)[0]]
    model = model.to(device).eval()
    names = [n for n, _ in model.named_parameters()]
    of = {n: units.index(unit_of(n)) for n in names}
    n_cells, n_units = len(cells), len(units)
    vecs = [[None] * n_cells for _ in units]
    fisher = np.zeros((n_cells, n_units))
    params = {n: p.detach() for n, p in model.named_parameters()}
    buffers = {n: b.detach() for n, b in model.named_buffers()}

    def loss_one(p, xi, yi):
        return F.cross_entropy(functional_call(model, (p, buffers), (xi[None],)), yi[None])
    per_sample = vmap(grad(loss_one), in_dims=(None, 0, 0))

    for c, ids in enumerate(cells):
        xb, yb = x[ids].to(device), y[ids].to(device)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(xb), yb).backward()                 # 칸 평균 손실의 그래디언트
        flat = [[] for _ in units]
        for n, p in model.named_parameters():
            flat[of[n]].append(p.grad.reshape(-1))
        for u in range(n_units):
            vecs[u][c] = torch.cat(flat[u]).double()
        acc = np.zeros(n_units)
        for s in range(0, len(ids), FISHER_CHUNK):                 # 이미지별 그래디언트 제곱합
            g = per_sample(params, xb[s:s + FISHER_CHUNK], yb[s:s + FISHER_CHUNK])
            for n in names:
                acc[of[n]] += g[n].pow(2).sum().item()
        fisher[c] = acc / len(ids)
    gram = np.stack([(torch.stack(v) @ torch.stack(v).T).cpu().numpy() for v in vecs])   # (단위, 40, 40)
    model.zero_grad(set_to_none=True)
    return units, gram, fisher


def run(root, model_name, data_dir=None, device=None, max_per_cell=None):
    """체크포인트 checkpoints/{model_name}.pt 로 지표 계산 → indicators/raw_{model_name}.npz 저장 후 요약."""
    from .train import model_from_checkpoint
    root = Path(root)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, ck = model_from_checkpoint(root / 'checkpoints' / f'{model_name}.pt', device)
    x, y, coarse = load_val(root, data_dir)
    cells = make_cells(coarse, max_per_cell)
    units, gram, fisher = collect(model, x, y, cells, device)
    sizes = {u['name']: u['params'] for u in build_units(model.width)[0]}
    out = root / 'indicators' / f'raw_{model_name}.npz'           # [임의] 재계산 없이 다시 요약하기 위한 원자료
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, units=np.array(units), sizes=np.array([sizes[u] for u in units]), gram=gram, fisher=fisher,
             counts=np.array([len(c) for c in cells]), device=str(device), max_per_cell=max_per_cell or 0)
    print(f'저장: {out}  (칸 {len(cells)}개, 이미지 {sum(len(c) for c in cells)}장, 장치 {device})')
    return summarize(root, model_name)


# ----------------------------------------------------------------------------- 요약·O1
def combine(raw, groups, halves=(0, 1)):
    """상위범주 묶음 groups(번호 목록)의 평균 손실 기준 (그래디언트 노름, 피셔), 단위별."""
    cells = [h * N_COARSE + g for h in halves for g in groups]
    w = np.zeros(raw['gram'].shape[1])
    w[cells] = raw['counts'][cells] / raw['counts'][cells].sum()
    gn = np.sqrt(np.einsum('i,uij,j->u', w, raw['gram'], w).clip(min=0))
    fi = w @ raw['fisher']
    return gn, fi


def _rho(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def summarize(root, model_name, weak=None):
    """weak: B가 정한 약한 상위범주 번호 목록(0~19). 없으면 전체 기준과 상위범주별 비교만 한다."""
    root = Path(root)
    raw = dict(np.load(root / 'indicators' / f'raw_{model_name}.npz'))
    units, sizes = [str(u) for u in raw['units']], raw['sizes']
    allg = list(range(N_COARSE))
    gn_all, fi_all = combine(raw, allg)
    table = {'unit': units, 'params': sizes, 'depth': [DEPTH.get(u, np.nan) for u in units],
             'gradnorm_all': gn_all, 'fisher_all': fi_all,
             'gradnorm_all_pp': gn_all / np.sqrt(sizes), 'fisher_all_pp': fi_all / sizes}   # [임의] _pp = 파라미터당(크기 보정)
    o1 = {'model': model_name, 'n_units': len(units)}
    if weak:
        gn_w, fi_w = combine(raw, weak)
        table.update(gradnorm_weak=gn_w, fisher_weak=fi_w, gradnorm_weak_pp=gn_w / np.sqrt(sizes), fisher_weak_pp=fi_w / sizes)
        o1['weak'] = list(map(int, weak))
        for k in ('gradnorm', 'fisher', 'gradnorm_pp', 'fisher_pp'):
            a, b = k.replace('_pp', '') + '_weak' + ('_pp' if '_pp' in k else ''), k.replace('_pp', '') + '_all' + ('_pp' if '_pp' in k else '')
            o1[f'rho_weak_vs_all_{k}'] = _rho(table[a], table[b])
    d_ok = [i for i, u in enumerate(units) if u in DEPTH]
    for k in [c for c in table if c.startswith(('gradnorm', 'fisher'))]:
        v = np.asarray(table[k])
        o1[f'rho_{k}_vs_depth'] = _rho(v[d_ok], np.asarray(table['depth'])[d_ok])
        o1[f'rho_{k}_vs_params'] = _rho(v, sizes)
    o1['rho_gradnorm_vs_fisher_all'] = _rho(gn_all, fi_all)
    # 지표 안정성: 검증셋 절반끼리
    for h in (0, 1):
        o1[f'_half{h}'] = combine(raw, allg, halves=(h,))
    o1['stability_gradnorm_all'] = _rho(o1['_half0'][0], o1['_half1'][0])
    o1['stability_fisher_all'] = _rho(o1['_half0'][1], o1['_half1'][1])
    del o1['_half0'], o1['_half1']
    if weak:
        a, b = combine(raw, weak, (0,)), combine(raw, weak, (1,))
        o1['stability_gradnorm_weak'], o1['stability_fisher_weak'] = _rho(a[0], b[0]), _rho(a[1], b[1])
    # B 없이 볼 수 있는 미리보기: 상위범주 하나 기준 순위가 전체 기준 순위와 얼마나 다른가
    per = {g: combine(raw, [g]) for g in allg}
    rg = [_rho(per[g][0], gn_all) for g in allg]
    o1['per_superclass_rho_vs_all_gradnorm'] = {'min': min(rg), 'median': float(np.median(rg)), 'max': max(rg)}

    out = root / 'indicators'
    import pandas as pd
    pd.DataFrame(table).to_csv(out / f'grad_fisher_{model_name}.csv', index=False)
    pd.DataFrame({'unit': units, 'depth': table['depth'], 'params': sizes}).to_csv(out / f'baselines_{model_name}.csv', index=False)
    ps = {'unit': units}
    for g in allg:
        ps[f'gradnorm_g{g}'], ps[f'fisher_g{g}'] = per[g]
    pd.DataFrame(ps).to_csv(out / f'per_superclass_{model_name}.csv', index=False)   # [임의] 상위범주별 지표 (B 결과 대조용)
    (out / f'o1_{model_name}.json').write_text(json.dumps(o1, ensure_ascii=False, indent=2), encoding='utf-8')
    _report(o1, table)
    return o1, table


def _report(o1, table):
    print(f"\n===== 학습 전 지표 ({o1['model']}, 단위 {o1['n_units']}개, 검증셋) =====")
    order = np.argsort(-np.asarray(table['gradnorm_all']))
    print('그래디언트 노름(전체 기준) 큰 순:', [table['unit'][i] for i in order])
    s = o1['stability_gradnorm_all']
    print(f"안정성(검증 절반끼리, 그래디언트 노름) {s:.3f} {'≥' if s >= STABLE_THRESHOLD else '<'} {STABLE_THRESHOLD}"
          f" | 피셔 {o1['stability_fisher_all']:.3f}")
    d = o1['rho_gradnorm_all_vs_depth']
    print(f"그래디언트 노름 대 깊이순 {d:.3f}{' → 깊이와 같은 정보(크기 보정 지표와 함께 제시)' if abs(d) >= DEPTH_THRESHOLD else ''}"
          f" | 대 파라미터 수 {o1['rho_gradnorm_all_vs_params']:.3f} | 그래디언트 노름 대 피셔 {o1['rho_gradnorm_vs_fisher_all']:.3f}")
    p = o1['per_superclass_rho_vs_all_gradnorm']
    print(f"[미리보기] 상위범주 하나 기준 순위 대 전체 기준 순위: 최소 {p['min']:.3f}, 중앙 {p['median']:.3f}, 최대 {p['max']:.3f}")
    if 'weak' in o1:
        r = o1['rho_weak_vs_all_gradnorm']
        print(f"O1 약한 범주{o1['weak']} 기준 대 전체 기준 (그래디언트 노름) {r:.3f} → "
              f"{'질문이 자명하지 않다는 근거' if r < O1_THRESHOLD else '두 순위가 거의 같음 → 크기 보정 지표로 재비교'}"
              f" | 피셔 {o1['rho_weak_vs_all_fisher']:.3f} | 크기 보정 {o1['rho_weak_vs_all_gradnorm_pp']:.3f}")
    else:
        print('O1: 약한 상위범주가 아직 없음 → B 결과가 오면 summarize(..., weak=[번호])')


# ----------------------------------------------------------------------------- 검증
def selftest(device='cpu'):
    """임의 가중치·임의 입력으로 (1) Gram 방식 노름 = 직접 계산, (2) 피셔 = 이미지별 반복 계산 이 일치하는지 확인."""
    from .model import ResNet18
    torch.manual_seed(0)
    model = ResNet18(32).eval()
    x = torch.randn(80, 3, 32, 32)
    y = torch.randint(0, 100, (80,))
    coarse = np.arange(80) % N_COARSE
    cells = make_cells(coarse)
    units, gram, fisher = collect(model, x, y, cells, torch.device(device))
    raw = {'gram': gram, 'fisher': fisher, 'counts': np.array([len(c) for c in cells])}
    groups = [1, 5, 7]
    gn, fi = combine(raw, groups)
    ids = np.concatenate([cells[h * N_COARSE + g] for h in (0, 1) for g in groups])
    model.zero_grad()
    F.cross_entropy(model(x[ids]), y[ids]).backward()
    direct = np.zeros(len(units)); fdirect = np.zeros(len(units))
    for n, p in model.named_parameters():
        direct[units.index(unit_of(n))] += p.grad.double().pow(2).sum().item()
    for i in ids:
        model.zero_grad()
        F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        for n, p in model.named_parameters():
            fdirect[units.index(unit_of(n))] += p.grad.double().pow(2).sum().item() / len(ids)
    assert np.allclose(gn, np.sqrt(direct), rtol=1e-4), (gn, np.sqrt(direct))
    assert np.allclose(fi, fdirect, rtol=1e-3), (fi, fdirect)
    print(f'PASS: 묶음 평균 손실의 그래디언트 노름(Gram 방식)과 피셔(이미지별 일괄 계산)가 직접 계산과 일치 (단위 {len(units)}개)')


if __name__ == '__main__':
    selftest()
