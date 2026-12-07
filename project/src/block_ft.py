"""block_ft.py — 2차 블럭별 파인튜닝 (C 홍석 변경안).

gt_setup의 정답 실험 한 번과 같고, 아래만 바뀐다 (홍석 메시지 그대로):
  1) 학습 파라미터: k=6,498 (11/20 결정, 기본). 단위 안에서 학습 전 목표 손실 그래디언트의 채널 에너지가 큰 순서로 K개
     = C update_mask.make_masks(scores=...)와 C 지표(indicators_k)의 K개. gt_setup select='grad'와 같은 선택.
     k=None이면 단위 파라미터 전부 (11/14 안, 사후 되돌리기와 K가 달라져 11/20에 철회).
  2) BN 통계: 고정 → 갱신 (BatchNorm momentum 기본값 0.1 그대로. C UpdateMask(freeze_bn_stats=False))
  3) 학습률: 0.001 일정 → 0.001에서 0까지 선형 감소 (배치(스텝)마다, 마지막 스텝 뒤 0. 홍석 확인)
그대로 둔 것: SGD(momentum·weight decay = configs/reference.json), 배치 128, A와 같은 증강·배치 순서(DATA_SEED 0),
  목표 상위범주 가중 손실 (ce·w).sum()/w.sum(), 검증셋 평가(목표·다른 범주·전체), 결과 저장 형식.
  채널 선택의 기준 손실은 gt_setup과 같게: 가중 학습(weight≠1)은 목표 범주, 일반 학습(weight=1)은 전체 범주.
평가: 검증셋(학습 중 평가 시점마다) + 테스트셋(학습 전과 마지막, CIFAR-100 test 10,000장, 상위범주당 500장).
  테스트셋은 마지막 모델 평가에만 쓰고 무엇을 고르는 데도 쓰지 않는다 (A 규칙).
결과: results/block_ft/{모델}/{run_id}.json · .npz(이미지별 정답: 검증 corrects, 테스트 test_corrects)
  · _delta.pt(단위 파라미터 학습 전후 차이, K 밖은 0) · _bn.pt(학습 후 BN 통계: 델타만으로는 학습 후 모델이 복원되지 않으므로)
v2 (11/14): 테스트셋 평가와 BN 통계 저장. v3 (11/20): k 옵션(그래디언트 채널 K개) 추가, 기본 k=6,498.
  run_id에 k가 들어가 'all' 결과와 섞이지 않는다.
v4 (12/6 팀 결정 1번): basis 옵션 추가. basis='targets'이면 가중 1배도 목표 범주 손실의 그래디언트로 채널을 고른다
  (지훈 gt_setup loss=weighted, weight=1과 같은 선택). 이때 1배 run_id는 _sg 대신 _sgt라 기존 1배 결과와 섞이지 않는다.
  basis='auto'(기본)는 v3와 완전히 같다. 가중≠1은 두 방식이 같으므로 run_id도 그대로 _sg.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import gt_setup as G

LR = 0.001                    # [기존 확정] 시작 학습률
K_DEFAULT = 6498              # [11/20 결정] 예산 K
OUT_DIR = 'results/block_ft'


def load_test(root, data_dir=None):
    """CIFAR-100 테스트셋(10,000장)을 검증셋과 같은 정규화로. 상위범주 라벨은 원본 파일의 coarse_labels."""
    import pickle
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / 'data'
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    with open(data_dir / 'cifar-100-python/test', 'rb') as f:
        raw = pickle.load(f, encoding='bytes')
    x = torch.from_numpy(np.asarray(raw[b'data']).reshape(-1, 3, 32, 32)).float() / 255
    mean = torch.tensor(cfg['mean']).view(1, 3, 1, 1)
    std = torch.tensor(cfg['std']).view(1, 3, 1, 1)
    y = torch.tensor(raw[b'fine_labels']).long()
    coarse = np.asarray(raw[b'coarse_labels'])
    return (x - mean) / std, y, coarse


def _test_row(cur, start):
    return {'overall': round(cur['overall'], 3), 'target': round(cur['target'], 3), 'other': round(cur['other'], 3),
            'recovery': round(cur['target'] - start['target'], 3), 'other_change': round(cur['other'] - start['other'], 3),
            'overall_change': round(cur['overall'] - start['overall'], 3), 'per_superclass': cur['per_superclass']}


def _target_basis(weight, basis):
    assert basis in ('auto', 'targets'), basis
    return basis == 'targets' or weight != 1                          # True면 목표 범주 기준으로 채널 선택


def run_id(unit, epochs, targets, weight, k=K_DEFAULT, basis='auto'):
    t = '-'.join(str(int(x)) for x in targets)
    sel = 'sgt' if (weight == 1 and basis == 'targets') else 'sg'     # v4: 1배 목표 범주 기준은 _sgt
    part = 'all' if k is None else f'k{int(k)}_{sel}'
    return f'{unit}_{part}_lr{LR:g}lin_w{weight:g}_t{t}_e{epochs:g}'


def train_block(model, unit, epochs, targets, weight, train, val, cfg, device, steps_per_epoch, test=None,
                k=K_DEFAULT, scores=None):
    from .indicators_k import _batches
    from .units import unit_of
    from .update_mask import UpdateMask, count_updated, make_masks

    xt, yt, ct = train
    xv, yv, cv = val
    torch.manual_seed(G.DATA_SEED)
    names = [n for n, _ in model.named_parameters() if unit_of(n) == unit]
    assert names, f'단위 {unit}의 파라미터가 없음'
    e_mask = None
    if k is None:                                                                                      # 1) 전부 (11/14 안)
        masks = {n: torch.ones_like(p, dtype=torch.bool) for n, p in model.named_parameters() if n in names}
    else:                                                                                              # 1) K개, 그래디언트 채널 [C]
        from .indicators_k import topk_energy
        assert scores is not None, 'k 모드에는 scores(채널 선택용 그래디언트)가 필요'
        masks = make_masks(model, unit, k, scores=scores)
        assert count_updated(masks) == k, (count_updated(masks), k)
        e_mask = sum(float(scores[n][masks[n].cpu()].pow(2).sum()) for n in names if n in masks)
        e_ref = topk_energy(scores, names, k)                                                          # C 지표의 K개와 같은지
        assert abs(e_mask - e_ref) <= 1e-5 * max(1.0, e_ref), f'선택 에너지 불일치 {e_mask} vs {e_ref}'
    masks = {n: m for n, m in masks.items() if m is not None}
    n_train = int(sum(int(m.sum()) for m in masks.values()))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    bn_before = {n: b.detach().clone() for n, b in model.named_buffers() if n.endswith(('running_mean', 'running_var'))}
    bn_mom = sorted({m.momentum for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)})
    um = UpdateMask(model, masks, freeze_bn_stats=False)                                               # 2) BN 갱신
    params = [p for p in model.parameters() if p.requires_grad]
    expect = {id(p) for n, p in model.named_parameters() if n in masks and masks[n].any()}
    assert {id(p) for p in params} == expect, '학습 대상이 마스크와 다름'
    opt = torch.optim.SGD(params, lr=LR, momentum=cfg.get('momentum', 0.9), weight_decay=cfg.get('weight_decay', 5e-4))
    um.attach(opt)                                                                                     # (스케줄러보다 먼저)
    points = G.eval_steps(steps_per_epoch, epochs)
    total = max(points)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / total))               # 3) 선형 감소
    tgt = torch.tensor(list(targets), device=xt.device)

    start = G.evaluate(model, xv, yv, cv, targets, device)
    t_start = G.evaluate(model, *test, targets, device) if test is not None else None
    curve, corrects, lrs = [G._row(0, 0.0, start, start, None)], [start['correct']], []
    tm = np.isin(cv, list(targets))
    train_time, step = 0.0, 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model.train()
        prev = start
        for xb, yb, cb in _batches(xt, yt, ct, cfg, total, G.DATA_SEED, G.BATCH):
            t0 = time.perf_counter()
            ce = F.cross_entropy(model(xb), yb, reduction='none')
            w = torch.where(torch.isin(cb, tgt), weight, 1.0)
            loss = (ce * w).sum() / w.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'손실 NaN/inf (스텝 {step + 1})')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            lrs.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            train_time += time.perf_counter() - t0
            step += 1
            if step in points:
                cur = G.evaluate(model, xv, yv, cv, targets, device)
                curve.append(G._row(step, points[step], cur, start,
                                    G.detection_limit(prev['correct'][tm], cur['correct'][tm])))
                corrects.append(cur['correct'])
                prev = cur
                model.train()
    finally:
        um.remove()
    final_lr = opt.param_groups[0]['lr']
    t_final = G.evaluate(model, *test, targets, device) if test is not None else None

    # 확인: 마스크 밖(단위 밖 포함) 원소 불변, 바뀐 원소 수 ≤ 학습 대상 수, BN 통계 갱신됨, 학습률 선형으로 0까지
    changed = 0
    for n, p in model.named_parameters():
        m = masks.get(n)
        if m is None:
            assert torch.equal(p.detach(), before[n]), f'마스크 밖 파라미터가 바뀜: {n}'
        else:
            assert torch.equal(p.detach()[~m], before[n][~m]), f'마스크 밖 원소가 바뀜: {n}'
            changed += int((p.detach()[m] != before[n][m]).sum())
    assert 0 < changed <= n_train, (changed, n_train)
    bn_now = dict(model.named_buffers())
    assert any(not torch.equal(bn_now[n], b) for n, b in bn_before.items()), 'BN 통계가 갱신되지 않음'
    assert abs(lrs[0] - LR) < 1e-12 and final_lr == 0.0, (lrs[0], final_lr)
    assert all(abs(lrs[i] - LR * (1 - i / total)) < 1e-9 for i in (0, total // 2, total - 1)), '학습률이 선형이 아님'
    delta = {n: (p.detach() - before[n]).cpu() for n, p in model.named_parameters() if n in names}
    bn_after = {n: b.detach().cpu().clone() for n, b in model.named_buffers()
                if n.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    tst = {}
    if test is not None:
        tst = {'test': {'start': _test_row(t_start, t_start), 'final': _test_row(t_final, t_start),
                        'n_target_images': int(np.isin(test[2], list(targets)).sum())},
               'test_corrects': np.stack([t_start['correct'], t_final['correct']])}
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
    return {**tst, 'bn_after': bn_after, 'curve': curve, 'corrects': np.stack(corrects), 'delta': delta,
            'n_params': n_train, 'n_changed': changed, 'selected_energy': e_mask,
            'bn_momentum': bn_mom, 'lr_first': lrs[0], 'lr_last_step': lrs[-1], 'lr_final': final_lr,
            'sec_per_epoch': train_time / max(step, 1) * steps_per_epoch, 'peak_mem_mb': peak, 'steps': step}


def run(root, model_name, units, epochs, targets, data_dir=None, weight=G.WEAK_WEIGHT, device=None, k=K_DEFAULT,
        basis='auto'):
    from .units import build_units
    root, device = Path(root), G.pick_device(device)
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    out = root / OUT_DIR / model_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = root / 'checkpoints' / f'{model_name}.pt'
    probe = G.load_model(ckpt, device)
    sizes = {u['name']: u['params'] for u in build_units(probe.width)[0]}
    bad = [u for u in units if u not in sizes or (k is not None and sizes[u] < k)]
    assert not bad, f'없는 단위이거나 크기가 K보다 작음: {bad}'
    data = G.load_data(root, data_dir, device)
    test = load_test(root, data_dir)
    spe = math.ceil(len(data['train'][1]) / G.BATCH)
    print(f'[{model_name}] {device} | {spe}스텝/에폭 × {epochs:g}에폭 | 목표 {list(targets)} ×{weight:g} | '
          f'학습 {"단위 전부" if k is None else f"K={k:,} (그래디언트 채널)"} | {out}')

    def done(unit):
        js = out / f'{run_id(unit, epochs, targets, weight, k, basis)}.json'
        return js.exists() and 'test' in json.loads(js.read_text(encoding='utf-8'))

    scores = None
    if k is not None and any(not done(u) for u in units):
        tb = list(targets) if _target_basis(weight, basis) else None    # auto: gt_setup과 같게 1배는 전체 범주 / targets: 항상 목표 범주
        t0 = time.perf_counter()
        scores = G.selection_scores(probe, data['val'], tb, device)
        print(f'  채널 선택: 그래디언트 에너지 순 (기준 손실: {"목표 범주 " + str(tb) if tb else "전체 범주"}, '
              f'{time.perf_counter() - t0:.0f}초)')
    del probe
    for unit in units:
        rid = run_id(unit, epochs, targets, weight, k, basis)
        js = out / f'{rid}.json'
        if done(unit):
            print(f'  {unit}: 이미 있음 → 건너뜀')
            continue
        model = G.load_model(ckpt, device)
        rec = {'model': model_name, 'unit': unit, 'unit_size': sizes[unit], 'epochs': epochs,
               'targets': [int(t) for t in targets], 'weight': weight, 'lr_start': LR,
               'lr_schedule': 'linear_to_0_per_step', 'params': 'all' if k is None else 'k',
               'k': k, 'select': None if k is None else 'grad',
               'select_basis': None if k is None else ('targets' if _target_basis(weight, basis) else 'all'), 'bn_stats': 'update',
               'steps_per_epoch': spe, 'device': str(device)}
        try:
            r = train_block(model, unit, epochs, targets, weight, data['train'], data['val'], cfg, device, spe,
                            test=test, k=k, scores=scores)
            torch.save(r.pop('delta'), out / f'{rid}_delta.pt')
            torch.save(r.pop('bn_after'), out / f'{rid}_bn.pt')
            np.savez_compressed(out / f'{rid}.npz', corrects=r.pop('corrects'), test_corrects=r.pop('test_corrects'),
                                epochs=np.array([c['epoch'] for c in r['curve']]))
            rec.update(status='ok', **r)
            last, tl = r['curve'][-1], r['test']['final']
            print(f'  {unit} (학습 {r["n_params"]:,}개/{sizes[unit]:,}): 검증 회복 {last["recovery"]:+.2f}%p | '
                  f'테스트 회복 {tl["recovery"]:+.2f}%p · 다른 범주 {tl["other_change"]:+.2f} · 전체 {tl["overall_change"]:+.2f} | '
                  f'BN {r["bn_momentum"]} | 학습률 {r["lr_first"]:g}→{r["lr_final"]:g} | {r["sec_per_epoch"]:.1f}초/에폭')
        except FloatingPointError as e:
            rec.update(status='diverged', error=str(e))
            print(f'  {unit}: 발산 — {e}')
        js.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def summary(root, models, units, epochs, targets, weight=G.WEAK_WEIGHT, split='test', k=K_DEFAULT, basis='auto'):
    """단위별 시드 평균 (마지막 모델): 목표 회복량, 다른 범주 변화, 전체 변화. split='test'(본 판정) 또는 'val'."""
    root = Path(root)
    lines = [f'{"테스트셋" if split == "test" else "검증셋"}, 가중 {weight:g}배, {epochs:g}에폭, '
             f'학습 {"단위 전부" if k is None else f"K={k:,}"}', '',
             '| 단위 | 학습 파라미터 수 | 시드 | 목표 회복 (%p) | 다른 범주 (%p) | 전체 (%p) |', '| --- | --- | --- | --- | --- | --- |']
    for unit in units:
        rs = []
        for m in models:
            p = root / OUT_DIR / m / f'{run_id(unit, epochs, targets, weight, k, basis)}.json'
            if p.exists():
                r = json.loads(p.read_text(encoding='utf-8'))
                if r.get('status') == 'ok' and (split == 'val' or 'test' in r):
                    rs.append(r)
        if not rs:
            lines.append(f'| {unit} | – | 0 | – | – | – |')
            continue
        last = (lambda r: r['test']['final']) if split == 'test' else (lambda r: r['curve'][-1])
        f = lambda key: float(np.mean([last(r)[key] for r in rs]))
        lines.append(f'| {unit} | {rs[0]["n_params"]:,} | {len(rs)} | {f("recovery"):+.2f} | {f("other_change"):+.2f} | {f("overall_change"):+.2f} |')
    text = '\n'.join(lines)
    print(text)
    return text


def selftest(width=8, k=1000):
    """가짜 데이터·CPU로 K개 학습(가중·일반)과 전부 학습을 각각 2에폭 돌려 확인:
    K개만 바뀜·C 지표와 같은 채널, BN 통계 갱신(0.1), 학습률 0.001→0 선형, 재실행 건너뛰기, 테스트 평가, 델타+BN 복원."""
    import pickle
    import shutil
    import tempfile
    from .model import ResNet18
    tmp = Path(tempfile.mkdtemp(prefix='block_ft_test_'))
    try:
        rng = np.random.default_rng(0)
        n, n_val = 1200, 400
        fine = rng.integers(0, G.N_COARSE, n)
        templ = rng.integers(0, 256, (G.N_COARSE, 3072))
        imgs = np.clip(0.5 * templ[fine] + 0.5 * rng.integers(0, 256, (n, 3072)), 0, 255).astype(np.uint8)
        (tmp / 'data/cifar-100-python').mkdir(parents=True)
        with open(tmp / 'data/cifar-100-python/train', 'wb') as f:
            pickle.dump({b'data': imgs, b'fine_labels': fine.tolist(), b'coarse_labels': fine.tolist()}, f)
        with open(tmp / 'data/cifar-100-python/test', 'wb') as f:
            pickle.dump({b'data': imgs[:300], b'fine_labels': fine[:300].tolist(), b'coarse_labels': fine[:300].tolist()}, f)
        for d in ('splits', 'configs', 'checkpoints'):
            (tmp / d).mkdir()
        np.savez(tmp / 'splits/split_v1.npz', train_idx=np.arange(n_val, n))
        np.save(tmp / 'splits/val_indices.npy', np.arange(n_val))
        np.save(tmp / 'splits/val_labels.npy', fine[:n_val])
        np.save(tmp / 'splits/val_coarse_labels.npy', fine[:n_val])
        (tmp / 'configs/reference.json').write_text(json.dumps(
            {'mean': [0.5071, 0.4865, 0.4409], 'std': [0.2673, 0.2564, 0.2762], 'momentum': 0.9, 'weight_decay': 5e-4}))
        torch.manual_seed(0)
        torch.save({'width': width, 'model': ResNet18(width).state_dict()}, tmp / 'checkpoints/test_s1.pt')
        units, T = ['block7', 'fc'], [0, 1]
        cases = [(G.WEAK_WEIGHT, k, 'auto'), (1.0, k, 'auto'), (G.WEAK_WEIGHT, None, 'auto'), (1.0, k, 'targets')]
        for w, kk, bs in cases:
            run(tmp, 'test_s1', units, 2, T, data_dir=tmp / 'data', device='cpu', weight=w, k=kk, basis=bs)
        run(tmp, 'test_s1', units, 2, T, data_dir=tmp / 'data', device='cpu', k=k)                # 두 번째는 건너뜀
        xt_, yt_, ct_ = load_test(tmp, tmp / 'data')
        assert run_id('fc', 2, T, 1.0, k, 'targets') != run_id('fc', 2, T, 1.0, k, 'auto'), '1배 sgt 이름이 기존과 같음'
        assert run_id('fc', 2, T, G.WEAK_WEIGHT, k, 'targets') == run_id('fc', 2, T, G.WEAK_WEIGHT, k, 'auto')
        for w, kk, bs in cases:
            for u in units:
                rid = run_id(u, 2, T, w, kk, bs)
                base = tmp / OUT_DIR / 'test_s1'
                r = json.loads((base / f'{rid}.json').read_text())
                if kk is not None:
                    assert r['select_basis'] == ('targets' if (w != 1 or bs == 'targets') else 'all'), (rid, r['select_basis'])
                assert r['status'] == 'ok' and r['lr_final'] == 0.0 and r['bn_momentum'] == [0.1], r
                if kk is not None:
                    assert r['n_params'] == kk and 0 < r['n_changed'] <= kk and r['selected_energy'] > 0, r
                bn = torch.load(base / f'{rid}_bn.pt')
                d = torch.load(base / f'{rid}_delta.pt')
                if kk is not None:
                    assert sum(int((v != 0).sum()) for v in d.values()) <= kk, '델타가 K개보다 많음'
                z = np.load(base / f'{rid}.npz')
                assert z['test_corrects'].shape == (2, 300)
                m = G.load_model(tmp / 'checkpoints/test_s1.pt', 'cpu')                         # 델타 + BN으로 복원
                with torch.no_grad():
                    for nme, p in m.named_parameters():
                        if nme in d:
                            p.add_(d[nme])
                m.load_state_dict({**m.state_dict(), **bn})
                acc = G.evaluate(m, xt_, yt_, ct_, T, torch.device('cpu'))['overall']
                assert abs(acc - r['test']['final']['overall']) <= 100 / 300 + 1e-6, (acc, r['test']['final']['overall'])
        summary(tmp, ['test_s1'], units, 2, T, k=k)
        summary(tmp, ['test_s1'], units, 2, T, weight=1.0, k=k, split='val')
        summary(tmp, ['test_s1'], units, 2, T, weight=1.0, k=k, split='val', basis='targets')
        print(f'\nPASS: K={k}개만 학습(C 지표와 같은 채널, 가중·일반·일반(목표 범주 기준 sgt)), 전부 학습 모드, BN 통계 갱신(0.1), '
              '학습률 0.001→0 선형, 재실행 건너뛰기, 테스트셋 평가, 델타+BN 복원 일치')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
