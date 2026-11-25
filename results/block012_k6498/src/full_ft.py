"""full_ft.py — 사후 되돌리기용 전체 파인튜닝 (절차 10: 목표·기준 FT).

출발 모델(prune_ft_s*)에서 모든 파라미터를 학습한다.
  - loss='weighted' : 목표 범주 손실 w배 (recover_weighted_s*, Diffract의 '도메인' 모델)
  - loss='plain'    : 가중 없음 (recover_plain_s*, Diffract의 '기준(reference)' 모델)
K개만 재학습하는 실험(gt_setup.run)과 다른 점은 '업데이트 범위'뿐이다: 학습률·에폭·배치·옵티마이저·
배치 순서(DATA_SEED)·BN 처리(running 통계 고정)·손실식이 같다.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import gt_setup as G                      # D의 정답 실험 코드(모델·데이터 로더, 평가 재사용)
from src.indicators_k import _batches              # C의 배치 생성기(증강 포함, K개 재학습과 같은 순서)


@torch.no_grad()
def _val_logits(model, xv, dev, batch=1000):
    """검증셋 로짓 (N, 100) float32. 팀 규칙: logits/{모델이름}_val.npy"""
    model.eval()
    return torch.cat([model(xv[i:i + batch].to(dev)).float().cpu() for i in range(0, len(xv), batch)]).numpy()


def full_ft(project, start_name, out_name, targets, loss='weighted', weight=4.0, lr=0.001,
            epochs=10, save_epochs=(5, 10), device=None, data=None, verbose=True,
            bn_update=False, anneal=False):
    """start_name: 출발 모델 이름(예: prune_ft_s1) / out_name: 저장 이름(예: recover_weighted_s1)
    save_epochs: 이 에폭 시점마다 체크포인트·로짓 저장 (상수 학습률이라 5에폭 시점 = 5에폭만 학습한 것과 같다)."""
    project = Path(project)
    dev = G.pick_device(device)
    cfg = json.loads((project / 'configs/reference.json').read_text(encoding='utf-8'))
    data = data or G.load_data(project, None, dev)
    xt, yt, ct = data['train']
    xv, yv, cv = data['val']
    spe = math.ceil(len(yt) / G.BATCH)                          # 에폭당 스텝 수 (45,000장 → 352)

    ck_path = project / 'checkpoints' / f'{start_name}.pt'
    model = G.load_model(ck_path, dev)
    start_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    start = G.evaluate(model, xv, yv, cv, targets, dev)         # 출발 모델 성능 (회복량의 기준)

    if not bn_update:                                           # bn_update=False: BN running 통계 고정 (K개 재학습과 같은 조건)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.0
    for p in model.parameters():
        p.requires_grad_(True)                                  # 전체 파라미터 학습
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.get('momentum', 0.9),
                          weight_decay=cfg.get('weight_decay', 5e-4))   # 상수 학습률 (스케줄러 없음)
    total_steps = epochs * spe
    sched = (torch.optim.lr_scheduler.LambdaLR(opt, lambda t: max(0.0, 1 - t / total_steps))
             if anneal else None)                               # anneal=True: lr을 0까지 선형 감소 (Diffract와 같은 방식)
    tgt = torch.tensor(list(targets), device=xt.device)

    eval_at = G.eval_steps(spe, epochs)                         # {스텝: 에폭} 평가 시점
    save_at = {round(e * spe): e for e in save_epochs if e <= epochs}
    curve, step, t0 = [], 0, time.perf_counter()
    torch.manual_seed(G.DATA_SEED)
    model.train()
    for xb, yb, cb in _batches(xt, yt, ct, cfg, epochs * spe, G.DATA_SEED, G.BATCH):
        ce = F.cross_entropy(model(xb), yb, reduction='none')
        if loss == 'weighted':
            w = torch.where(torch.isin(cb, tgt), weight, 1.0)   # 목표 범주 이미지는 weight배
            l = (ce * w).sum() / w.sum()
        else:
            l = ce.mean()
        if not torch.isfinite(l):
            raise FloatingPointError(f'손실 NaN/inf (스텝 {step + 1}) → 학습률을 낮춰야 함')
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        if sched is not None:
            sched.step()
        step += 1
        if step in eval_at:
            cur = G.evaluate(model, xv, yv, cv, targets, dev)
            model.train()
            row = {'epoch': eval_at[step], 'target': round(cur['target'], 3),
                   'recovery': round(cur['target'] - start['target'], 3),
                   'overall': round(cur['overall'], 3),
                   'overall_change': round(cur['overall'] - start['overall'], 3),
                   'other_change': round(cur['other'] - start['other'], 3)}
            curve.append(row)
            if verbose:
                print(f'[{out_name}] {row["epoch"]:>5g}에폭 | 회복 {row["recovery"]:+.2f} | 다른 범주 '
                      f'{row["other_change"]:+.2f} | 전체 {row["overall_change"]:+.2f}')
        if step in save_at:
            e = save_at[step]
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)           # A의 체크포인트 형식 유지
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if isinstance(ck, dict) and 'model' in ck:
                ck['model'] = sd                                # {'model': 가중치, 'width': ...} 형식
            else:
                ck = {'model': sd, 'width': int(model.width)}   # 가중치만 저장된 형식이면 새로 감쌈
            ck['name'] = f'{out_name}_e{e:g}'
            ck['epoch'] = e
            ck['recipe'] = {'start': start_name, 'loss': loss, 'weight': weight if loss == 'weighted' else 1.0,
                            'lr': lr, 'targets': list(targets), 'data_seed': G.DATA_SEED,
                            'bn_update': bn_update, 'anneal': anneal, 'optimizer': 'SGD'}
            (project / 'checkpoints').mkdir(exist_ok=True)
            torch.save(ck, project / 'checkpoints' / f'{out_name}_e{e:g}.pt')
            (project / 'logits').mkdir(exist_ok=True)
            np.save(project / 'logits' / f'{out_name}_e{e:g}_val.npy', _val_logits(model, xv, dev))
            model.train()

    bn_same = all(torch.equal(v.cpu(), start_state[k].cpu()) for k, v in model.state_dict().items()
                  if 'running' in k)                            # BN 통계가 출발 모델과 같아야 함
    sec = time.perf_counter() - t0
    if verbose:
        print(f'[{out_name}] 완료 {sec:.0f}초 | BN running 통계 불변: {bn_same}')
    out = {'out_name': out_name, 'start': start_name, 'loss': loss, 'weight': weight, 'lr': lr,
           'epochs': epochs, 'bn_update': bn_update, 'anneal': anneal, 'targets': list(targets), 'curve': curve, 'bn_running_unchanged': bn_same,
           'seconds': sec}
    (project / 'results' / 'full_ft').mkdir(parents=True, exist_ok=True)
    (project / 'results' / 'full_ft' / f'{out_name}.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out
