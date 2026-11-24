"""gt_setup.py — D-01·D-02: 정답 실험 설정(학습률·에폭·예산 K) 측정과 2차 학습량 계산.

정답 실험(사전 선택)의 한 번 = "출발 모델에서 단위 하나의 K개 파라미터만, 목표 상위범주를 가중해 짧게 FT".
이 파일은 그 한 번을 C의 마스킹(update_mask)으로 그대로 재현해, 문서 3-3(D)의 기준으로 설정을 고른다.

실행 순서 (Colab, GPU 권장. 프로젝트 루트를 sys.path에 넣은 뒤):
    from src import gt_setup as G
    G.selftest()                                                    # 1) 가짜 데이터로 전체 흐름 점검 (CPU, 1분 내)
    G.run(PROJECT, 'prune_ft_s1', targets=[0, 13, 2], data_dir=DATA,  # 2) 측정: 단위 × K × 학습률 조합을 학습
          units=['block0', 'block7', 'fc'], ks=[18432], lrs=[0.01, 0.001], max_epochs=20)
    G.analyze(PROJECT, 'prune_ft_s1')                               # 3) 기준 적용 → 학습률·에폭·K 추천
    G.schedule(PROJECT, 'prune_ft_s1', seeds=5)                     # 4) 2차 학습량·시간 계산
  터미널:  python -m src.gt_setup run --root . --model prune_ft_s1 --targets 0 13 2 --units block0 block7 fc --ks 18432 --lrs 0.01 0.001
           python -m src.gt_setup analyze --root . --model prune_ft_s1
           python -m src.gt_setup schedule --root . --model prune_ft_s1 --seeds 5

설계 [문서] = 가이드 문서 그대로, [C] = C의 indicators_k 짧은 FT와 같게 맞춘 값, [임의] = D가 정한 값
- 학습 조건 [C]: SGD(momentum·weight decay는 configs/reference.json), 배치 128, A와 같은 증강, BN은 학습 모드 + running 통계 갱신(momentum 0.1),
  상위범주 가중 손실 (ce·w).sum()/w.sum(). 학습률은 전체 스텝에 걸쳐 초기값에서 0까지 선형 감소한다. 중간 평가는 해당 전체 길이 스케줄의 관찰이며 짧은 독립 실행과 같지 않다.
- 마스킹 [C]: update_mask.make_masks + UpdateMask(마스크 밖 복원, BN 통계 갱신 허용). 매 실행 후 마스크 밖이 정말 그대로인지 직접 확인한다.
- 채널 선택 (select): 'grad'(기본) = 학습 전 목표 손실 그래디언트의 채널 에너지(제곱합)가 큰 순서로 K개 [C].
  그래디언트는 C의 지표(indicators_k.topk_grad, BN 학습 모드)와 같은 계산: 검증셋 목표 범주(가중 학습) 또는 전체 범주(일반 학습)
  평균 손실. 그래서 지표가 잰 K개와 정답 실험이 학습하는 K개가 같다(실행마다 에너지 일치를 확인).
  'random' = 시드 고정 무작위 채널 (1차 설정 측정 때 방식, 결과 파일 이름에 표시 없음).
- 평가 [문서]: 검증셋만. 목표 상위범주 평균 정확도, 나머지 범주, 전체. 검출 한계는 B와 같은 꼴 2·√(불일치율÷n)·100 %p를
  "비교하는 두 시점의 목표 범주 이미지"로 계산한다. 시드를 합친 결과는 사진별 시드 평균 변화를 쓰고 n = 실제 사진 수(시드 수를 곱하지 않음).
- 결과: results/gt_setup/{모델}/  (실행마다 json + npz, 요약 summary.md). 같은 설정은 다시 돌리지 않는다(Colab 끊김 대비).
※ 목표 범주를 검증셋으로 골랐다면 검증셋 회복량에는 '평균으로의 회귀'가 섞인다. 설정 선택용으로만 쓰고, 최종 회복량은 테스트셋에서 잰다.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import subprocess
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

N_COARSE = 20                 # [문서]
BATCH = 128                   # [C] indicators_k._batches 기본값 = A의 배치
DATA_SEED = 0                 # [C] 배치 순서·증강 난수. 모든 실행이 같은 순서를 써서 설정 차이만 남게 한다
WEAK_WEIGHT = 4.0             # [C] 목표 범주 손실 가중치 (임시값, 팀 합의로 바꿀 수 있음)
EVAL_EPOCHS = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30)   # [임의] 평가 시점(에폭). max_epochs 이하만 쓴다
EPOCH_CANDIDATES = (5, 10, 20)                              # [문서] D-01 에폭 후보
LR_DROP_LIMIT = 1.0           # [문서] 1에폭 후 전체 검증 정확도 하락이 이 값(%p) 이내여야 함
OUT_DIR = 'results/gt_setup'  # [임의]


# ----------------------------------------------------------------------------- 설정
@dataclass(frozen=True)
class Spec:
    model: str                 # 체크포인트 이름 (예: prune_ft_s1)
    unit: str                  # 업데이트 단위 (units.py 이름: stem, block0~7, fc, bn)
    k: int                     # 예산 K (단위 안에서 학습할 파라미터 수)
    lr: float
    targets: tuple             # 목표 상위범주 번호
    loss: str = 'weighted'     # 'weighted' = 목표 범주 가중 [C] / 'plain' = 가중 없음 (대조용)
    weight: float = WEAK_WEIGHT
    max_epochs: float = 20
    select: str = 'grad'       # 'grad' = 그래디언트 에너지 큰 채널 [C] / 'random' = 무작위 채널 (1차 방식)

    freeze_bn_stats: bool = False
    bn_momentum: float = 0.1
    lr_schedule: str = 'linear'

    def __post_init__(self):
        if self.lr_schedule not in ('linear', 'constant'):
            raise ValueError('lr_schedule: linear 또는 constant')
        if not 0 <= self.bn_momentum <= 1 or self.lr < 0 or self.max_epochs <= 0:
            raise ValueError('BN momentum은 [0, 1], lr은 0 이상, max_epochs는 양수여야 합니다')

    @property
    def run_id(self) -> str:
        t = '-'.join(map(str, self.targets))
        w = f'w{self.weight:g}' if self.loss == 'weighted' else 'plain'
        sel = '_sg' if self.select == 'grad' else ''               # 무작위(1차) 결과 파일 이름은 그대로 둔다
        policy = '' if self.freeze_bn_stats and self.lr_schedule == 'constant' else (
            f'_bn{"fixed" if self.freeze_bn_stats else format(self.bn_momentum, "g")}_{self.lr_schedule}')
        return f'{self.unit}_k{self.k}_lr{self.lr:g}_{w}_t{t}_e{self.max_epochs:g}{sel}{policy}'


def pick_device(device=None) -> torch.device:
    """기본: CUDA → CPU. (MPS는 indicators_k의 GPU 난수 생성기와 호환되지 않을 수 있어 직접 지정할 때만 쓴다.)"""
    if device:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(path, device):
    """체크포인트 → 모델(.width 속성 포함). C 코드가 쓰는 train.model_from_checkpoint가 있으면 그대로 쓰고,
    없으면 A의 train.load_checkpoint + model.ResNet18로 직접 만든다(폭은 저장값 또는 stem 출력 채널 수)."""
    path, device = Path(path), torch.device(device)
    if not path.exists():
        raise FileNotFoundError(f'체크포인트 없음: {path}  (체크포인트는 Git에 없음 → A에게 받아 checkpoints/에 넣기)')
    try:
        from .train import model_from_checkpoint
    except ImportError:
        model_from_checkpoint = None
    if model_from_checkpoint is not None:
        model, _ = model_from_checkpoint(path, device)
    else:
        from .model import ResNet18
        try:
            from .train import load_checkpoint
            ck = load_checkpoint(path)
        except ImportError:
            ck = torch.load(path, map_location='cpu', weights_only=False)
        state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        width = int(ck.get('width', 0)) if isinstance(ck, dict) else 0
        width = width or int(state['conv1.weight'].shape[0])
        model = ResNet18(width)
        model.load_state_dict(state)
        model = model.to(device)
    if not hasattr(model, 'width'):
        model.width = int(model.conv1.weight.shape[0])
    return model


# ----------------------------------------------------------------------------- 데이터·평가
def load_data(root, data_dir, device):
    """A의 분할 그대로: 학습(uint8, device)과 검증(정규화, CPU). C의 로더를 그대로 써서 전처리가 어긋나지 않게 한다."""
    from .indicators import load_val
    from .indicators_k import _load_train
    xt, yt, ct = _load_train(root, data_dir, device)
    xv, yv, cv = load_val(root, data_dir)
    return {'train': (xt, yt, ct), 'val': (xv, yv, np.asarray(cv))}


@torch.no_grad()
def evaluate(model, xv, yv, coarse, targets, device, batch=1000) -> dict:
    """검증셋 정확도(%). correct는 이미지별 정답 여부(짝지은 비교용)."""
    model.eval()
    pred = torch.cat([model(xv[i:i + batch].to(device)).argmax(1).cpu() for i in range(0, len(yv), batch)])
    correct = (pred == yv).numpy()
    tmask = np.isin(coarse, list(targets))
    per = np.array([correct[coarse == g].mean() * 100 for g in range(N_COARSE)])
    return {'overall': float(correct.mean() * 100), 'target': float(correct[tmask].mean() * 100),
            'other': float(correct[~tmask].mean() * 100), 'per_superclass': per.round(3).tolist(), 'correct': correct}


def detection_limit(a: np.ndarray, b: np.ndarray, n_seeds: int = 1) -> float:
    """두 시점의 이미지별 정답 여부(같은 이미지들)로 검출 한계 %p. 시드 1개면 B(paired.py)와 같은 2·√(d/n)·100.
    시드를 합친 결과(같은 사진이 시드 수만큼 이어 붙음)는 사진마다 시드 평균 변화 m_i를 먼저 구하고
    2·√(평균(m_i²)/n)·100, n = 실제 사진 수. 같은 사진을 시드 수만큼 따로 세면 한계가 √시드수 배 작아지기 때문."""
    a = np.asarray(a, dtype=float).reshape(n_seeds, -1)
    b = np.asarray(b, dtype=float).reshape(n_seeds, -1)
    m = (b - a).mean(axis=0)                     # 사진별 시드 평균 정답 변화 (시드 1개면 ±1/0 → 평균(m²) = 불일치율)
    return 2 * math.sqrt(float((m ** 2).mean()) / m.size) * 100


def eval_steps(steps_per_epoch: int, max_epochs: float) -> dict:
    """평가할 스텝 → 에폭. 0스텝(학습 전)을 포함하고 max_epochs는 반드시 포함."""
    eps = sorted({e for e in EVAL_EPOCHS if e <= max_epochs} | {max_epochs})
    out = {0: 0.0}
    for e in eps:
        out[max(1, round(e * steps_per_epoch))] = float(e)
    return out


# ----------------------------------------------------------------------------- 한 번 실행
def selection_scores(model, val, targets, device) -> dict:
    """채널 선택용 그래디언트 {이름: 텐서(CPU)}. C의 topk_grad와 같은 계산: 검증셋을 절반×상위범주 칸으로 나눠
    BN 학습 모드(running 통계 고정)로 칸별 평균 손실 그래디언트를 구하고, 고른 범주의 칸을 이미지 수로 가중 평균한다.
    targets=None이면 20개 범주 전체(일반 학습용 기준)."""
    from .indicators import make_cells
    from .indicators_k import _cell_grads_train
    xv, yv, cv = val
    cells = make_cells(np.asarray(cv))
    cell_g = _cell_grads_train(model, xv, yv, cells, device)
    cnt = np.array([len(c) for c in cells])
    groups = [int(g) for g in targets] if targets is not None else list(range(N_COARSE))
    cs = [h * N_COARSE + g for h in (0, 1) for g in groups]
    w = cnt[cs] / cnt[cs].sum()
    return {n: sum(wi * cell_g[c][n] for wi, c in zip(w, cs)) for n in cell_g[0]}


def train_one(model, spec: Spec, train, val, cfg, device, steps_per_epoch, verify=True, scores=None) -> dict:
    """spec대로 마스킹 FT를 하며 평가 시점마다 검증. 마스크 밖 불변을 끝에 직접 확인한다.
    scores: select='grad'일 때 채널 선택용 그래디언트 (selection_scores)."""
    from .indicators_k import _batches, topk_energy
    from .units import unit_of
    from .update_mask import UpdateMask, count_updated, make_masks

    xt, yt, ct = train
    xv, yv, cv = val
    torch.manual_seed(DATA_SEED)
    if spec.select == 'grad':
        if scores is None:
            raise ValueError("select='grad'에는 scores(선택용 그래디언트)가 필요합니다")
        masks = make_masks(model, spec.unit, spec.k, scores=scores)
        names = [n for n, _ in model.named_parameters() if unit_of(n) == spec.unit]
        e_mask = sum(float(scores[n][masks[n].cpu()].pow(2).sum()) for n in names)
        e_ref = topk_energy(scores, names, spec.k)                 # C 지표가 잰 K개의 에너지와 같아야 함
        assert abs(e_mask - e_ref) <= 1e-5 * max(1.0, e_ref), f'선택 에너지 불일치 {e_mask} vs {e_ref}'
    else:
        masks = make_masks(model, spec.unit, spec.k)
        e_mask = None
    assert count_updated(masks) == spec.k
    before = {n: p.detach().clone() for n, p in model.named_parameters()} if verify else None
    buffers_before = {n: b.detach().clone() for n, b in model.named_buffers()} if verify else None
    if not spec.freeze_bn_stats:
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.momentum = spec.bn_momentum
    um = UpdateMask(model, masks, freeze_bn_stats=spec.freeze_bn_stats)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=spec.lr, momentum=cfg.get('momentum', 0.9), weight_decay=cfg.get('weight_decay', 5e-4))
    um.attach(opt)
    tgt = torch.tensor(list(spec.targets), device=xt.device)

    points = eval_steps(steps_per_epoch, spec.max_epochs)
    total = max(points)
    start = evaluate(model, xv, yv, cv, spec.targets, device)
    curve, corrects = [], [start['correct']]
    curve.append(dict(_row(0, 0.0, start, start, None), lr=spec.lr))
    train_time, step = 0.0, 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model.train()                                              # 검증 이후 학습 모드에서만 BN 통계 갱신
        prev = start
        for xb, yb, cb in _batches(xt, yt, ct, cfg, total, DATA_SEED, BATCH):
            t0 = time.perf_counter()
            ce = F.cross_entropy(model(xb), yb, reduction='none')
            if spec.loss == 'weighted':
                w = torch.where(torch.isin(cb, tgt), spec.weight, 1.0)
                loss = (ce * w).sum() / w.sum()
            else:
                loss = ce.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'손실 NaN/inf (스텝 {step + 1}) → 학습률을 낮춰야 함')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            train_time += time.perf_counter() - t0
            step += 1
            if spec.lr_schedule == 'linear':
                for group in opt.param_groups:
                    group['lr'] = spec.lr * (1 - step / total)
            if step in points:
                cur = evaluate(model, xv, yv, cv, spec.targets, device)
                curve.append(_row(step, points[step], cur, start, detection_limit(prev['correct'][_tm(cv, spec)],
                                                                               cur['correct'][_tm(cv, spec)])))
                curve[-1]['lr'] = opt.param_groups[0]['lr']
                print(f'  {spec.unit} epoch {points[step]:g}: target {cur["target"]:.2f}% | overall {cur["overall"]:.2f}%', flush=True)
                corrects.append(cur['correct'])
                prev = cur
                model.train()
    finally:
        um.remove()
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
    bn_changes = {}
    if verify:
        _verify_masked(model, before, masks)
        for n, b in model.named_buffers():
            delta = (b - buffers_before[n]).abs().max().item()
            bn_changes[n] = delta
            if spec.freeze_bn_stats and delta != 0:
                raise AssertionError(f'BN 버퍼가 바뀜: {n}')
            if not spec.freeze_bn_stats and n.endswith('num_batches_tracked') and delta != step:
                raise AssertionError(f'BN 배치 카운터 불일치: {n}')
    return {'curve': curve, 'corrects': np.stack(corrects), 'selected_energy': e_mask, 'sec_per_step': train_time / max(step, 1),
            'sec_per_epoch': train_time / max(step, 1) * steps_per_epoch, 'peak_mem_mb': peak, 'steps': step, 'final_lr': opt.param_groups[0]['lr'],
            'bn_buffer_max_abs_changes': bn_changes}


def _tm(coarse, spec):
    return np.isin(coarse, list(spec.targets))


def _row(step, epoch, cur, start, dl_prev):
    return {'step': step, 'epoch': epoch, 'overall': round(cur['overall'], 3), 'target': round(cur['target'], 3),
            'other': round(cur['other'], 3),
            'recovery': round(cur['target'] - start['target'], 3),           # 목표 범주 회복량 (%p)
            'other_change': round(cur['other'] - start['other'], 3),         # 다른 범주 변화 (%p)
            'overall_change': round(cur['overall'] - start['overall'], 3),
            'dl_vs_prev': None if dl_prev is None else round(dl_prev, 3),
            'per_superclass': cur['per_superclass']}


def _verify_masked(model, before, masks):
    """마스크 밖 파라미터가 한 원소도 안 바뀌었는지, 바뀐 원소 수가 K 이하인지."""
    changed = 0
    for n, p in model.named_parameters():
        m = masks.get(n, torch.zeros_like(p, dtype=torch.bool))
        if not torch.equal(p.detach()[~m], before[n][~m]):
            raise AssertionError(f'마스크 밖 값이 바뀜: {n}')
        changed += int((p.detach()[m] != before[n][m]).sum())
    if changed > sum(int(m.sum()) for m in masks.values()):
        raise AssertionError('바뀐 원소 수가 K보다 많음')


# ----------------------------------------------------------------------------- 측정(그리드)
def run(root, model_name, targets, data_dir=None, units=('block0', 'block7', 'fc'), ks=(18432,), lrs=(0.01, 0.001),
        max_epochs=20, loss='weighted', weight=WEAK_WEIGHT, device=None, overwrite=False, select='grad',
        freeze_bn_stats=False, bn_momentum=0.1, lr_schedule='linear'):
    """단위 × K × 학습률 조합마다 한 번씩 학습. 이미 있는 결과는 건너뛴다(overwrite=True면 다시).
    select='grad'(기본): 채널을 그래디언트 에너지 순으로 고른다 [C]. 'random': 1차 방식(무작위)."""
    from .units import build_units

    if not targets:
        raise ValueError('targets(목표 상위범주 번호)가 필요합니다. 예: targets=[0]  (B의 약한 상위범주, 없으면 임시 대상을 명시)')
    root, device = Path(root), pick_device(device)
    cfg = json.loads((root / 'configs/reference.json').read_text(encoding='utf-8'))
    out = root / OUT_DIR / model_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = root / 'checkpoints' / f'{model_name}.pt'
    probe = load_model(ckpt, device)
    sizes = {u['name']: u['params'] for u in build_units(probe.width)[0]}
    del probe
    bad = [u for u in units if u not in sizes]
    if bad:
        raise ValueError(f'없는 단위 {bad}. 가능: {list(sizes)}')

    data = load_data(root, data_dir, device)
    steps_per_epoch = math.ceil(len(data['train'][1]) / BATCH)
    print(f'[{model_name}] 장치 {device} | 학습 {len(data["train"][1]):,}장 = {steps_per_epoch}스텝/에폭 | '
          f'목표 범주 {list(targets)} | 결과 {out}')
    if select not in ('grad', 'random'):
        raise ValueError("select는 'grad' 또는 'random'")
    specs = [Spec(model_name, u, k, lr, tuple(int(t) for t in targets), loss, weight, max_epochs, select,
                  freeze_bn_stats, bn_momentum, lr_schedule)
             for k in ks for u in units for lr in lrs]
    scores = None
    todo = [s for s in specs if sizes[s.unit] >= s.k and (overwrite or not (out / f'{s.run_id}.json').exists())]
    if select == 'grad' and todo:
        probe = load_model(ckpt, device)
        basis = list(targets) if loss == 'weighted' else None
        t0 = time.perf_counter()
        scores = selection_scores(probe, data['val'], basis, device)
        del probe
        print(f'채널 선택: 그래디언트 에너지 순 (기준 손실: {"목표 범주 " + str(basis) if basis else "전체 범주"}, '
              f'{time.perf_counter() - t0:.0f}초)')
    for i, spec in enumerate(specs, 1):
        js = out / f'{spec.run_id}.json'
        tag = f'({i}/{len(specs)}) {spec.unit} K={spec.k:,} lr={spec.lr:g}'
        if sizes[spec.unit] < spec.k:
            print(f'{tag}: 건너뜀 — 단위 크기 {sizes[spec.unit]:,} < K')
            continue
        if js.exists() and not overwrite:
            print(f'{tag}: 이미 있음 → 건너뜀')
            continue
        model = load_model(ckpt, device)                            # 실행마다 새로 불러서 서로 섞이지 않게
        rec = {'spec': asdict(spec), 'unit_size': sizes[spec.unit], 'device': str(device),
               'steps_per_epoch': steps_per_epoch, 'n_target_images': int(_tm(data['val'][2], spec).sum())}
        from .common import file_hash
        rec.update(timestamp=datetime.now(timezone.utc).isoformat(),
                   git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent, text=True).strip(),
                   parent_checkpoint_sha256=file_hash(ckpt),
                   split_sha256=file_hash(root / 'splits/split_v1.npz'),
                   eval_split='val', data_seed=DATA_SEED, torch_version=str(torch.__version__))
        try:
            r = train_one(model, spec, data['train'], data['val'], cfg, device, steps_per_epoch, scores=scores)
            rec.update(status='ok', **{k: v for k, v in r.items() if k != 'corrects'})
            np.savez_compressed(out / f'{spec.run_id}.npz', corrects=r['corrects'],
                                epochs=np.array([c['epoch'] for c in r['curve']]))
            last = r['curve'][-1]
            final_path = root / 'checkpoints' / f'{model_name}_{spec.run_id}.pt'
            torch.save({'model': model.state_dict(), 'width': model.width, 'epoch': spec.max_epochs,
                        'spec': asdict(spec), 'parent_checkpoint_sha256': rec['parent_checkpoint_sha256'],
                        'split_sha256': rec['split_sha256'], 'val_acc': last['overall']}, final_path)
            rec.update(checkpoint_path=str(final_path), checkpoint_sha256=file_hash(final_path),
                       invariants_verified=True)
            print(f'{tag}: 회복 {last["recovery"]:+.2f}%p | 다른 범주 {last["other_change"]:+.2f} | '
                  f'전체 {last["overall_change"]:+.2f} | {r["sec_per_epoch"]:.1f}초/에폭')
        except FloatingPointError as e:
            rec.update(status='diverged', error=str(e))
            print(f'{tag}: 발산 — {e}')
        js.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- 분석(문서 3-3 D 기준)
def _load_runs(root, model_name):
    d = Path(root) / OUT_DIR / model_name
    runs = []
    for js in sorted(d.glob('*.json')):
        r = json.loads(js.read_text(encoding='utf-8'))
        if 'spec' not in r:                                        # recommended.json 등 실행 결과가 아닌 파일
            continue
        if r.get('status') == 'ok':
            z = np.load(js.with_suffix('.npz'))
            r['corrects'], r['eval_epochs'] = z['corrects'], z['epochs']
        r['_root'] = str(root)                                     # _target_mask가 검증 라벨을 읽을 경로
        runs.append(r)
    if not runs:
        raise FileNotFoundError(f'{d}에 결과가 없습니다. 먼저 run()을 실행하세요.')
    return runs


def _select(runs, targets=None, max_epochs=None, loss=None, select=None):
    """한 번에 한 조건(목표 범주·최대 에폭·손실·가중치)의 실행만 분석한다. 섞여 있으면 서로 다른 설정이 같이 계산되므로.
    지정하지 않은 항목은: 목표 범주는 한 종류여야 하고(여러 개면 오류로 알려 줌), 최대 에폭은 가장 큰 값, 손실은 weighted."""
    def key(r):
        return tuple(r['spec']['targets'])
    groups = sorted({key(r) for r in runs})
    if targets is None:
        if len(groups) > 1:
            raise ValueError(f'목표 범주 조합이 여러 개 있음 {groups} → analyze(..., targets=[...])로 하나를 지정하세요.')
        targets = groups[0]
    targets = tuple(int(t) for t in targets)
    rs = [r for r in runs if key(r) == targets]
    if not rs:
        raise ValueError(f'목표 범주 {list(targets)}의 결과가 없음. 있는 조합: {groups}')
    loss = loss or ('weighted' if any(r['spec']['loss'] == 'weighted' for r in rs) else 'plain')
    rs = [r for r in rs if r['spec']['loss'] == loss]
    weights = sorted({r['spec']['weight'] for r in rs})
    if loss == 'weighted' and len(weights) > 1:
        raise ValueError(f'가중치가 여러 개 섞여 있음 {weights} → 결과 폴더를 나누거나 한 값만 남기세요.')
    sel_of = lambda r: r['spec'].get('select', 'random')
    select = select or ('grad' if any(sel_of(r) == 'grad' for r in rs) else 'random')   # 섞여 있으면 grad 우선
    rs = [r for r in rs if sel_of(r) == select]
    if not rs:
        raise ValueError(f"채널 선택 '{select}'의 결과가 없음")
    me = max_epochs or max(r['spec']['max_epochs'] for r in rs)
    rs = [r for r in rs if r['spec']['max_epochs'] == me]
    policies = {(r['spec'].get('freeze_bn_stats', True),
                 None if r['spec'].get('freeze_bn_stats', True) else r['spec'].get('bn_momentum', 0.1),
                 r['spec'].get('lr_schedule', 'constant')) for r in rs}
    if len(policies) > 1:
        raise ValueError('BN/LR 정책이 다른 결과는 합산할 수 없습니다. 결과 폴더를 분리하세요.')
    skipped = len(runs) - len(rs)
    return rs, {'targets': list(targets), 'max_epochs': me, 'loss': loss, 'select': select, 'skipped_other_runs': skipped}


def _at(run, epoch):
    """에폭에 가장 가까운 평가 시점의 (곡선 행, 인덱스)."""
    i = int(np.argmin([abs(c['epoch'] - epoch) for c in run['curve']]))
    return run['curve'][i], i


def analyze(root, model_name, write=True, lr=None, targets=None, max_epochs=None, select=None):
    """학습률 → 에폭 → K 순서로 기준을 적용해 추천값을 낸다. summary.md 저장.
    lr: 팀이 학습률을 따로 정했으면 지정 → 1단계 판정은 표로만 보여 주고 2·3단계를 그 학습률로 진행.
    targets·max_epochs: 결과 폴더에 여러 조건이 있을 때 분석할 조건 (기본: 목표 범주는 한 종류, 최대 에폭은 가장 큰 값)."""
    runs, cond = _select(_load_runs(root, model_name), targets, max_epochs, select=select)
    ok = [r for r in runs if r['status'] == 'ok']
    lines = [f'# 정답 실험 설정 측정 결과 ({model_name})', '',
             f'목표 상위범주 {cond["targets"]}, 최대 {cond["max_epochs"]:g}에폭, 손실 {cond["loss"]}'
             f'{" (가중치 " + format(runs[0]["spec"]["weight"], "g") + "배)" if cond["loss"] == "weighted" else ""}, 검증셋 기준. '
             f'채널 선택 {"그래디언트 에너지 순" if cond["select"] == "grad" else "무작위"}. '
             '회복량 = 목표 범주 평균 정확도 변화(%p). 검출 한계 = 2·√(사진별 시드 평균 변화² 평균÷n)·100, '
             'n = 목표 범주 사진 수 (시드 1개면 2·√(불일치율÷n)·100).'
             + (f' (다른 조건의 실행 {cond["skipped_other_runs"]}개는 제외)' if cond['skipped_other_runs'] else ''), '']

    # 1) 학습률: 1에폭 후 전체 하락 ≤ 1%p (모든 단위), 그중 최종 전체 검증 정확도 최고 [문서]
    lrs = sorted({r['spec']['lr'] for r in runs})
    lines += ['## 1. 학습률', '', '| 학습률 | 발산 | 1에폭 전체 변화 최저 (%p) | 최종 전체 정확도 평균 (%) | 최종 회복량 평균 (%p) | 기준 |',
              '| --- | --- | --- | --- | --- | --- |']
    lr_ok = {}
    for cur in lrs:
        rs = [r for r in runs if r['spec']['lr'] == cur]
        div = sum(r['status'] != 'ok' for r in rs)
        good = [r for r in rs if r['status'] == 'ok']
        if not good:
            lines.append(f'| {cur:g} | {div} | – | – | – | 미충족 (발산) |')
            continue
        d1 = min(_at(r, 1)[0]['overall_change'] for r in good)
        fin = float(np.mean([r['curve'][-1]['overall'] for r in good]))
        rec = float(np.mean([r['curve'][-1]['recovery'] for r in good]))
        passed = div == 0 and d1 >= -LR_DROP_LIMIT
        lr_ok[cur] = (passed, fin, rec)
        lines.append(f'| {cur:g} | {div} | {d1:+.2f} | {fin:.2f} | {rec:+.2f} | {"충족" if passed else "미충족"} |')
    cand = {k: v for k, v in lr_ok.items() if v[0]}
    best_lr = max(cand, key=lambda k: (cand[k][1], cand[k][2])) if cand else None   # 동점이면 회복량 큰 쪽
    lines += ['', f'→ 추천 학습률: **{best_lr:g}**' if best_lr is not None else
              '→ 기준을 만족하는 학습률 없음: 더 낮은 학습률을 추가해 다시 측정', '']
    if lr is not None:
        if lr not in lr_ok:
            raise ValueError(f'학습률 {lr}로 성공한 실행이 없음. 측정된 값: {sorted(lr_ok)}')
        lines += [f'※ 지정한 학습률 **{lr:g}**로 이후 단계를 진행 (자동 추천: {best_lr if best_lr is not None else "없음"})', '']
        best_lr = lr
    if best_lr is None:
        return _finish(root, model_name, lines, write, None)

    # 2) 에폭: 약한 범주 검증 정확도가 정체되는 가장 작은 후보 (다음 후보와의 차이 < 검출 한계) [문서]
    lines += ['## 2. 에폭 (추천 학습률)', '', '| 단위 | K | ' + ' | '.join(f'{e}에폭 회복' for e in EPOCH_CANDIDATES) +
              ' | 정체 시점 | 비고 |', '|' + ' --- |' * (len(EPOCH_CANDIDATES) + 4)]
    per_unit_epoch = []
    for r in [r for r in ok if r['spec']['lr'] == best_lr]:
        cands = [e for e in EPOCH_CANDIDATES if e <= r['spec']['max_epochs']]
        vals, plateau, note = [], None, ''
        for j, e in enumerate(cands):
            row, i = _at(r, e)
            vals.append(f'{row["recovery"]:+.2f}')
            if plateau is None and j + 1 < len(cands):
                row2, i2 = _at(r, cands[j + 1])
                tmask = _target_mask(r)
                dl = detection_limit(r['corrects'][i][tmask], r['corrects'][i2][tmask], r.get('n_seeds', 1))
                if row2['target'] - row['target'] < max(dl, 1e-9):
                    plateau = e
        if plateau is None:
            plateau = cands[-1] if cands else r['spec']['max_epochs']
            note = (f'{cands[-1]}에폭까지 계속 오름 → 더 긴 에폭 검토' if len(cands) > 1
                    else '비교할 다음 후보 없음 (max_epochs를 늘려 측정)')
        per_unit_epoch.append(plateau)
        lines.append(f'| {r["spec"]["unit"]} | {r["spec"]["k"]:,} | ' + ' | '.join(vals + [''] * (len(EPOCH_CANDIDATES) - len(vals)))
                     + f' | {plateau} | {note} |')
    best_ep = max(per_unit_epoch) if per_unit_epoch else None
    lines += ['', f'→ 추천 에폭: **{best_ep}** (모든 단위가 정체에 도달하는 가장 큰 값)', '']

    # 3) K: 대표 단위 회복량 1개 이상이 검출 한계 이상, 단위 간 차이도 검출 한계 이상 [문서]
    lines += ['## 3. 예산 K (추천 학습률·에폭)', '', '| K | 단위별 회복량 (%p) | 검출 한계 (%p) | 최대 회복 ≥ 한계 | 단위 간 차이 ≥ 한계 | 기준 |',
              '| --- | --- | --- | --- | --- | --- |']
    best_k = None
    for k in sorted({r['spec']['k'] for r in ok}):
        rs = [r for r in ok if r['spec']['k'] == k and r['spec']['lr'] == best_lr]
        if not rs:
            continue
        recs, dls = {}, []
        for r in rs:
            row, i = _at(r, best_ep)
            tmask = _target_mask(r)
            recs[r['spec']['unit']] = row['recovery']
            dls.append(detection_limit(r['corrects'][0][tmask], r['corrects'][i][tmask], r.get('n_seeds', 1)))
        dl = float(np.mean(dls))
        spread = max(recs.values()) - min(recs.values())
        a = max(recs.values()) > 0 and max(recs.values()) >= dl          # 회복이 0이면 한계가 0이어도 통과시키지 않음
        b = len(recs) > 1 and spread > 0 and spread >= dl
        passed = a and b
        if passed and best_k is None:
            best_k = k
        lines.append(f'| {k:,} | ' + ', '.join(f'{u} {v:+.2f}' for u, v in recs.items()) +
                     f' | {dl:.2f} | {"예" if a else "아니오"} | {"예" if b else "아니오"} | {"충족" if passed else "미충족"} |')
    lines += ['', f'→ 추천 K: **{best_k:,}**' if best_k else
              '→ 기준을 만족하는 K 없음: 모두 한계 미만이면 K 상향, 단위 간 차이가 없으면 K 재검토', '']

    # 4) 비용 참고: 1회 시간·메모리
    lines += ['## 4. 1회 학습 비용 (추천 학습률)', '', '| 단위 | K | 초/에폭 | 최대 GPU 메모리 (MB) |', '| --- | --- | --- | --- |']
    for r in [r for r in ok if r['spec']['lr'] == best_lr]:
        mem = f'{r["peak_mem_mb"]:.0f}' if r.get('peak_mem_mb') else '–'
        lines.append(f'| {r["spec"]["unit"]} | {r["spec"]["k"]:,} | {r["sec_per_epoch"]:.1f} | {mem} |')
    lines += ['', '※ 목표 범주를 검증셋으로 골랐다면 검증 회복량에 평균으로의 회귀가 섞인다. 최종 회복량은 테스트셋으로 잰다.']
    return _finish(root, model_name, lines, write, {'lr': best_lr, 'epochs': best_ep, 'k': best_k, **cond})


def _target_mask(run):
    """저장된 정답 벡터는 전체 검증 이미지 순서. 목표 범주 이미지만 고르기 위해 검증 상위범주 라벨을 읽는다."""
    root = Path(run['_root'])
    coarse = np.load(root / 'splits/val_coarse_labels.npy')
    return np.tile(np.isin(coarse, run['spec']['targets']), run.get('n_seeds', 1))   # 합친 결과는 시드 수만큼 이어 붙임


# ----------------------------------------------------------------------------- 시드 합치기 (시드 평균 판정)
MERGE_NUM = ('overall', 'target', 'other', 'recovery', 'other_change', 'overall_change')


def merge_seeds(root, models, out_name):
    """같은 조건(단위·K·학습률·목표·에폭)의 시드별 결과를 하나로 합쳐 analyze()가 시드 평균으로 판정하게 한다.
    곡선 값은 시드 평균, 정답 벡터는 시드 순서로 이어 붙인다 → detection_limit가 n_seeds로 다시 나눠
    사진별 시드 평균 변화와 실제 사진 수 n으로 검출 한계를 계산한다 (같은 사진을 시드 수만큼 세지 않음) (B·C 권고: 약점 3~4%p ≈ 시드 하나의 검출 한계라 회복 판정은 시드 평균)."""
    base = Path(root) / OUT_DIR
    out = base / out_name
    out.mkdir(parents=True, exist_ok=True)
    stems = set.intersection(*[{p.stem for p in (base / m).glob('*.json')} for m in models])
    n = 0
    for st in sorted(stems):
        rs = [json.loads((base / m / f'{st}.json').read_text(encoding='utf-8')) for m in models]
        if 'spec' not in rs[0]:
            continue
        rec = dict(rs[0], spec=dict(rs[0]['spec'], model=out_name), n_seeds=len(models), sources=list(models))
        if any(r.get('status') != 'ok' for r in rs):
            rec['status'] = 'diverged'
        else:
            T = min(len(r['curve']) for r in rs)
            rec['curve'] = [dict(rs[0]['curve'][i], dl_vs_prev=None, per_superclass=None,
                                 **{k: float(np.mean([r['curve'][i][k] for r in rs])) for k in MERGE_NUM}) for i in range(T)]
            rec['sec_per_epoch'] = float(np.mean([r['sec_per_epoch'] for r in rs]))
            rec['peak_mem_mb'] = max((r.get('peak_mem_mb') or 0) for r in rs)
            zs = [np.load(base / m / f'{st}.npz') for m in models]
            np.savez_compressed(out / f'{st}.npz', corrects=np.concatenate([z['corrects'][:T] for z in zs], axis=1),
                                epochs=zs[0]['epochs'][:T])
        (out / f'{st}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
        n += 1
    print(f'합침: {n}개 조건 × {len(models)}시드 → {out}')
    return out


def _finish(root, model_name, lines, write, rec):
    text = '\n'.join(lines)
    print(text)
    if write:
        p = Path(root) / OUT_DIR / model_name / 'summary.md'
        p.write_text(text + '\n', encoding='utf-8')
        if rec:
            (p.parent / 'recommended.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
        print(f'\n저장: {p}')
    return rec


# ----------------------------------------------------------------------------- 2차 일정(D-02)
def schedule(root, model_name, seeds=5, n_units=None, epochs=None, k=None, gpu_hours_per_week=None, write=True):
    """2차 학습량 = 사전 선택(비교 단위 수 × 시드) + 사후 되돌리기용 전체 FT(목표·기준 2회 × 시드).
    1회 시간은 측정값(추천 학습률 실행들의 초/에폭 중앙값)을 쓴다. 전체 FT도 역전파가 전체를 지나므로 같은 시간으로 근사 [임의]."""
    from .units import build_units
    root = Path(root)
    rec_p = root / OUT_DIR / model_name / 'recommended.json'
    rec = json.loads(rec_p.read_text()) if rec_p.exists() else {}
    epochs = epochs or rec.get('epochs')
    k = k or rec.get('k')
    if not (epochs and k):
        raise ValueError('epochs와 k가 필요합니다 (analyze()의 추천값이 없으면 직접 지정).')
    runs, _ = _select(_load_runs(root, model_name), rec.get('targets'), rec.get('max_epochs'), select=rec.get('select'))
    runs = [r for r in runs if r['status'] == 'ok' and (not rec or r['spec']['lr'] == rec.get('lr'))]
    if not runs:
        raise ValueError('시간을 잴 성공한 실행이 없습니다. run()을 먼저 실행하세요.')
    sec_ep = float(np.median([r['sec_per_epoch'] for r in runs]))
    if n_units is None:
        src = runs[0].get('sources', [model_name])[0]                       # 합친 결과면 첫 시드 체크포인트로 단위 크기 계산
        model = load_model(root / 'checkpoints' / f'{src}.pt', torch.device('cpu'))
        n_units = sum(u['params'] >= k for u in build_units(model.width)[0])
    pre = n_units * seeds
    post = 2 * seeds
    per_run_min = sec_ep * epochs / 60
    total_h = (pre + post) * per_run_min / 60
    lines = [f'# 2차 학습량 ({model_name} 측정 기준)', '',
             '| 항목 | 값 |', '| --- | --- |',
             f'| 예산 K / 에폭 | {k:,} / {epochs} |',
             f'| 비교 단위 수 (K 이상) | {n_units} |',
             f'| 시드 | {seeds} |',
             f'| 사전 선택 학습 | {n_units} × {seeds} = {pre}회 |',
             f'| 목표·기준 전체 FT | 2 × {seeds} = {post}회 |',
             f'| 1회 시간 (측정 중앙값) | {per_run_min:.1f}분 ({sec_ep:.1f}초/에폭) |',
             f'| 합계 | {pre + post}회, 약 {total_h:.1f}시간 |']
    if gpu_hours_per_week:
        lines.append(f'| 팀 GPU 가용 {gpu_hours_per_week}시간/주 기준 | 약 {total_h / gpu_hours_per_week:.1f}주 |')
    lines += ['', '※ 사후 되돌리기 자체(델타 정렬·K개 유지)는 학습이 아니라 계산이라 제외. s4·s5 체인 학습(A)은 별도.',
              '※ 압축 0.7로 바뀌면 단위 크기·K가 달라지므로 0.7 체크포인트로 run → analyze → schedule을 다시 한다.']
    text = '\n'.join(lines)
    print(text)
    if write:
        p = root / OUT_DIR / model_name / 'schedule.md'
        p.write_text(text + '\n', encoding='utf-8')
        print(f'\n저장: {p}')
    return {'runs': pre + post, 'hours': total_h, 'min_per_run': per_run_min}


# ----------------------------------------------------------------------------- 자체 점검
def selftest(width=8):
    """가짜 CIFAR 형식 데이터와 무작위 체크포인트로 run → analyze → schedule 전체를 CPU에서 돌려 본다.
    확인: (1) 마스크 밖 불변 (2) 평가 시점·회복량 계산 (3) 재실행 시 건너뛰기 (4) 기준 적용과 파일 저장."""
    import pickle
    import shutil
    import tempfile
    from .model import ResNet18
    from .units import k_rule

    tmp = Path(tempfile.mkdtemp(prefix='gt_setup_test_'))
    try:
        rng = np.random.default_rng(0)
        n, n_val = 1200, 400                                       # 학습 800장(배치 128 → 7스텝/에폭), 검증 400장
        fine = rng.integers(0, N_COARSE, n)                        # 테스트용: 20개 클래스만 써서 빨리 배우게 함
        coarse = fine.copy()
        templ = rng.integers(0, 256, (N_COARSE, 3072))             # 클래스마다 고정 무늬 + 잡음 → 학습하면 정확도가 실제로 변함
        imgs = np.clip(0.5 * templ[fine] + 0.5 * rng.integers(0, 256, (n, 3072)), 0, 255).astype(np.uint8)
        (tmp / 'data/cifar-100-python').mkdir(parents=True)
        with open(tmp / 'data/cifar-100-python/train', 'wb') as f:
            pickle.dump({b'data': imgs, b'fine_labels': fine.tolist(), b'coarse_labels': coarse.tolist()}, f)
        (tmp / 'splits').mkdir()
        (tmp / 'configs').mkdir()
        (tmp / 'checkpoints').mkdir()
        val_idx, train_idx = np.arange(n_val), np.arange(n_val, n)
        np.savez(tmp / 'splits/split_v1.npz', train_idx=train_idx)
        np.save(tmp / 'splits/val_indices.npy', val_idx)
        np.save(tmp / 'splits/val_labels.npy', fine[val_idx])
        np.save(tmp / 'splits/val_coarse_labels.npy', coarse[val_idx])
        (tmp / 'configs/reference.json').write_text(json.dumps(
            {'mean': [0.5071, 0.4865, 0.4409], 'std': [0.2673, 0.2564, 0.2762], 'momentum': 0.9, 'weight_decay': 5e-4}))
        torch.manual_seed(0)
        model = ResNet18(width)                                    # '압축 모델' 흉내: 전체를 잠깐 학습해 둔 체크포인트
        from .indicators_k import _batches, _load_train
        cfg = json.loads((tmp / 'configs/reference.json').read_text())
        xt, yt, ct = _load_train(tmp, tmp / 'data', torch.device('cpu'))
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        model.train()
        for xb, yb, _ in _batches(xt, yt, ct, cfg, 120, 123):    # 어느 정도 학습된 상태로 저장
            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()
        torch.save({'width': width, 'model': model.state_dict()}, tmp / 'checkpoints/test_s1.pt')
        ks = k_rule(width)
        kw = dict(targets=[0, 1], data_dir=tmp / 'data', units=['block0', 'block7', 'fc'], ks=ks,
                  lrs=[0.05, 0.005], max_epochs=20, device='cpu')
        run(tmp, 'test_s1', **kw)
        out = tmp / OUT_DIR / 'test_s1'
        n_files = len(list(out.glob('*.json')))
        run(tmp, 'test_s1', **kw)                                  # 두 번째는 전부 건너뛰어야 함
        assert len(list(out.glob('*.json'))) == n_files, '재실행 때 결과가 새로 생김'
        rs = [json.loads(p.read_text()) for p in out.glob('*.json')]
        assert all(r['status'] == 'ok' for r in rs)
        assert all(r['curve'][0]['recovery'] == 0 and r['curve'][-1]['epoch'] == 20 for r in rs)
        assert all(r['spec']['select'] == 'grad' and r['selected_energy'] > 0 for r in rs), '그래디언트 선택이 안 됨'
        run(tmp, 'test_s1', **{**kw, 'units': ['fc'], 'lrs': [0.005], 'select': 'random'})   # 1차 방식(무작위)과 공존
        n_files += 1
        assert any(abs(r['curve'][-1]['overall_change']) > 0 for r in rs), '학습해도 정확도가 전혀 안 변함 (테스트 데이터 문제)'
        steps = {r['steps'] for r in rs}
        assert steps == {20 * rs[0]['steps_per_epoch']}, steps
        run(tmp, 'test_s1', **{**kw, 'targets': [2], 'units': ['fc'], 'lrs': [0.005], 'max_epochs': 1})   # 다른 조건 섞기
        try:
            analyze(tmp, 'test_s1', write=False)
            raise AssertionError('목표 범주가 섞였는데 오류가 안 남')
        except ValueError as e:
            print(f'(의도한 오류 확인) {e}')
        analyze(tmp, 'test_s1', targets=[0, 1])                    # 자동 추천 경로
        rec = analyze(tmp, 'test_s1', lr=0.005, targets=[0, 1])   # 학습률 지정 경로 → 에폭·K 단계까지
        assert rec['lr'] == 0.005 and rec['epochs'] in EPOCH_CANDIDATES and rec['targets'] == [0, 1], rec
        schedule(tmp, 'test_s1', seeds=5, epochs=rec['epochs'], k=rec['k'] or ks[1])
        print(f'\nPASS: 학습 {n_files}회(단위×K×학습률), 마스크 밖 불변 확인, 재실행 건너뛰기, 분석·일정 파일 생성')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description='정답 실험 설정 측정 (D-01·D-02)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('run')
    a.add_argument('--root', default='.')
    a.add_argument('--model', required=True)
    a.add_argument('--targets', type=int, nargs='+', required=True)
    a.add_argument('--data-dir', default=None)
    a.add_argument('--units', nargs='+', default=['block0', 'block7', 'fc'])
    a.add_argument('--ks', type=int, nargs='+', default=[18432])
    a.add_argument('--lrs', type=float, nargs='+', default=[0.01, 0.001])
    a.add_argument('--max-epochs', type=float, default=20)
    a.add_argument('--loss', choices=['weighted', 'plain'], default='weighted')
    a.add_argument('--weight', type=float, default=WEAK_WEIGHT)
    a.add_argument('--device', default=None)
    a.add_argument('--overwrite', action='store_true')
    a.add_argument('--select', choices=['grad', 'random'], default='grad', help='채널 선택: 그래디언트 에너지 순(기본) 또는 무작위(1차 방식)')
    a.add_argument('--freeze-bn-stats', action='store_true', help='이전 BN 고정 조건 재현')
    a.add_argument('--bn-momentum', type=float, default=0.1)
    a.add_argument('--lr-schedule', choices=['linear', 'constant'], default='linear')
    b = sub.add_parser('analyze')
    b.add_argument('--root', default='.')
    b.add_argument('--model', required=True)
    b.add_argument('--lr', type=float, default=None, help='학습률을 직접 지정해 에폭·K 단계 진행')
    b.add_argument('--targets', type=int, nargs='+', default=None, help='결과 폴더에 목표 범주 조합이 여러 개일 때 지정')
    b.add_argument('--select', choices=['grad', 'random'], default=None, help='채널 선택 방식이 섞여 있을 때 지정 (기본: grad 우선)')
    c = sub.add_parser('schedule')
    c.add_argument('--root', default='.')
    c.add_argument('--model', required=True)
    c.add_argument('--seeds', type=int, default=5)
    c.add_argument('--epochs', type=float, default=None)
    c.add_argument('--k', type=int, default=None)
    c.add_argument('--gpu-hours-per-week', type=float, default=None)
    m = sub.add_parser('merge', help='시드별 결과를 합쳐 시드 평균으로 판정할 폴더를 만든다')
    m.add_argument('--root', default='.')
    m.add_argument('--models', nargs='+', required=True)
    m.add_argument('--out', required=True)
    sub.add_parser('selftest')
    x = ap.parse_args()
    if x.cmd == 'run':
        run(x.root, x.model, x.targets, x.data_dir, x.units, x.ks, x.lrs, x.max_epochs, x.loss, x.weight, x.device, x.overwrite, x.select,
            x.freeze_bn_stats, x.bn_momentum, x.lr_schedule)
    elif x.cmd == 'analyze':
        analyze(x.root, x.model, lr=x.lr, targets=x.targets, select=x.select)
    elif x.cmd == 'merge':
        merge_seeds(x.root, x.models, x.out)
    elif x.cmd == 'schedule':
        schedule(x.root, x.model, x.seeds, epochs=x.epochs, k=x.k, gpu_hours_per_week=x.gpu_hours_per_week)
    else:
        selftest()


if __name__ == '__main__':
    main()
