"""update_mask.py — C-03: 단위(units.json)별로 K개 파라미터만 업데이트되게 하는 마스킹.

쓰는 법 (학습 코드는 A의 train.py 그대로, 아래 3줄만 추가):
    masks = make_masks(model, 'block5', k=18432)      # 단위 block5에서 정확히 18,432개 선택
    um = UpdateMask(model, masks)                     # 선택 밖 파라미터 동결 + BN 통계 고정
    um.attach(optimizer)                              # optimizer.step() 직후 마스크 밖 값을 원래대로 복원 (스케줄러보다 먼저)
- 선택 방식 [임의]: 단위 안의 '출력 채널'(conv는 필터 1개, fc는 클래스 1행, BN/bias는 원소 1개)을 시드 고정 무작위 순서로 담다가,
  K를 채우는 마지막 채널은 앞부분만 포함해서 합이 K와 정확히 같게 한다(채널 크기가 달라 딱 맞지 않기 때문).
- 마스크 밖이 안 바뀌게 하는 장치 2가지(그래디언트 0만으로는 부족하다):
  (1) weight decay와 momentum이 그래디언트 0인 값도 바꾸므로 step 직후 복원한다.  (2) BN 통계(running_mean/var)는 학습 모드 forward마다 갱신되므로 모든 BN을 통계 고정으로 둔다.
- GPU 불필요(테스트는 CPU). 실제 학습에 붙일 때만 GPU.  검증: selftest()  (Colab에서 M.selftest())
"""
import torch

from .units import unit_of

MASK_SEED = 0   # [임의] 채널 선택 순서용 난수 시드. 시드 s1~s5 모두 같은 값을 쓰면 모델이 달라도 같은 채널이 뽑힌다


def make_masks(model, unit, k, seed=MASK_SEED, scores=None):
    """단위 `unit`의 파라미터 중 정확히 k개를 고르는 불리언 마스크 {파라미터 이름: 같은 모양의 bool 텐서}.
    단위에 속하지 않은 파라미터는 마스크에 넣지 않는다(= 전부 동결).
    scores=None  : 채널을 시드 고정 무작위 순서로 고른다.
    scores={이름: 텐서}(예: 목표 손실의 그래디언트): 채널 에너지(제곱합)가 큰 순서로 고르고, 마지막 채널은 |값|이 큰 원소부터 [임의].
                   indicators_k의 K 기준 지표와 같은 규칙이므로, 지표가 잰 K개와 정답 실험이 학습하는 K개가 일치한다."""
    params = {n: p for n, p in model.named_parameters() if unit_of(n) == unit}
    if not params:
        raise ValueError(f'단위 {unit}에 파라미터가 없음')
    items = []                                   # (이름, 출력 채널 번호, 채널 크기)
    for n, p in params.items():
        for c in range(p.shape[0]) if p.dim() > 1 else range(p.numel()):
            items.append((n, c, p[c].numel() if p.dim() > 1 else 1))
    total = sum(s for _, _, s in items)
    if not 0 < k <= total:
        raise ValueError(f'K={k}는 단위 {unit} 크기 {total} 범위 밖')
    if scores is None:
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(items), generator=g).tolist()
    else:
        def _row(n, c):
            v = scores[n].detach().cpu()
            return v[c].reshape(-1) if v.dim() > 1 else v.reshape(-1)[c:c + 1]
        energy = torch.stack([_row(n, c).pow(2).sum() for n, c, _ in items])
        order = torch.argsort(energy, descending=True).tolist()
    masks = {n: torch.zeros_like(p, dtype=torch.bool) for n, p in params.items()}
    left = k
    for i in order:
        n, c, size = items[i]
        take = min(size, left)                   # 마지막 채널은 앞부분 take개만
        m = masks[n]
        if m.dim() > 1 and scores is not None and take < size:          # 마지막 채널: |값|이 큰 원소부터
            top = torch.argsort(scores[n].detach().cpu()[c].reshape(-1).abs(), descending=True)[:take]
            m[c].view(-1)[top] = True
        elif m.dim() > 1:
            m[c].view(-1)[:take] = True
        else:
            m.view(-1)[c] = True
        left -= take
        if left == 0:
            break
    assert sum(int(m.sum()) for m in masks.values()) == k
    return masks


def grad_scores(model, loss):
    """선택 점수용 그래디언트 {이름: 텐서}. loss: 목표 손실(예: 검증셋 약한 범주 평균 CE). 모델 값은 바꾸지 않는다."""
    model.zero_grad(set_to_none=True)
    loss.backward()
    out = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out


def count_updated(masks):
    return sum(int(m.sum()) for m in masks.values())


class UpdateMask:
    """masks 밖의 파라미터 값과 BN 통계가 학습 중 변하지 않게 한다."""

    def __init__(self, model, masks, freeze_bn_stats=True):
        self.model, self.masks, self.handles = model, masks, []
        self.ref = {}
        for n, p in model.named_parameters():
            m = masks.get(n)
            if m is None or not m.any():
                p.requires_grad_(False)                       # 선택이 없는 텐서는 통째로 동결
                continue
            p.requires_grad_(True)
            if not m.all():                                   # 일부만 선택된 텐서: 그래디언트 마스킹 + 복원용 원본
                self.handles.append(p.register_hook(lambda g, mm=m: g * mm))
                self.ref[n] = p.detach().clone()
        self.bn_momentum, self.bn_count = {}, {}
        if freeze_bn_stats:
            # BN은 학습 모드(배치 통계로 정규화)로 두되 momentum=0으로 running 통계 갱신을 막는다.
            # (eval 모드로 학습하면 running_var가 거의 0인 채널에서 값이 폭주해 NaN이 남 — prune_ft_s1에서 확인)
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    self.bn_momentum[name] = mod.momentum
                    self.bn_count[name] = mod.num_batches_tracked.clone()
                    mod.momentum = 0.0

    @torch.no_grad()
    def restore(self):
        """마스크 밖 원소를 학습 전 값으로 되돌린다(weight decay·momentum 영향 제거)."""
        params = dict(self.model.named_parameters())
        for n, ref in self.ref.items():
            m = self.masks[n]
            params[n].copy_(torch.where(m, params[n], ref))
        mods = dict(self.model.named_modules())
        for name, cnt in self.bn_count.items():                 # 횟수 버퍼도 원래대로 (momentum=0이라 계산에는 안 쓰임)
            mods[name].num_batches_tracked.copy_(cnt)

    def attach(self, optimizer):
        """optimizer.step() 직후에 restore()가 자동 호출되게 한다. LR 스케줄러를 만들기 전에 호출."""
        self.handles.append(optimizer.register_step_post_hook(lambda opt, a, kw: self.restore()))

    def remove(self):
        for h in self.handles:
            h.remove()
        mods = dict(self.model.named_modules())
        for name, mom in self.bn_momentum.items():
            mods[name].momentum = mom


# ----------------------------------------------------------------------------- 검증
def _snapshot(model):
    return ({n: p.detach().clone() for n, p in model.named_parameters()},
            {n: b.detach().clone() for n, b in model.named_buffers()})


def _train_steps(model, optimizer, steps=3, batch=8):
    g = torch.Generator().manual_seed(1)
    model.train()
    for _ in range(steps):
        x = torch.randn(batch, 3, 32, 32, generator=g)
        y = torch.randint(0, 100, (batch,), generator=g)
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()


def _check(model, before, masks, strict_buffers=True):
    """(마스크 밖 값이 전부 그대로인가, 마스크 안에서 바뀐 원소 수, BN 버퍼가 그대로인가)"""
    p0, b0 = before
    outside_same, inside_changed = True, 0
    for n, p in model.named_parameters():
        m = masks.get(n, torch.zeros_like(p, dtype=torch.bool))
        outside_same &= torch.equal(p.detach()[~m], p0[n][~m])
        inside_changed += int((p.detach()[m] != p0[n][m]).sum())
    buffers_same = all(torch.equal(b, b0[n]) for n, b in model.named_buffers())
    return outside_same, inside_changed, buffers_same


def selftest(width=32, ks=None, momentum=0.9, weight_decay=5e-4):
    """모든 단위 × K 후보에서 검증한다. A의 학습 설정(SGD momentum 0.9, wd 5e-4)과 같은 옵티마이저 사용."""
    from .model import ResNet18
    from .units import build_units
    from .units import k_rule
    ks = ks or k_rule(width)
    units, _ = build_units(width)
    sizes = {u['name']: u['params'] for u in units}
    n_ok = 0
    for unit in sizes:
        for k in ks:
            if sizes[unit] < k:
                continue
            torch.manual_seed(0)
            model = ResNet18(width)
            masks = make_masks(model, unit, k)
            assert count_updated(masks) == k, f'{unit} K={k}: 선택 개수 불일치'
            assert all(unit_of(n) == unit for n in masks), f'{unit}: 다른 단위 파라미터가 섞임'
            before = _snapshot(model)
            um = UpdateMask(model, masks)
            opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1,
                                  momentum=momentum, weight_decay=weight_decay)
            um.attach(opt)
            _train_steps(model, opt)
            same, changed, buf = _check(model, before, masks)
            assert same, f'{unit} K={k}: 마스크 밖 값이 바뀜'
            assert buf, f'{unit} K={k}: BN 통계가 바뀜'
            assert changed > 0, f'{unit} K={k}: 마스크 안이 전혀 학습되지 않음'
            n_ok += 1
    print(f'PASS (폭 {width}, K {ks}): 단위×K {n_ok}개 조합에서 선택 개수=K, 마스크 밖 값·BN 통계 불변, 마스크 안 학습됨')

    # 그래디언트 순서 선택: 지표(indicators_k.topk_energy)가 잰 K개와 마스크가 고른 K개의 에너지가 같은지
    from .indicators_k import topk_energy
    torch.manual_seed(0)
    model = ResNet18(width).eval()
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 100, (16,))
    sc = grad_scores(model, torch.nn.functional.cross_entropy(model(x), y))
    for unit in ('block2', 'block7', 'fc'):
        for k in ks:
            if sizes[unit] < k:
                continue
            masks = make_masks(model, unit, k, scores=sc)
            assert count_updated(masks) == k
            e_mask = sum(float(sc[n][m].pow(2).sum()) for n, m in masks.items())
            names = [n for n in masks]
            assert abs(e_mask - topk_energy(sc, names, k)) <= 1e-6 * max(1.0, e_mask), (unit, k)
    print('PASS: 그래디언트 순서 선택이 K개를 정확히 고르고, 지표(K 기준)가 잰 K개와 같은 원소를 고름')

    # 필요성 확인: 복원(attach)과 BN 통계 고정이 없으면 마스크 밖이 실제로 바뀌는지
    torch.manual_seed(0)
    model = ResNet18(width)
    masks = make_masks(model, 'block2', ks[1])
    before = _snapshot(model)
    um = UpdateMask(model, masks, freeze_bn_stats=False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1,
                          momentum=momentum, weight_decay=weight_decay)       # attach 안 함
    _train_steps(model, opt)
    same, _, buf = _check(model, before, masks)
    assert not same and not buf, '복원·BN 고정 없이도 안 바뀌면 이 테스트가 아무것도 못 잡는 것'
    print('확인: 복원·BN 고정을 빼면 마스크 밖 값(weight decay)과 BN 통계가 실제로 바뀜 → 두 장치가 필요')


if __name__ == '__main__':
    selftest()
