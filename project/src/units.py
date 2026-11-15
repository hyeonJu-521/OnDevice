"""units.py — C-02: 업데이트 단위 목록·크기표와 예산 K 후보를 만들어 units/units.json 으로 저장한다.

실행(GPU 불필요): 터미널  python -m src.units --root .   /  Colab  from src import units as U; U.main('프로젝트 경로')
- 단위(문서): stem, 블록 0~7, fc, BN만  → 11개. 모든 파라미터가 정확히 한 단위에 속한다(겹침·누락 없음).
  블록 i = layer{i//2+1}.{i%2} 의 conv 가중치(conv1, conv2, 있으면 shortcut conv). 블록 안 BN은 '블록'이 아니라 'BN만' 단위에 넣는다.
- 크기는 A의 압축 모델 ResNet18(width=32) 기준이며, 문서의 크기표와 일치하는지 자동으로 확인한다.
- K 후보(문서): 4,800 (BN만 포함 비교) / 18,432 (블록 단위만 비교). 최종 K는 D의 설정 측정(10/26)에서 확정한다.
- 이 파일은 C-03(update_mask.py)이 단위별 파라미터 이름을 읽는 데도 쓴다.
"""
import argparse
import json
from pathlib import Path

from .model import ResNet18

PRUNED_WIDTH = 32          # [임의] A의 reference.json pruned_width. 압축 모델 폭 (64→32 = 압축 0.5). 압축 0.7은 폭 19
K_CANDIDATES = [4800, 18432]   # [문서] 폭 32(압축 0.5)의 예산 K 후보. 다른 폭은 k_rule()로 같은 규칙을 적용
# [문서] 문서의 단위 크기표. 코드로 센 값이 이와 다르면 오류를 낸다.
DOC_SIZES = {'stem': 864, 'block0': 18432, 'block1': 18432, 'block2': 57344, 'block3': 73728,
             'block4': 229376, 'block5': 294912, 'block6': 917504, 'block7': 1179648,
             'fc': 25700, 'bn': 4800}


def unit_of(name):
    """파라미터 이름 → 단위 이름. 모든 파라미터가 하나로 정해져야 한다."""
    if name.startswith(('bn1.', 'fc.')) or '.bn' in name or 'shortcut.1.' in name:
        return 'fc' if name.startswith('fc.') else 'bn'
    if name == 'conv1.weight':
        return 'stem'
    layer, block = name.split('.')[0], int(name.split('.')[1])      # 예: layer3.1.conv2.weight
    return f'block{(int(layer[-1]) - 1) * 2 + block}'


def k_rule(width=PRUNED_WIDTH):
    """[문서 규칙] K ≤ 비교 단위 중 가장 작은 크기 → [BN 포함 비교: BN 크기, 블록 단위만 비교: 가장 작은 블록 크기].
    폭 32에서는 문서 값 [4,800, 18,432]과 같다."""
    s = {u['name']: u['params'] for u in build_units(width)[0]}
    return [s['bn'], min(s[f'block{i}'] for i in range(8))]


def build_units(width=PRUNED_WIDTH):
    model = ResNet18(width)
    units = {}
    for name, p in model.named_parameters():
        u = units.setdefault(unit_of(name), {'name': unit_of(name), 'params': 0, 'tensors': []})
        u['params'] += p.numel()
        u['tensors'].append({'name': name, 'shape': list(p.shape), 'numel': p.numel()})
    order = ['stem'] + [f'block{i}' for i in range(8)] + ['fc', 'bn']
    units = [units[k] for k in order]
    total = sum(p.numel() for p in model.parameters())
    assert sum(u['params'] for u in units) == total, '단위 합이 전체 파라미터 수와 다름'
    names = [t['name'] for u in units for t in u['tensors']]
    assert len(names) == len(set(names)) == len(list(model.named_parameters())), '단위 겹침/누락'
    for u in (units if width == 32 else []):               # 문서 표는 폭 32 기준이라 그때만 대조
        assert u['params'] == DOC_SIZES[u['name']], f"{u['name']}: 코드 {u['params']} != 문서 {DOC_SIZES[u['name']]}"
    return units, total


def k_table(units, ks=K_CANDIDATES):
    """K 후보별로 K 이상인 단위(비교 가능)와 K보다 작은 단위(합치거나 참고용), 단위 안에서 학습되는 비율."""
    out = []
    for k in ks:
        ok = [u for u in units if u['params'] >= k]
        small = [u['name'] for u in units if u['params'] < k]
        out.append({'K': k, 'eligible': [u['name'] for u in ok], 'too_small': small,
                    'fraction_of_unit_percent': {u['name']: round(100 * k / u['params'], 2) for u in ok}})
    return out


def main(root='.', width=PRUNED_WIDTH):
    """root: project 폴더 경로. 터미널에서는 --root, Colab에서는 main('/content/drive/MyDrive/project')처럼 호출."""
    root = Path(root)
    units, total = build_units(width)
    result = {'model': f'ResNet18(width={width})', 'total_params': total, 'units': units,
              'k_candidates': k_table(units, k_rule(width))}
    path = root / 'units' / ('units.json' if width == 32 else f'units_w{width}.json')   # [임의] 폭 32 외에는 이름에 폭 표기
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'저장: {path}  (단위 {len(units)}개, 전체 {total:,}개)')
    print(f"{'단위':8s}{'파라미터':>12s}{'전체 대비':>10s}")
    for u in units:
        print(f"{u['name']:8s}{u['params']:>12,d}{100 * u['params'] / total:>9.2f}%")
    for k in result['k_candidates']:
        print(f"\nK={k['K']:,}: 비교 가능 {len(k['eligible'])}개 {k['eligible']}\n  K보다 작아 제외: {k['too_small'] or '없음'}")
        print('  단위 안에서 학습되는 비율(%):', k['fraction_of_unit_percent'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--width', type=int, default=PRUNED_WIDTH)
    a = ap.parse_args()
    main(a.root, a.width)
