"""compare.py — 압축 0.5 대 0.7 비교 (C-01 근거 + C-04 지표). 선행연구에 맞춘 설정(K 예산 기준 지표)만 비교한다.

실행 (GPU 권장):
    from src import compare as CP
    CP.run(PROJECT, [('0.5', 'prune_ft_s1', []),                  # (압축 표기, 체크포인트 이름, B의 약한 상위범주 번호)
                     ('0.7', 'prune_ft_w19_s1', [0])], data_dir=DATA)
- K는 두 가지로 잰다 [임의]:
  (규칙) 모델마다 문서 규칙 K(BN 크기, 가장 작은 블록 크기) → 0.5: 4,800/18,432, 0.7(폭 19): 2,850/6,498
  (공통) 모든 모델에 같은 K = 각 규칙 K의 최솟값 → 압축률이 달라도 같은 업데이트 개수로 비교
- 결과: indicators/compare_compression.csv  (모델별 indicators/topk_grad_*.json도 저장)
- 약한 상위범주 판정 자체는 B(paired.py) 결과를 그대로 받는다(C가 다시 계산하지 않음, 문서 3-4).
"""
from pathlib import Path

import numpy as np
import torch

from . import indicators_k as IK
from .units import k_rule


def _width(root, name):
    return int(torch.load(Path(root) / 'checkpoints' / f'{name}.pt', map_location='cpu', weights_only=True)['width'])


def run(root, runs, data_dir=None, device=None):
    """runs: [(압축 표기, 체크포인트 이름, 약한 상위범주 번호 목록)]"""
    import pandas as pd
    rules = {name: k_rule(_width(root, name)) for _, name, _ in runs}
    common = [min(r[0] for r in rules.values()), min(r[1] for r in rules.values())]
    rows = []
    for label, name, weak in runs:
        ks = sorted(set(rules[name]) | set(common))
        out = IK.topk_grad(root, name, data_dir=data_dir, device=device, ks=ks, weak=weak or None)
        for key in ['full'] + ks:
            o = out[str(key)]
            kind = '단위 전체' if key == 'full' else ('규칙+공통' if key in rules[name] and key in common
                                                      else '규칙' if key in rules[name] else '공통')
            o1 = out.get('O1', {}).get(str(key), {})
            rows.append({'압축': label, '모델': name, 'K': key, 'K 종류': kind,
                         '① 범주 대 전체 (중앙)': round(float(np.nanmedian(o['ref'])), 3),
                         '② 안정성 (중앙)': round(float(np.nanmedian(o['stab'])), 3),
                         '③ 범주끼리 (중앙)': round(float(np.nanmedian(o['pair'])), 3),
                         '깊이순 (중앙)': round(float(np.nanmedian(o['depth'])), 3),
                         '1위 단위': ', '.join(f'{u} {o["top"].count(u)}' for u in sorted(set(o['top']))),
                         '약한 범주': ' '.join(map(str, weak)) if weak else '없음',
                         'O1 (약한 묶음 대 전체)': round(o1['rho_weak_vs_all'], 3) if o1 else None,
                         'O1 안정성': round(o1['stability_weak'], 3) if o1 else None})
    df = pd.DataFrame(rows)
    path = Path(root) / 'indicators' / 'compare_compression.csv'       # [임의]
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'\n===== 압축 0.5 대 0.7 (공통 K {common}) =====')
    print(df.drop(columns=['모델']).to_string(index=False))
    print(f'저장: {path}')
    return df
