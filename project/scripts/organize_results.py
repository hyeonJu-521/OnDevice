"""Apply consistent report titles and build a navigable view of recorded results.

Run after any summarize script. Original JSON, manifests, logs and prediction
snapshots keep their bytes and names so their recorded hashes remain valid.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'

EXPERIMENTS = [
    dict(id='recovery_prune-ft_p07_s1_t15-8-12_w4_bn-fixed_lr-constant',
         model='Prune FT 0.7', seeds='s1', targets='15·8·12', weights='4배',
         bn='고정', lr='상수', runs=3, report='D_실행결과.md',
         prefix='block345', log='block345_s1_console.log'),
    dict(id='recovery_prune-ft_p07_s1_t15-8-12_w4_bn-update_lr-linear',
         model='Prune FT 0.7', seeds='s1', targets='15·8·12', weights='4배',
         bn='갱신', lr='선형 감소', runs=3, report='D_BN갱신_선형LR_재실험결과.md',
         prefix='block345_bn01_linear', log='block345_s1_bn01_linear_console.log'),
    dict(id='recovery_prune-ft_p07_s1_t15-8-12_w1_bn-update_lr-linear',
         model='Prune FT 0.7', seeds='s1', targets='15·8·12', weights='1배',
         bn='갱신', lr='선형 감소', runs=3, report='D_가중1배_대조실험결과.md',
         prefix='block345_weight1_bn01_linear', log='block345_s1_weight1_bn01_linear_console.log'),
    dict(id='recovery_prune-kd_p07_s3_t15-8-12_w1-vs-4_bn-update_lr-linear',
         model='Prune KD 0.7', seeds='s3', targets='15·8·12', weights='1배·4배',
         bn='갱신', lr='선형 감소', runs=6, report='D_KD07_s3_가중1배4배_실험결과.md',
         prefix='block345_kd_p07_s3_bn01_linear', log='block345_kd_p07_s3_bn01_linear_console.log'),
    dict(id='recovery_prune-kd_p07_s1-3_t0-15-16_w1-vs-4_bn-update_lr-linear',
         model='Prune KD 0.7', seeds='s1~s3', targets='0·15·16', weights='1배·4배',
         bn='갱신', lr='선형 감소', runs=18, report='D_KD07_s123_목표0-15-16_가중1배4배_실험결과.md',
         prefix='block345_kd_p07_s123_t0-15-16_bn01_linear', log='block345_kd_p07_s123_t0-15-16_bn01_linear_console.log'),
]


def link(source, dest):
    if dest.is_symlink():
        dest.unlink()
    elif dest.exists():
        raise FileExistsError(f'Refusing to replace a regular file: {dest}')
    dest.symlink_to(os.path.relpath(source, dest.parent))


def main():
    lines = ['# 실험 결과 목록', '',
             '제목 순서: **실험 종류 | 출발 모델 | 모델 시드 | 목표 상위범주 | 손실 가중치 | BN·LR 조건**.', '',
             '## 회복 실험: 검증셋 평가', '',
             '공통 조건은 block3·4·5 각각 독립 학습, K 후보 6,498, 10에폭, '
             '초기 LR 0.001, 배치·증강 시드 0입니다. BN 갱신 조건의 momentum은 0.1입니다. '
             'KD는 출발 모델의 학습 방식이며 회복 학습에는 가중 CE를 사용합니다.', '',
             '| 출발 모델 | 모델 시드 | 목표 범주 | 가중치 | BN / LR | 실행 수 | 보고서 | 정리 폴더 | 원본 요약 JSON |',
             '| --- | --- | --- | --- | --- | ---: | --- | --- | --- |']
    catalog = []
    for exp in EXPERIMENTS:
        title = (f'회복 실험 결과 | {exp["model"]} | {exp["seeds"]} | 목표 {exp["targets"]}'
                 f' | 가중 {exp["weights"]} | BN {exp["bn"]}·LR {exp["lr"]}')
        report = ROOT / 'docs' / exp['report']
        text = report.read_text()
        assert text.startswith('# '), report
        report.write_text('# ' + title + '\n' + text.split('\n', 1)[1])
        summary = RESULTS / f'{exp["prefix"]}_summary.json'
        runs = json.loads(summary.read_text())['runs']
        assert len(runs) == exp['runs'], summary
        for rec in runs:
            spec = rec['spec']
            assert spec['k'] == 6498 and spec['max_epochs'] == 10
            assert spec['unit'] in ['block3', 'block4', 'block5']
            assert '·'.join(map(str, spec['targets'])) == exp['targets']
            assert spec.get('freeze_bn_stats', True) == (exp['bn'] == '고정')
            assert spec.get('lr_schedule', 'constant') == ('constant' if exp['lr'] == '상수' else 'linear')
        folder = RESULTS / 'experiments' / exp['id']
        folder.mkdir(parents=True, exist_ok=True)
        artifacts = {'summary.json': summary, 'manifest.json': RESULTS / f'{exp["prefix"]}_manifest.json',
                     'console.log': RESULTS / exp['log']}
        for name, source in artifacts.items():
            assert source.exists(), source
            link(source, folder / name)
        report_relative = os.path.relpath(report, folder)
        (folder / 'README.md').write_text(
            f'# {title}\n\nblock3·4·5 각각 독립 학습 · K 후보 6,498 · 10에폭 · '
            f'배치·증강 시드 0 · 검증셋 · 총 {exp["runs"]}회.\n\n'
            f'[결과 보고서]({report_relative}) · [요약 JSON](summary.json) · '
            '[산출물 manifest](manifest.json) · [실행 로그](console.log)\n\n'
            'JSON과 로그는 기존 산출물에 대한 상대 심볼릭 링크입니다. '
            'manifest 내부의 산출물 경로는 project/ 기준입니다.\n')
        lines.append(f'| {exp["model"]} | {exp["seeds"]} | {exp["targets"]} | {exp["weights"]}'
                     f' | {exp["bn"]} / {exp["lr"]} | {exp["runs"]}'
                     f' | [보고서](../docs/{exp["report"]}) | [폴더](experiments/{exp["id"]}/README.md)'
                     f' | [{summary.name}]({summary.name}) |')
        catalog.append({**exp, 'title': title, 'units': ['block3', 'block4', 'block5'],
                        'k_candidate': 6498, 'epochs': 10, 'eval_split': 'val',
                        'summary_path': str(summary.relative_to(ROOT)),
                        'report_path': str(report.relative_to(ROOT))})
    baseline = RESULTS / 'experiments/training_base-prune-ft-prune-kd_s1-3_e60_val-test'
    baseline.mkdir(parents=True, exist_ok=True)
    link(RESULTS / 'final_evaluation.json', baseline / 'final_evaluation.json')
    link(RESULTS / 'log.csv', baseline / 'training_log.csv')
    (baseline / 'README.md').write_text(
        '# 기본 학습 결과 | 원본·Prune FT·Prune KD | s1~s3 | 전체 100클래스 | 60에폭 | 검증·테스트\n\n'
        'A파트의 9개 모델 기본 학습·최종 평가입니다.\n\n'
        '[A파트 보고서](../../../docs/A_실행결과.md) · [최종 평가 JSON](final_evaluation.json) · '
        '[학습 실행 기록](training_log.csv)\n')
    baseline_report = ROOT / 'docs/A_실행결과.md'
    baseline_text = baseline_report.read_text()
    baseline_report.write_text(
        '# 기본 학습 결과 | 원본·Prune FT·Prune KD | s1~s3 | 전체 100클래스 | 60에폭 | 검증·테스트\n'
        + baseline_text.split('\n', 1)[1])
    lines += ['', '목표 범주: **0 수생 포유류 · 8 대형 육식동물 · 12 중형 포유류 · '
              '15 파충류 · 16 작은 포유류**. 시드는 출발 모델의 학습 시드입니다. '
              '실행 수 = 모델 시드 수 × 블록 3개 × 가중치 수입니다.', '',
              '## 원본·압축 모델 학습: A파트 기존 최종 평가', '',
              '**기본 학습 결과 | 원본·Prune FT·Prune KD | s1~s3 | 전체 100클래스 | '
              '60에폭 | 검증·테스트**', '',
              '[A파트 보고서](../docs/A_실행결과.md) · [최종 평가 JSON](final_evaluation.json) · '
              '[학습 실행 기록](log.csv) · [인계 검증](handoff_check.json) · '
              '[정리 폴더](experiments/training_base-prune-ft-prune-kd_s1-3_e60_val-test/README.md)', '',
              '`final_evaluation.json`은 A파트의 원본·압축 모델 9개 최종 평가입니다. '
              '위 10에폭 회복 실험의 평가와 구분합니다.', '',
              '## 제목과 파일 이름 규칙', '',
              '- `recovery_prune-ft` / `recovery_prune-kd`: 회복 실험과 출발 모델.',
              '- `p07`, `s1-3`, `t0-15-16`, `w1-vs-4`: 프루닝 강도, 모델 시드, 목표 범주, 비교 가중치.',
              '- `bn-fixed` / `bn-update`, `lr-constant` / `lr-linear`: BN 고정·갱신과 학습률 일정.',
              '- 실험별 폴더의 `summary.json`, `manifest.json`, `console.log`는 기존 산출물을 가리킵니다. '
              '원본 파일명·측정값·해시·예측 기록은 유지합니다.', '',
              '보고서를 재생성한 뒤 프로젝트 저장소 루트에서 '
              '`.venv-ft/bin/python project/scripts/organize_results.py`를 실행하면 제목과 목록이 다시 적용됩니다.', '']
    (RESULTS / 'README.md').write_text('\n'.join(lines))
    (RESULTS / 'experiment_catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n')
    print(f'Organized {len(catalog)} recovery experiments; original measurements preserved.')


if __name__ == '__main__':
    main()
