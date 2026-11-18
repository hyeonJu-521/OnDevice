"""Wait for all ten-epoch results, verify them, then replace the published five-epoch reports."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
OUT = PROJECT / 'results/gt_setup/prune_ft_p07_s1'
LOG = PROJECT / 'results/block345_s1_console.log'
NEW_LOG = PROJECT / 'results/block345_s1_console_10.log'
STATUS = PROJECT / 'downloads/block345_10_status.json'


def record(status, **extra):
    STATUS.write_text(json.dumps({'status': status, **extra}, ensure_ascii=False, indent=2) + '\n')


def finalize():
    record('waiting_for_training')
    paths = [OUT / f'block{i}_k6498_lr0.001_w4_t15-8-12_e10_sg.json' for i in (3, 4, 5)]
    for _ in range(1440):  # At most two hours, retain old results on timeout/error.
        if NEW_LOG.exists():
            shutil.copyfile(NEW_LOG, LOG)
        ready = True
        for path in paths:
            if not path.exists():
                ready = False
                continue
            try:
                r = json.loads(path.read_text())
            except json.JSONDecodeError:
                ready = False
                continue
            if r.get('status') != 'ok':
                raise RuntimeError(f'Training failed: {path}: {r.get("error")}')
        if ready:
            break
        time.sleep(5)
    else:
        raise TimeoutError('Training results not complete after two hours; five-epoch files retained')
    subprocess.run([sys.executable, str(PROJECT / 'scripts/summarize_block345.py')], cwd=REPO, check=True)
    updates = {}
    for p in [REPO / 'README.md', PROJECT / 'README.md', PROJECT / 'docs/gt_setup.md',
              PROJECT / 'docs/block345_run.md', PROJECT / 'docs/D_실험설정.md']:
        s = p.read_text()
        s = s.replace('5에폭', '10에폭').replace('총 1,760스텝', '총 3,520스텝')
        s = s.replace('마지막 5에폭', '마지막 10에폭')
        s = s.replace('이번 실험은 상위 PRD의 10에폭 예산을 사용했습니다. 원래 HB-D-PART의 `gt_setup.md`에 있던 10에폭 재측정안과는 조건이 다릅니다.',
                      '사용자가 5에폭 예비 결과를 확인한 뒤 10에폭 후속 실험을 요청했습니다. 팀의 PRD 기본 5에폭 결정을 바꾼 것이 아니라 이번 세 단위의 학습 길이만 확장한 것입니다.')
        if p.name in ('README.md', 'gt_setup.md'):
            s += '\n이번 문서와 결과는 원래 출발 모델에서 새로 실행한 10에폭 기준입니다. 기존 5에폭 결과는 Git 커밋 `c2a63af`에 보존했습니다. 테스트셋은 평가하지 않았습니다.\n'
        if p.name == 'D_실험설정.md':
            marker = '## 예측 기록과 해석 범위'
            s = s.split(marker)[0] + marker + '''\n\n최초 5에폭 예측은 `predictions/block345_s1_v1.json`과 커밋 `3b0844b`에 보존했습니다. 이미 그 세 단위의 5에폭 결과를 확인한 뒤, 사용자 요청에 따른 10에폭 후속 계획을 `predictions/block345_s1_v2.json`에 새 버전으로 기록하고 학습 전에 커밋했습니다. 따라서 이번 결과를 완전한 사전 예측 검증으로 표현하지 않습니다. 최초 지표 순위는 block3 > block4 > block5입니다.\n\n이번 실행은 5에폭 체크포인트의 재개가 아니라 원래 출발 모델에서 각 10에폭을 새로 실행한 것입니다. 팀 PRD의 기본 5에폭 프로토콜이나 최종 K를 확정·변경하지 않습니다. 기존 5에폭 결과는 Git 커밋 `c2a63af`에 보존했으며 현재 결과 파일과 문서는 10에폭으로 교체했습니다. 한 시드·세 단위의 예비 결과이므로 정답 순위 안정성과 최종 예측 판정을 확정하지 않습니다.\n\n[실행 결과](D_실행결과.md) · [재현 방법](../README.md)\n'''
        if p.name == 'block345_run.md':
            s = s.replace('예측 잠금 커밋은 `3b0844b`입니다.', '최초 5에폭 예측은 `3b0844b`, 10에폭 후속 계획은 `predictions/block345_s1_v2.json`에 기록했습니다.')
        updates[p] = s
    for p, content in updates.items():
        p.write_text(content)
    for p in OUT.glob('block[345]_k6498_lr0.001_w4_t15-8-12_e5_sg.*'):
        p.unlink()
    if NEW_LOG.exists():
        shutil.copyfile(NEW_LOG, LOG)
        NEW_LOG.unlink()
    stage = ['README.md', 'project/README.md', 'project/docs/D_실험설정.md', 'project/docs/D_실행결과.md',
             'project/docs/gt_setup.md', 'project/docs/block345_run.md', 'project/results/gt_setup',
             'project/results/block345_summary.json', 'project/results/block345_manifest.json',
             'project/results/block345_s1_console.log', 'project/scripts/summarize_block345.py',
             'project/scripts/finalize_block345_10.py']
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPO, text=True).strip() == 'JH-D-PART'
    subprocess.run(['git', 'add', '--', *stage], cwd=REPO, check=True)
    subprocess.run(['git', 'diff', '--cached', '--check'], cwd=REPO, check=True)
    subprocess.run(['git', 'commit', '-m', 'Replace five-epoch block3-5 results with verified ten-epoch runs'], cwd=REPO, check=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    record('complete', git_commit=commit)
    print('REPLACEMENT COMPLETE', commit, flush=True)


if __name__ == '__main__':
    try:
        finalize()
    except Exception as exc:
        record('failed', error=str(exc))
        raise
