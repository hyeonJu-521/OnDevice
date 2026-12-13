"""Audit and package completed uniform ten-epoch results for Git and a release."""
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import run_block345_uniform_e10 as U
import evaluate_block345_uniform_e10_test as E

ROOT=U.ROOT
REPO=ROOT.parent
PUB=ROOT/'results/block345_uniform_e10_publication'
TAG='block345-e10-2026-12-13'
ARCHIVE=REPO/f'project/downloads/{TAG}.zip'


def main():
    plan=json.loads(U.PLAN.read_text())
    test_dir=ROOT/'results/block345_uniform_e10_final_test'
    summary=json.loads((test_dir/'summary.json').read_text())
    for pre in [U.PREFIX,E.PREFIX]:
        state=json.loads((ROOT/f'results/{pre}_status.json').read_text())
        assert state['status']=='complete'
    assert summary['completed_recovery_models']==66 and len(summary['parents'])==8
    entries=E.inventory();row_by_hash={r['checkpoint_sha256']:r for r in summary['runs']}
    paths=set();git_paths=set();checkpoint_paths=set();corrects={};predictions={}
    truth=coarse=None
    for rec_path in sorted(test_dir.glob('*.json')):
        rec=json.loads(rec_path.read_text())
        if 'checkpoint_path' not in rec:continue
        output=rec_path.with_suffix('.npz');assert U.R.sha(output)==rec['npz_sha256']
        checkpoint=ROOT/rec['checkpoint_path'];assert U.R.sha(checkpoint)==rec['checkpoint_sha256']
        with np.load(output) as z:
            logits=z['logits'];assert logits.shape==(10000,100) and np.isfinite(logits).all()
            if truth is None:truth=z['labels'].copy();coarse=z['coarse'].copy()
            assert np.array_equal(truth,z['labels']) and np.array_equal(coarse,z['coarse'])
            predictions[checkpoint.stem]=logits.argmax(1).astype(np.uint8)
            corrects[checkpoint.stem]=predictions[checkpoint.stem]==truth
        paths.update([rec_path,output,checkpoint]);git_paths.add(rec_path);checkpoint_paths.add(checkpoint)
    assert len(predictions)==74 and len(checkpoint_paths)==74
    for e in entries:
        v=U.V.verify(plan,e['spec']);rec=v['record'];assert rec['steps']==3520 and rec['spec']['max_epochs']==10 and rec['device']=='mps'
        checkpoint=ROOT/'checkpoints'/Path(rec['checkpoint_path']).name
        score=E.metrics(corrects[checkpoint.stem],corrects[e['spec'].model],coarse,e['spec'].targets)
        row=row_by_hash[rec['checkpoint_sha256']]
        for k,value in score.items():assert np.allclose(value,row['metrics'][k],atol=1e-10),k
        file=U.R.result_path(e['spec']);paths.update([file,file.with_suffix('.npz')]);git_paths.update([file,file.with_suffix('.npz')])
    PUB.mkdir(exist_ok=True)
    compact=PUB/'test_predictions.npz';names=sorted(predictions)
    np.savez_compressed(compact,models=np.array(names),predictions=np.stack([predictions[n] for n in names]),corrects=np.stack([corrects[n] for n in names]),labels=truth,coarse=coarse,indices=np.arange(10000))
    paths.add(compact);git_paths.add(compact)
    for p in test_dir.iterdir():
        if p.is_file() and p.suffix in ['.json','.csv']:
            paths.add(p);git_paths.add(p)
    for pre in [U.PREFIX,E.PREFIX]:
        for suffix in ['_status.json','_console.log','_summary.json']:
            p=ROOT/f'results/{pre}{suffix}'
            if p.exists():paths.add(p);git_paths.add(p)
    for p in [ROOT/'docs/D_block345_전체10에폭_MPS_검증결과.md',ROOT/'docs/D_block345_전체10에폭_MPS_테스트평가.md']:
        paths.add(p);git_paths.add(p)
    for folder,pattern in [('src','*.py'),('scripts','*.py'),('configs','*.json'),('splits','*.npz'),('splits','*.npy'),('splits','*.json'),('results/selection_cache','*')]:
        for p in (ROOT/folder).glob(pattern):
            if p.is_file() and 'test_' not in p.name:paths.add(p)
    for p in [U.PLAN,E.PLAN,REPO/'docs/PRD/README.md',ROOT/'requirements.txt']:paths.add(p)
    manifest=dict(created_at=U.R.now(),scope='66 uniform ten-epoch MPS recovery models plus eight parent test evaluations',
        train_plan_sha256=U.R.sha(U.PLAN),test_plan_sha256=U.R.sha(E.PLAN),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        model_count=74,recovery_runs=66,epochs=10,steps=3520,eval_split='test',test_images=10000,target_images=1500,
        artifacts=[dict(path=str(p.relative_to(REPO)),bytes=p.stat().st_size,sha256=U.R.sha(p),in_git=p in git_paths) for p in sorted(paths)])
    artifact_manifest=PUB/'artifact_manifest.json';U.R.save(artifact_manifest,manifest);git_paths.add(artifact_manifest)
    ARCHIVE.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for p in sorted(paths|{artifact_manifest}):archive.write(p,str(p.relative_to(REPO)))
    with zipfile.ZipFile(ARCHIVE) as archive:assert archive.testzip() is None
    release=PUB/'archive.json';U.R.save(release,dict(publication_status='local_archive_only',archive_path=str(ARCHIVE.relative_to(REPO)),asset_name=ARCHIVE.name,archive_bytes=ARCHIVE.stat().st_size,archive_sha256=U.R.sha(ARCHIVE),artifact_manifest_sha256=U.R.sha(artifact_manifest)))
    git_paths.add(release)
    Path('/private/tmp/block345_e10_git_paths.json').write_text(json.dumps([str(p.relative_to(REPO)) for p in sorted(git_paths)],ensure_ascii=False))
    print(f'Audit passed: 66 training records, 74 prediction sets. Git artifacts {len(git_paths)}; release ZIP {ARCHIVE.stat().st_size/1e6:.1f} MB',flush=True)
    print(ARCHIVE,flush=True)


if __name__=='__main__':main()
