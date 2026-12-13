from pathlib import Path
import csv,sys
import os
import numpy as np
import torch
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path('block012_k6498').resolve()))
from src import block_ft as bf
from src import gt_setup as gt

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)
data_dir=Path('data')
repo=Path('results')
with (repo/'per_seed_requested_test.csv').open(encoding='utf8') as f:
 rows=list(csv.DictReader(f))
assert len(rows)==66
out=Path('reevaluation')
out.mkdir(exist_ok=False)
print(f'{device}: evaluating {len(rows)} runs',flush=True)
baseline_cache={}
report=[]
with torch.inference_mode():
 for row in rows:
  model_id=row['model']
  root=Path('block012_k6498' if model_id=='prune_ft' else 'block012_k6498_kd07')
  s=row['seed']
  checkpoint=f'prune_ft_p07_s{s}' if model_id=='prune_ft' else f'prune_kd_s{s}'
  ckpt=root/'checkpoints'/f'{checkpoint}.pt'
  x,y,coarse=bf.load_test(root,data_dir) if not report or root!=prev_root else (x,y,coarse)
  prev_root=root
  targets=list(map(int,row['targets'].split('-')))
  assert len(y)==10000 and np.isin(coarse,targets).sum()==1500
  raw=repo/row['result_npz']
  stem=raw.stem
  key=(checkpoint,row['targets'])
  model=gt.load_model(ckpt,device)
  if key not in baseline_cache:
   baseline_cache[key]=gt.evaluate(model,x,y,coarse,targets,device)
  start=baseline_cache[key]
  delta=torch.load(raw.with_name(stem+'_delta.pt'),map_location=device,weights_only=True)
  bn=torch.load(raw.with_name(stem+'_bn.pt'),map_location=device,weights_only=True)
  for name,p in model.named_parameters():
   if name in delta:
    p.add_(delta[name])
  model.load_state_dict({**model.state_dict(),**bn})
  final=gt.evaluate(model,x,y,coarse,targets,device)
  reeval=np.stack([start['correct'],final['correct']])
  with np.load(raw) as z:
   mismatches=np.count_nonzero(reeval!=z['test_corrects'],axis=1)
  np.savez_compressed(out/f'{checkpoint}_{stem}.npz',test_corrects=reeval)
  report.append(dict(model=model_id,targets=row['targets'],block=row['block'],seed=s,weight=row['weight'],**bf._test_row(final,start),baseline_mismatches=int(mismatches[0]),final_mismatches=int(mismatches[1])))
  if len(report)%6==0:
   print(f'{len(report)}/{len(rows)}',flush=True)
with (out/'test_reevaluation.csv').open('w',encoding='utf8',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=report[0].keys())
 writer.writeheader()
 writer.writerows(report)
print('Baseline disagreements:',sum(r['baseline_mismatches'] for r in report),'Final disagreements:',sum(r['final_mismatches'] for r in report),flush=True)
