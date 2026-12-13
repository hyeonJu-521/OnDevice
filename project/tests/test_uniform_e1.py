import hashlib
import io
import json
import pickle
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_block345_uniform_e1 as U
import evaluate_block345_uniform_e1_test as E

class UniformEpochChecks(unittest.TestCase):
    def test_all_comparisons_use_same_one_epoch_protocol(self):
        p=json.loads(U.PLAN.read_text());rows=list(U.M.specs(p))
        self.assertEqual(len(rows),66)
        self.assertTrue(all(s.max_epochs==1 and s.k==6498 and s.lr_schedule=='linear' and not s.freeze_bn_stats for c,seed,s in rows))
        counts=Counter(c.rsplit('_w',1)[0] for c,seed,s in rows)
        self.assertEqual(dict(counts),{'FT_A':30,'KD_A':18,'KD_B':18})
        ready=0
        for c,seed,spec in rows:
            if U.M.R.result_path(spec).exists():
                v=U.V.verify(p,spec);ready+=1
                self.assertEqual(v['record']['steps'],352)
                self.assertEqual(v['record']['final_lr'],0)
                self.assertEqual(v['record']['device'],'mps')
        self.assertGreaterEqual(ready,28)

    def test_test_inventory_excludes_all_longer_epoch_models(self):
        rows=E.inventory()
        self.assertEqual(len(rows),66)
        self.assertEqual(len({r['spec'].model for r in rows}),8)
        self.assertTrue(all(r['spec'].max_epochs==1 for r in rows))
        self.assertFalse(any(r['spec'].freeze_bn_stats for r in rows))

    def test_synthetic_test_loader_checks_official_dimensions(self):
        # Generated zeros and labels only: does not open real test data.
        mapping=json.loads((E.ROOT/'splits/coarse_map.json').read_text())
        y=np.repeat(np.arange(100),100)
        coarse=np.array([mapping[str(k)] for k in y])
        data=pickle.dumps({b'data':np.zeros((10000,3072),dtype=np.uint8),b'fine_labels':y.tolist(),b'coarse_labels':coarse.tolist()})
        with tempfile.TemporaryDirectory() as folder:
            archive=Path(folder)/'synthetic.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                info=tarfile.TarInfo('cifar-100-python/test');info.size=len(data);tar.addfile(info,io.BytesIO(data))
            plan={'dataset':{'archive_md5':hashlib.md5(archive.read_bytes()).hexdigest(),'archive_sha256':E.R.sha(archive),'member':'cifar-100-python/test','test_md5':hashlib.md5(data).hexdigest()}}
            with patch.object(E,'ARCHIVE',archive),patch.object(E,'dependencies_ready',return_value=True):
                x,labels,groups,digest=E.load_test(plan)
            self.assertEqual(tuple(x.shape),(10000,3,32,32))
            self.assertEqual(int(np.isin(groups,[15,8,12]).sum()),1500)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
