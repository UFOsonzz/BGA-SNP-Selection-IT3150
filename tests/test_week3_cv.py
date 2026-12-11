import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import week3_cv as w


class Week3Tests(unittest.TestCase):
    def test_nested_split_coverage_and_reproducibility(self):
        meta=pd.DataFrame({'population':np.repeat(['a','b','c','d'],30),
                           'superpopulation':np.repeat(['AFR','AFR','EUR','EUR'],30)})
        first=w.make_manifest(meta,[42,2024,2026],5,3)
        self.assertEqual(first,w.make_manifest(meta,[42,2024,2026],5,3))
        self.assertNotEqual(first[0]['test'],first[5]['test'])
        with self.assertRaises(AssertionError):
            broken=json.loads(json.dumps(first))
            broken[0]['inner'][0]['train'].append(broken[0]['test'][0])
            w.verify_manifest(meta,broken,[42,2024,2026],5,3)

    def test_fast_information_is_equivalent_to_sklearn(self):
        rng=np.random.default_rng(123)
        for _ in range(30):
            a,b=rng.integers(0,9,200),rng.integers(0,5,200)
            self.assertAlmostEqual(w.discrete_mi(a,b,9,5),mutual_info_score(a,b),places=12)

    def test_pair_screen_keeps_complementary_xor_pair(self):
        x=np.tile([[0,0],[0,1],[1,0],[1,1]],(30,1))
        y=np.tile([0,1,1,0],30)
        x=np.column_stack([x,np.zeros(len(x))])
        joint,red=w.pair_screen(x,y)
        self.assertAlmostEqual(joint[0,1],np.log(2))
        self.assertEqual(w.shortlist_moves([(0,1),(0,2),(1,2)],[],[dict(pair_joint=joint,redundancy=red)],1),[(0,1)])

    def test_outer_test_changes_cannot_change_selected_panels(self):
        rng=np.random.default_rng(123)
        n=120
        meta=pd.DataFrame(dict(sample=[f'id{i}' for i in range(n)],
                               population=np.repeat(['p0','p1','p2'],40),
                               superpopulation=np.repeat(['A','B','C'],40)))
        x=rng.integers(0,3,(n,6))
        x[:,0]=np.arange(n)//40
        frame=pd.DataFrame(x,columns=[f'rs{i}' for i in range(6)])
        frame.insert(0,'sample',meta['sample'])
        split=w.make_manifest(meta,[42],2,2)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            outputs=[]
            for repeat in [0,1]:
                data=root/f'data{repeat}';data.mkdir()
                changed_meta=meta.copy();changed_frame=frame.copy()
                if repeat:
                    test=split['test']
                    changed_meta.loc[test,'superpopulation']=changed_meta.loc[test,'superpopulation'].map({'A':'B','B':'C','C':'A'})
                    changed_frame.iloc[test,1:]=rng.integers(0,3,(len(test),6))
                changed_meta.to_csv(data/'samples.csv',index=False)
                changed_frame.to_csv(data/'kidd_dosage.csv',index=False)
                a=SimpleNamespace(data=data,output=root/f'run{repeat}',outer_folds=2,inner_folds=2,max_k=4,
                                  margin=.01,seeds=[42],pair_candidates=3,xgb_device='cpu',gpu_devices=['cuda:0'],
                                  weights=root/'unused.ckpt',workers=1,deadline=float('inf'))
                w.run_fold(a,split,'kidd','xgboost')
                folder=a.output/'kidd_xgboost_s42_f0'
                frozen=json.loads((folder/'frozen_selection.json').read_text())
                outputs.append(frozen)
                complete=json.loads((folder/'complete.json').read_text())
                self.assertEqual(complete['frozen_sha256'],w.digest(folder/'frozen_selection.json'))
                self.assertEqual(complete['n_test'],len(split['test']))
            self.assertEqual(outputs[0]['chosen_k'],outputs[1]['chosen_k'])
            # Timings differ, but every chosen rsID and all inner accuracies agree.
            for method in w.METHODS:
                for k,panel in outputs[0]['panels'][method].items():
                    other=outputs[1]['panels'][method][k]
                    self.assertEqual(panel['rsids'],other['rsids'])
                    self.assertEqual(panel['inner_metric']['accuracy'],other['inner_metric']['accuracy'])


if __name__=='__main__':
    unittest.main()
