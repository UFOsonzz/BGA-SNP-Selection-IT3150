import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from prepare_data import encode_call,harmonize_dosage
from common import fit_qc,information,mrmr,wilson
from greedy import best_addition,pair_path

class PipelineTests(unittest.TestCase):
    def test_allele_order_and_dosage(self):
        self.assertEqual([encode_call(c,'A','G') for c in ['AA','AG','GA','GG']],[0,1,1,2])
        self.assertEqual(encode_call('A/G','A','G'),1)
    def test_missing_is_not_reference(self):
        self.assertTrue(np.isnan(encode_call('./.','A','G')))
        with self.assertRaises(ValueError):encode_call('AT','A','G')
    def test_qc_and_imputer_use_only_train(self):
        train=np.array([[0,1,0],[1,1,0],[2,1,1],[1,1,2]],float)
        keep,imp,_,_=fit_qc(train)
        self.assertEqual(keep.tolist(),[True,False,True])
        self.assertEqual(imp.transform([[np.nan,np.nan]]).tolist(),[[1,0]])
        # Validation values cannot alter the fitted mode or retained mask.
        imp.transform([[2,2],[2,2]])
        self.assertEqual(imp.statistics_.tolist(),[1,0])
    def test_joint_information_detects_xor(self):
        x=np.tile([[0,0],[0,1],[1,0],[1,1]],(100,1));y=np.tile([0,1,1,0],100)
        mi,red,pairs=information(x,y)
        self.assertTrue(np.allclose(mi,0));self.assertAlmostEqual(pairs[0][2],np.log(2))
    def test_redundant_pair_has_no_extra_information(self):
        y=np.tile([0,1],100);x=np.column_stack([y,y]);mi,red,pairs=information(x,y)
        self.assertAlmostEqual(pairs[0][2],0)
    def test_mrmr_penalizes_duplicate(self):
        mi=np.array([.8,.8,.7]);red=np.array([[0,.8,.1],[.8,0,.1],[.1,.1,0]])
        self.assertEqual(mrmr(mi,red)[:2],[0,2])
    def test_exhaustive_pairs_and_accuracy_not_f1(self):
        calls=[]
        def score(cols):
            calls.append(cols)
            return dict(accuracy=.9 if cols==(3,4) else .5,macro_f1=0 if cols==(3,4) else 1)
        best=best_addition([],5,score)
        self.assertEqual(len(calls),10)
        self.assertEqual(best['added'],[3,4])
        self.assertEqual(best['candidates_evaluated'],10)
    def test_pair_is_evaluated_with_current_panel(self):
        calls=[]
        def score(cols):
            calls.append(cols)
            return dict(accuracy=.9 if cols==(0,1,3,4) else .5)
        b=best_addition([0,1],5,score)
        self.assertEqual(set(calls),{(0,1,2,3),(0,1,2,4),(0,1,3,4)})
        self.assertEqual(b['added'],[3,4])
    def test_pair_tie_is_deterministic(self):
        self.assertEqual(best_addition([],4,lambda c:dict(accuracy=.5))['added'],[0,1])
    def test_pair_stop_on_accuracy_threshold(self):
        trace,met=pair_path(6,lambda c:dict(accuracy=.8 if len(c)==2 else .95),.94)
        self.assertTrue(met)
        self.assertEqual([len(t['columns']) for t in trace],[2,4])
        self.assertEqual([t['candidates_evaluated'] for t in trace],[15,6])
    def test_pair_does_not_sneak_in_singletons_or_stop_on_plateau(self):
        trace,met=pair_path(5,lambda c:dict(accuracy=.4),.9)
        self.assertFalse(met)
        self.assertEqual([len(t['added']) for t in trace],[2,2])
        self.assertEqual(trace[-1]['columns'],[0,1,2,3])
    def test_classifiers_have_independent_greedy_paths(self):
        a=best_addition([],4,lambda c:dict(accuracy=float(c==(0,1))))
        b=best_addition([],4,lambda c:dict(accuracy=float(c==(2,3))))
        self.assertEqual(a['added'],[0,1]);self.assertEqual(b['added'],[2,3])
    def test_counted_allele_harmonization(self):
        a=np.array([0,1,2,np.nan])
        np.testing.assert_equal(harmonize_dosage(a,'G','A','G'),a)
        np.testing.assert_equal(harmonize_dosage(a,'A','A','G'),[2,1,0,np.nan])
    def test_harmonization_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):harmonize_dosage([0,3],'A','A','G')
        with self.assertRaises(ValueError):harmonize_dosage([0,1],'T','A','G')
    def test_wilson(self):
        lo,hi=wilson(95,100);self.assertLess(lo,.95);self.assertGreater(hi,.95)

if __name__=='__main__':unittest.main()
