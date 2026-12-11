import sys,unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from week3_classification_metrics import from_confusion


class ClassificationMetricsTests(unittest.TestCase):
    def check_reference(self,cm):
        overall,classes=from_confusion(cm)
        truth=np.repeat(np.arange(5),cm.sum(axis=1))
        pred=np.concatenate([np.repeat(np.arange(5),row) for row in cm])
        for average in ['macro','weighted']:
            ref=precision_recall_fscore_support(truth,pred,labels=range(5),average=average,zero_division=0)
            np.testing.assert_allclose([overall[f'{average}_{m}'] for m in ['precision','recall','f1']],ref[:3],rtol=0,atol=1e-12)
        self.assertAlmostEqual(overall['weighted_recall'],overall['accuracy'])
        return overall

    def test_imbalanced_classes_and_asymmetric_errors(self):
        cm=np.array([[80,10,0,0,0],[1,4,3,0,0],[0,2,1,1,0],[0,0,0,3,2],[1,0,0,0,1]])
        overall=self.check_reference(cm)
        harmonic=2*overall['macro_precision']*overall['macro_recall']/(overall['macro_precision']+overall['macro_recall'])
        self.assertGreater(abs(harmonic-overall['macro_f1']),1e-4)

    def test_missing_predictions_and_absent_true_class(self):
        cm=np.array([[8,2,0,0,0],[2,0,0,0,0],[1,0,3,0,0],[0,0,0,0,0],[2,0,0,0,1]])
        self.check_reference(cm)

    def test_random_confusions_match_sklearn(self):
        rng=np.random.default_rng(2026)
        for _ in range(20):self.check_reference(rng.integers(0,40,(5,5)))


if __name__=='__main__':unittest.main()
