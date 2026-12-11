"""Check saved data, OOF metrics and paired statistics without training models."""
from pathlib import Path
import ast,hashlib,json,sys,unittest,contextlib,io
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score
ROOT=Path(__file__).resolve().parents[1]

def verify():
    meta=pd.read_csv(ROOT/'data/processed/samples.csv')
    assert len(meta)==meta['sample'].nunique()==2504
    assert meta.superpopulation.nunique()==5 and meta.population.nunique()==26
    for ds,n in [('kidd',55),('seldin',127)]:
        frame=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv')
        assert frame['sample'].equals(meta['sample']) and frame.shape==(2504,n+1)
        assert np.isin(frame.iloc[:,1:].to_numpy(),[0,1,2]).all()
    engine=hashlib.sha256((ROOT/'src/week3_cv.py').read_bytes()).hexdigest()
    assert engine=='bda3014626f78569cebb49bc524185d1c5869c3728a51e7d581f007b515d7168'
    p=pd.read_csv(ROOT/'results/week7/analysis/selected_oof_predictions.csv')
    metrics=pd.read_csv(ROOT/'results/week7/analysis/delta005_extended_by_seed.csv')
    count=0
    for (ds,v,seed),q in p.groupby(['dataset','variant','seed']):
        assert len(q)==q['sample'].nunique()==2504
        m=metrics[(metrics.dataset==ds)&(metrics.variant==v)&(metrics.seed==seed)].iloc[0]
        assert abs(accuracy_score(q.true,q.predicted)-m.accuracy)<1e-12
        assert abs(f1_score(q.true,q.predicted,average='macro')-m.macro_f1)<1e-12
        count+=1
    f=pd.read_csv(ROOT/'results/week8/matched_panels.csv');t=pd.read_csv(ROOT/'results/week8/incremental_pair_steps.csv')
    assert len(f)==100 and f.n_added.ge(0).all()
    g=t.groupby(['dataset','variant','seed','outer_fold']).net_correct.sum()
    for r in f.itertuples():assert g.get((r.dataset,r.variant,r.seed,r.outer_fold),0)==r.net_correct
    for name in ['week3','week4']:
        assert json.loads((ROOT/f'results/{name}/analysis/verification.json').read_text())['status']=='passed'
    assert json.loads((ROOT/'results/week8/verification.json').read_text())['model_fits']==0
    for path in (ROOT/'src').glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    print('PASS: dosage, sample alignment, historical engine, 20 OOF metrics, 100 matched panels and telescoping pair gains.')
    return dict(status='passed',samples=2504,ooF_metric_groups=count,matched_panels=100,additional_model_fits=0)

def tests():
    sys.path.insert(0,str(ROOT/'tests'));sys.path.insert(0,str(ROOT/'src'))
    loader=unittest.TestLoader();suite=unittest.TestSuite()
    names=['test_pipeline','test_week3_classification_metrics','test_week4_experiment','test_week6_checkpoint','test_week6_experiment','test_week7_experiment']
    for name in names:suite.addTests(loader.loadTestsFromName(name))
    for name in ['test_nested_split_coverage_and_reproducibility','test_fast_information_is_equivalent_to_sklearn','test_pair_screen_keeps_complementary_xor_pair']:
        suite.addTests(loader.loadTestsFromName('test_week3_cv.Week3Tests.'+name))
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful()
    return dict(tests=result.testsRun,model_training_excluded=True)

if __name__=='__main__':
    out=verify();out.update(tests());folder=ROOT/'results/validation';folder.mkdir(parents=True,exist_ok=True)
    (folder/'submission_check.json').write_text(json.dumps(out,indent=2)+'\n')
