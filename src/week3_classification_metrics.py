"""Precision, recall and F1 derived from the frozen outer-test predictions.

Raw experiment files stay immutable. Macro metrics average the five classes
equally; macro F1 is the mean of class F1s, not F1(macro P, macro R).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from week3_cv import atomic,digest

ROOT=Path(__file__).resolve().parents[1]
CLASSES=['AFR','AMR','EAS','EUR','SAS']
KEYS=['dataset','model','seed','outer_fold','method','k']


def from_confusion(cm):
    cm=np.asarray(cm,dtype=np.int64)
    assert cm.shape==(5,5) and np.all(cm>=0) and cm.sum()>0
    tp=np.diag(cm).astype(float);support=cm.sum(axis=1);predicted=cm.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(5),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(5),where=support>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(5),where=(support+predicted)>0)
    weights=support/cm.sum()
    overall=dict(accuracy=float(tp.sum()/cm.sum()),macro_precision=float(precision.mean()),
                 macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),
                 weighted_precision=float(precision@weights),weighted_recall=float(recall@weights),
                 weighted_f1=float(f1@weights),n_predictions=int(cm.sum()))
    classes=[dict(ancestry=CLASSES[i],precision=float(precision[i]),recall=float(recall[i]),
                  f1=float(f1[i]),support=int(support[i]),predicted_count=int(predicted[i])) for i in range(5)]
    return overall,classes


def counts_from_predictions(p,keys):
    counts=p.groupby(keys+['true','predicted'],observed=True,sort=True).size()
    for key,group in counts.groupby(level=list(range(len(keys))),sort=True):
        key=key if isinstance(key,tuple) else (key,)
        cm=np.zeros((5,5),dtype=np.int64)
        for index,n in group.items():cm[int(index[-2]),int(index[-1])]=int(n)
        yield dict(zip(keys,key)),cm


def summarize(frame,keys):
    metrics=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall','weighted_f1']
    kwargs={f'{name}_{stat}':(name,stat) for name in metrics for stat in ['mean','std']}
    return frame.groupby(keys,sort=True).agg(n_folds=('accuracy','size'),**kwargs).reset_index()


def calculate(predictions,existing,output):
    output.mkdir(parents=True,exist_ok=True)
    p=predictions
    assert p['true'].between(0,4).all() and p['predicted'].between(0,4).all()
    fold_rows=[];class_rows=[];sklearn_checks=0
    for index,(key,cm) in enumerate(counts_from_predictions(p,KEYS)):
        overall,classes=from_confusion(cm)
        fold_rows.append({**key,**overall})
        class_rows.extend({**key,**c} for c in classes)
        # Independent library check spread across the full collection of models,
        # seeds and panel sizes, including zero-prediction class cases.
        if index%73==0:
            truth=np.repeat(np.arange(5),cm.sum(axis=1))
            guessed=np.concatenate([np.repeat(np.arange(5),row) for row in cm])
            ref=precision_recall_fscore_support(truth,guessed,labels=range(5),zero_division=0)
            np.testing.assert_allclose([[c[n] for c in classes] for n in ['precision','recall','f1']],ref[:3],rtol=0,atol=1e-12)
            sklearn_checks+=1
    folds=pd.DataFrame(fold_rows)
    merged=existing.merge(folds,on=KEYS,validate='one_to_one',suffixes=('_existing',''))
    assert len(merged)==len(existing)==len(folds)
    np.testing.assert_allclose(merged.accuracy_existing,merged.accuracy,rtol=0,atol=1e-12)
    np.testing.assert_allclose(merged.macro_f1_existing,merged.macro_f1,rtol=0,atol=1e-12)
    folds=merged[KEYS+['selected','threshold_reached','accuracy','macro_precision','macro_recall','macro_f1',
                      'weighted_precision','weighted_recall','weighted_f1','n_predictions']]
    folds.to_csv(output/'classification_metrics_by_fold.csv',index=False)
    pd.DataFrame(class_rows).to_csv(output/'classification_metrics_by_class_fold.csv',index=False)
    summarize(folds,['dataset','model','method','k']).to_csv(output/'classification_metrics_summary.csv',index=False)
    summarize(folds[folds.selected],['dataset','model','method']).to_csv(output/'classification_metrics_selected_summary.csv',index=False)
    # Each seed contributes exactly one OOF prediction per individual at each K.
    seed_rows=[]
    for key,cm in counts_from_predictions(p,['dataset','model','seed','method','k']):
        assert cm.sum()==2504
        overall,_=from_confusion(cm);seed_rows.append({**key,**overall})
    pd.DataFrame(seed_rows).to_csv(output/'classification_metrics_oof_by_seed.csv',index=False)
    pooled_rows=[]
    for key,cm in counts_from_predictions(p,['dataset','model','method','k']):
        assert cm.sum()==3*2504
        _,classes=from_confusion(cm)
        pooled_rows.extend({**key,**c,'n_unique_individuals':2504,'repeats':3} for c in classes)
    pooled=pd.DataFrame(pooled_rows)
    pooled.to_csv(output/'classification_metrics_by_class_oof.csv',index=False)
    previous=output/'class_recall.csv'
    if previous.exists():
        recall=pd.read_csv(previous)
        check=pooled[(pooled.method=='greedy_pair')&(pooled.k==20)].merge(recall,on=['dataset','model','ancestry'],validate='one_to_one',suffixes=('','_previous'))
        assert len(check)==20
        np.testing.assert_allclose(check.recall,check.recall_previous,rtol=0,atol=1e-12)
    atomic(output/'classification_metrics_verification.json',dict(status='passed',outer_runs=60,metric_rows=len(folds),
        original_accuracy_and_macro_f1='all rows agree within 1e-12',existing_class_recall='all K20 values agree within 1e-12',
        independent_sklearn_checks=sklearn_checks,labels=CLASSES,zero_division=0,
        aggregation='slide: per-fold macro metrics, mean and sample SD across 15 dependent folds; class table: pooled three-seed OOF, 2504 repeated individuals',
        note='No model training, reselection or test-based retuning; raw experiment files unchanged'))
    return folds,pooled


def run(predictions=None,existing=None,output=None):
    output=output or ROOT/'results/week3/analysis'
    verification=json.loads((output/'verification.json').read_text())
    assert verification['status']=='passed' and verification['completed_outer_runs']==60
    for folder in (ROOT/'results/week3/raw').glob('*_s*_f*'):
        frozen=json.loads((folder/'frozen_selection.json').read_text())
        assert frozen['class_names']==CLASSES
    if predictions is None:
        predictions=pd.read_csv(output/'all_predictions.csv',usecols=KEYS+['selected','sample','true','predicted'])
    if existing is None:existing=pd.read_csv(output/'all_metrics.csv')
    result=calculate(predictions,existing,output)
    v=json.loads((output/'classification_metrics_verification.json').read_text())
    v['input_sha256']={name:digest(output/name) for name in ['all_predictions.csv','all_metrics.csv']}
    v['output_sha256']={p.name:digest(p) for p in output.glob('classification_metrics*.csv')}
    atomic(output/'classification_metrics_verification.json',v)
    print('PRECISION / RECALL / F1 VERIFIED from frozen predictions',flush=True)
    return result


if __name__=='__main__':run()
