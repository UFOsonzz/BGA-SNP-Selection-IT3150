"""Exhaustive pair-greedy wrappers, independently for XGBoost and TabPFN.
Every candidate is fit on train and scored by validation accuracy. Test is read
only after all pair/single/filter panels have been frozen. SQLite checkpoints
make expensive exhaustive TabPFN searches resumable without pruning candidates.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json,sqlite3,time,math,fcntl
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,f1_score
from common import fit_qc,information,mrmr,PARAMS
from greedy import best_addition,pair_path
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='exhaustive-pair-accuracy-v1'

def atomic(path,value):
    p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)

def model_for(kind,seed,selection=True):
    if kind=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**PARAMS,random_state=seed)
    import torch
    from tabpfn import TabPFNClassifier
    from fast_tabpfn import enable
    enable()
    torch.set_num_threads(2)
    return TabPFNClassifier(n_estimators=1,device='cpu',n_jobs=1,random_state=seed,ignore_pretraining_limits=True,fit_mode='low_memory',inference_config={'SUBSAMPLE_SAMPLES':256} if selection else None)

def predict_model(model,kind,X):
    if kind=='tabpfn':
        from fast_tabpfn import predict_checked
        return predict_checked(model,X)
    return model.predict(X)

def inputs(panel,seed):
    meta=pd.read_csv(ROOT/'data/processed/samples.csv');data=pd.read_csv(ROOT/f'data/processed/{panel}_dosage.csv')
    assert data['sample'].tolist()==meta['sample'].tolist()
    x=data.iloc[:,1:].to_numpy(float);names=np.asarray(data.columns[1:]);le=LabelEncoder();y=le.fit_transform(meta.superpopulation)
    dev,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=meta.population)
    tr,va=train_test_split(dev,test_size=.25,random_state=seed,stratify=meta.population.iloc[dev])
    keep,imp,missing,maf=fit_qc(x[tr]);xt=imp.transform(x[tr][:,keep]);xv=imp.transform(x[va][:,keep])
    return meta,x,y,names,le,dev,test,tr,va,keep,imp,missing,maf,xt,xv

def run(panel,kind,seed):
    out=ROOT/'results'/f'{panel}_{kind}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(protocol=PROTOCOL,dataset=panel,model=kind,seed=seed,objective='validation_accuracy',candidate_rule='all combinations of two unselected SNPs',stop='first pair panel at least full validation accuracy minus 0.01; otherwise full fallback',tie='lexicographic feature indices',xgboost=PARAMS,tabpfn=dict(version='2.0.9',n_estimators=1,device='cpu',threads=2,selection_context_rows=256,final_context_rows='all_development',backend='FP32 CPU SDPA; exact fingerprint cache; duplicate query reuse with full expansion; near-tie reference fallback'),input_sha256={n:hashlib.sha256((ROOT/'data/processed'/n).read_bytes()).hexdigest() for n in ['samples.csv',f'{panel}_dosage.csv']},code_sha256={n:hashlib.sha256((ROOT/'src'/n).read_bytes()).hexdigest() for n in (['experiment.py','greedy.py','common.py']+(['fast_tabpfn.py'] if kind=='tabpfn' else []))})
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config,'Changed protocol/input/code: use a new result directory'
    else:atomic(out/'config.json',config)
    if (out/'complete.json').exists():return
    meta,x,y,allnames,le,dev,test,tr,va,keep,imp,missing,maf,xt,xv=inputs(panel,seed)
    names=allnames[keep];d=len(names)
    labels=np.full(len(y),'test',object);labels[tr]='train';labels[va]='validation';meta.assign(split=labels).to_csv(out/'split.csv',index=False)
    pd.DataFrame(dict(rsid=allnames,retained=keep,train_missing=missing,train_maf=maf)).to_csv(out/'qc.csv',index=False)
    db=sqlite3.connect(out/'candidates.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL');db.execute('CREATE TABLE IF NOT EXISTS scores (subset TEXT PRIMARY KEY, accuracy REAL, macro_f1 REAL, seconds REAL)');db.commit()
    cache={}
    for k,a,f,t in db.execute('SELECT * FROM scores'):cache[tuple(json.loads(k))]=dict(accuracy=a,macro_f1=f,seconds=t)
    reference_path=out/'reference_scores.json'
    reference_scores={tuple(json.loads(k)):v for k,v in json.loads(reference_path.read_text()).items()} if reference_path.exists() else {}
    reference_checked=set()
    context_indices=None
    stage='full';last_write=0;started=time.time();fits=0
    def score(cols):
        nonlocal fits,context_indices
        key=tuple(sorted(cols))
        if key not in cache:
            begin=time.perf_counter();m=model_for(kind,seed);m.fit(xt[:,key],y[tr])
            if kind=='tabpfn':
                indices=m.executor_.ensemble_configs[0].subsample_ix.tolist()
                assert len(indices)==min(256,len(tr)) and len(set(indices))==len(indices)
                if context_indices is None:
                    context_indices=indices
                    atomic(out/'selection_context.json',dict(indices_within_train=indices,samples=meta.iloc[tr[indices]]['sample'].tolist(),pool_rows=len(tr),context_rows=len(indices),class_counts=meta.iloc[tr[indices]].superpopulation.value_counts().to_dict(),rule='TabPFN fixed random_state; identical context for all subsets in this run'))
                else:assert context_indices==indices,'Context changed between candidate subsets'
            pred=predict_model(m,kind,xv[:,key])
            metric=dict(accuracy=float(accuracy_score(y[va],pred)),macro_f1=float(f1_score(y[va],pred,average='macro')),seconds=time.perf_counter()-begin)
            if key in reference_scores:
                for name in ['accuracy','macro_f1']:
                    assert np.isclose(metric[name],reference_scores[key][name],rtol=0,atol=1e-12),(key,name,'optimized/reference mismatch')
                reference_checked.add(key)
                atomic(out/'reference_comparison.json',dict(status='pass_so_far',matched=len(reference_checked),reference_subsets=len(reference_scores)))
            db.execute('INSERT INTO scores VALUES (?,?,?,?)',(json.dumps(key),metric['accuracy'],metric['macro_f1'],metric['seconds']));db.commit();cache[key]=metric;fits+=1
        return cache[key]
    def status(**kw):
        atomic(out/'progress.json',dict(protocol=PROTOCOL,dataset=panel,model=kind,seed=seed,status='running',stage=stage,unique_subsets=len(cache),new_fits_this_process=fits,elapsed_this_process=time.time()-started,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw))
    status()
    full=score(tuple(range(d)));threshold=full['accuracy']-.01
    atomic(out/'full_validation.json',dict(**full,k=d,threshold=threshold))
    stage='pair';selected=[]
    def observe(count,move,metric):
        nonlocal last_write
        if time.time()-last_write>10:
            status(selected=selected,step=len(selected)//2+1,candidates_done=count,candidates_total=math.comb(d-len(selected),2),last_pair=list(move),last_accuracy=metric['accuracy']);last_write=time.time()
    def step_done(trace):
        nonlocal selected
        selected=trace[-1]['columns'];atomic(out/'pair_trace.json',trace)
        print(panel,kind,seed,'PAIR',len(selected),trace[-1]['metric']['accuracy'],'tested',trace[-1]['candidates_evaluated'],flush=True)
    trace,met=pair_path(d,score,threshold,step_done,observe)
    panels={'greedy_pair':{len(t['columns']):t['columns'] for t in trace}}
    pair_k=len(trace[-1]['columns']) if met else d
    panels['greedy_pair'][d]=list(range(d))
    # Fair single-SNP baseline: each step also exhaustively maximizes accuracy.
    stage='single';single=[];single_trace=[];panels['greedy_single']={}
    limit=len(trace[-1]['columns'])
    for k in range(1,limit+1):
        b=best_addition(single,d,score,width=1);single=b['columns'];single_trace.append(b)
        if k%2==0:panels['greedy_single'][k]=single.copy()
        atomic(out/'single_trace.json',single_trace);status(k=k,limit=limit)
    panels['greedy_single'][d]=list(range(d))
    stage='filters';mi,red,_=information(xt,y[tr])
    for method,order in [('top_mi',np.argsort(-mi,kind='stable').tolist()),('mrmr',mrmr(mi,red))]:
        panels[method]={k:sorted(order[:k]) for k in panels['greedy_pair']}
    rows=[];chosen={}
    for method,ks in panels.items():
        for k,cols in ks.items():rows.append(dict(method=method,k=k,**score(cols)))
        chosen[method]=min(k for k,cols in ks.items() if score(cols)['accuracy']>=threshold-1e-12)
    assert chosen['greedy_pair']==pair_k
    frozen=dict(protocol=PROTOCOL,dataset=panel,model=kind,seed=seed,feature_names=names.tolist(),panels={m:{str(k):[str(names[j]) for j in cs] for k,cs in ks.items()} for m,ks in panels.items()},chosen_k=chosen,pair_threshold_reached=met,full_validation=full,threshold=threshold,selection_fit_count=len(cache))
    atomic(out/'frozen_selection.json',frozen);pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False)
    stage='test';status()
    # Test is accessed only after the complete selection has been saved.
    final_imp=SimpleImputer(strategy='most_frequent').fit(x[dev][:,keep]);xd=final_imp.transform(x[dev][:,keep]);xe=final_imp.transform(x[test][:,keep]);predcache={};testrows=[];predrows=[]
    for method,ks in panels.items():
        for k,cols in ks.items():
            key=tuple(cols)
            if key not in predcache:
                m=model_for(kind,seed,selection=False);m.fit(xd[:,cols],y[dev])
                if kind=='tabpfn':assert m.executor_.ensemble_configs[0].subsample_ix is None
                predcache[key]=predict_model(m,kind,xe[:,cols])
            pred=predcache[key];testrows.append(dict(dataset=panel,model=kind,seed=seed,method=method,k=k,accuracy=accuracy_score(y[test],pred),macro_f1=f1_score(y[test],pred,average='macro'),chosen_on_validation=k==chosen[method]))
            for ix,t,p in zip(test,y[test],pred):predrows.append(dict(method=method,k=k,sample=meta.iloc[ix]['sample'],true=le.classes_[t],predicted=le.classes_[p]))
    pd.DataFrame(testrows).to_csv(out/'test_metrics.csv',index=False);pd.DataFrame(predrows).to_csv(out/'test_predictions.csv',index=False)
    atomic(out/'complete.json',dict(protocol=PROTOCOL,status='completed',unique_validation_subsets=len(cache),chosen_k=chosen));stage='complete';status();db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['kidd','seldin']);p.add_argument('--models',nargs='+',choices=['xgboost','tabpfn'],default=['xgboost','tabpfn']);p.add_argument('--seeds',nargs='+',type=int,default=[42,2024,2026]);a=p.parse_args()
    for seed in a.seeds:
        for dataset in a.datasets:
            for model in a.models:run(dataset,model,seed)
