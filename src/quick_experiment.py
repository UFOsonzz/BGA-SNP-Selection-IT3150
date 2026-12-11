"""Small-sample, exhaustive pair experiment authorized for fast completion.
One shared stratified split: 500 train / 200 validation / 500 test, seed 42.
Stop at full validation accuracy minus 0.01, or at 20 SNPs. Never shortlist pairs.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time,sqlite3,itertools,multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score
from sklearn.preprocessing import LabelEncoder
from common import fit_qc,information,mrmr,PARAMS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/quick';OUT.mkdir(exist_ok=True)
SEED=42;WORKERS=4
N_TRAIN=500;N_VAL=200;N_TEST=500

def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)

def init_worker(kind,xt,yt,xv,yv):
 global KIND,XT,YT,XV,YV
 KIND,XT,YT,XV,YV=kind,xt,yt,xv,yv
 if kind=='tabpfn':
  import torch
  torch.set_num_threads(1)
  from fast_tabpfn import enable
  enable()

def model(kind):
 if kind=='xgboost':
  from xgboost import XGBClassifier
  return XGBClassifier(**{**PARAMS,'n_estimators':40},random_state=SEED)
 from tabpfn import TabPFNClassifier
 return TabPFNClassifier(n_estimators=1,device='cpu',n_jobs=1,random_state=SEED,ignore_pretraining_limits=True,fit_mode='low_memory')

def predict(m,kind,x):
 if kind=='tabpfn':
  from fast_tabpfn import predict_checked
  return predict_checked(m,x)
 return m.predict(x)

def evaluate(cols):
 begin=time.time();m=model(KIND);m.fit(XT[:,cols],YT);p=predict(m,KIND,XV[:,cols])
 return cols,dict(accuracy=float(accuracy_score(YV,p)),macro_f1=float(f1_score(YV,p,average='macro')),seconds=time.time()-begin)

def data(ds):
 meta=pd.read_csv(ROOT/'data/processed/samples.csv');df=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv');assert df['sample'].tolist()==meta['sample'].tolist()
 y=LabelEncoder().fit_transform(meta.superpopulation);x=df.iloc[:,1:].to_numpy(float)
 subset,_=train_test_split(np.arange(len(y)),train_size=N_TRAIN+N_VAL+N_TEST,stratify=y,random_state=SEED)
 dev,te=train_test_split(subset,test_size=N_TEST,stratify=y[subset],random_state=SEED)
 tr,va=train_test_split(dev,test_size=N_VAL,stratify=y[dev],random_state=SEED)
 keep,imp,missing,maf=fit_qc(x[tr]);names=np.asarray(df.columns[1:])[keep]
 labels=np.full(len(y),'unused',object);labels[tr]='train';labels[va]='validation';labels[te]='test'
 meta.assign(split=labels).to_csv(OUT/f'{ds}_split.csv',index=False)
 pd.DataFrame(dict(rsid=df.columns[1:],retained=keep,train_missing=missing,train_maf=maf)).to_csv(OUT/f'{ds}_qc.csv',index=False)
 return x,y,tr,va,dev,te,keep,imp,names

def run(ds,kind):
 folder=OUT/f'{ds}_{kind}';folder.mkdir(exist_ok=True)
 if (folder/'complete.json').exists():return
 x,y,tr,va,dev,te,keep,imp,names=data(ds);d=len(names)
 xt=imp.transform(x[tr][:,keep]);xv=imp.transform(x[va][:,keep])
 db=sqlite3.connect(folder/'candidates.sqlite');db.execute('CREATE TABLE IF NOT EXISTS scores (subset TEXT PRIMARY KEY, accuracy REAL, macro_f1 REAL, seconds REAL)');db.commit()
 cache={tuple(json.loads(k)):dict(accuracy=a,macro_f1=f,seconds=s) for k,a,f,s in db.execute('SELECT * FROM scores')}
 atomic(folder/'config.json',dict(protocol='quick-exhaustive-pair-v1',dataset=ds,model=kind,seed=SEED,train=N_TRAIN,validation=N_VAL,test=N_TEST,max_k=20,retained_features=d,tabpfn_estimators=1,xgboost_trees=40,objective='validation accuracy',tie='lexicographic',stop='first accuracy >= full validation minus 0.01, or 20 SNPs',feature_names=names.tolist()))
 with mp.get_context('spawn').Pool(WORKERS,initializer=init_worker,initargs=(kind,xt,y[tr],xv,y[va])) as pool:
  def score_many(keys,stage):
   keys=list(dict.fromkeys(tuple(sorted(k)) for k in keys));todo=[k for k in keys if k not in cache];done=len(keys)-len(todo);last=0
   for key,metric in pool.imap_unordered(evaluate,todo,chunksize=8):
    cache[key]=metric;db.execute('INSERT INTO scores VALUES (?,?,?,?)',(json.dumps(key),metric['accuracy'],metric['macro_f1'],metric['seconds']));done+=1
    if time.time()-last>5:
     db.commit();atomic(folder/'progress.json',dict(stage=stage,done=done,total=len(keys),unique_subsets=len(cache),updated_at=time.strftime('%Y-%m-%d %H:%M:%S')));last=time.time()
   db.commit();atomic(folder/'progress.json',dict(stage=stage,done=len(keys),total=len(keys),unique_subsets=len(cache),updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))
  full=tuple(range(d));score_many([full],'full');panels={};traces={};threshold=cache[full]['accuracy']-.01
  atomic(folder/'full_validation.json',dict(**cache[full],threshold=threshold))
  for method,width in [('greedy_pair',2),('greedy_single',1)]:
   selected=[];panels[method]={};trace=[]
   limit=min(20,d-d%2) if method=='greedy_pair' else max(panels['greedy_pair'])
   for k in range(width,limit+1,width):
    moves=list(itertools.combinations([j for j in range(d) if j not in selected],width));keys=[tuple(sorted((*selected,*m))) for m in moves]
    score_many(keys,f'{method}_K{k}');winner=max(range(len(keys)),key=lambda i:cache[keys[i]]['accuracy']);selected=list(keys[winner]);trace.append(dict(added=list(moves[winner]),columns=selected,candidates_evaluated=len(keys),metric=cache[keys[winner]]))
    if k%2==0:panels[method][k]=selected
    atomic(folder/f'{method}_trace.json',trace);print(ds,kind,method,k,cache[keys[winner]]['accuracy'],flush=True)
    if method=='greedy_pair' and cache[keys[winner]]['accuracy']>=threshold-1e-12:break
   traces[method]=trace
  mi,red,_=information(xt,y[tr])
  for method,order in [('top_mi',np.argsort(-mi,kind='stable').tolist()),('mrmr',mrmr(mi,red))]:panels[method]={k:sorted(order[:k]) for k in panels['greedy_pair']}
  for method in panels:panels[method][d]=list(full)
  score_many([c for ks in panels.values() for c in ks.values()],'baselines')
  atomic(folder/'frozen_selection.json',dict(panels={m:{str(k):[str(names[j]) for j in c] for k,c in ks.items()} for m,ks in panels.items()},columns=panels,chosen_k=max(k for k in panels['greedy_pair'] if k<d),threshold=threshold,threshold_reached=traces['greedy_pair'][-1]['metric']['accuracy']>=threshold-1e-12,reason='validation threshold reached' if traces['greedy_pair'][-1]['metric']['accuracy']>=threshold-1e-12 else '20 SNP cap reached'))
  pd.DataFrame([dict(method=m,k=k,**cache[tuple(c)]) for m,ks in panels.items() for k,c in ks.items()]).to_csv(folder/'validation_metrics.csv',index=False)
 # Test accessed only after all panels are frozen. Same 700 development rows for both classifiers.
 from sklearn.impute import SimpleImputer
 final=SimpleImputer(strategy='most_frequent').fit(x[dev][:,keep]);xd=final.transform(x[dev][:,keep]);xe=final.transform(x[te][:,keep]);init_worker(kind,xd,y[dev],xe,y[te]);pcache={};rows=[];predrows=[]
 for method,ks in panels.items():
  for k,cols in ks.items():
   key=tuple(cols)
   if key not in pcache:
    m=model(kind);m.fit(xd[:,cols],y[dev]);pcache[key]=predict(m,kind,xe[:,cols])
   p=pcache[key];rows.append(dict(dataset=ds,model=kind,seed=SEED,method=method,k=k,accuracy=accuracy_score(y[te],p),macro_f1=f1_score(y[te],p,average='macro')))
   predrows.extend(dict(method=method,k=k,sample_index=int(i),true=int(t),predicted=int(v)) for i,t,v in zip(te,y[te],p))
 pd.DataFrame(rows).to_csv(folder/'test_metrics.csv',index=False);pd.DataFrame(predrows).to_csv(folder/'test_predictions.csv',index=False)
 atomic(folder/'complete.json',dict(status='completed',unique_subsets=len(cache)));db.close()
 print('COMPLETE',ds,kind,flush=True)

if __name__=='__main__':
 for kind in ['xgboost','tabpfn']:
  for ds in ['kidd','seldin']:run(ds,kind)
 print('ALL FOUR QUICK RUNS COMPLETE',flush=True)
