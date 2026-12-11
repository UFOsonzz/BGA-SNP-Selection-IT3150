"""Week 6: paired old/new shortlist-1024, XGBoost only, adaptive inner K.

The historical week3_cv.py scorer is deliberately unchanged. All new ranking
statistics are fitted on each inner training fold; outer test is read only
after both variants have frozen their complete search paths.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from pathlib import Path
import argparse
import importlib.metadata
import itertools
import json
import sqlite3
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
import week3_cv as core

SEEDS = [42, 2024, 2026, 7, 12345]
ENGINE_SHA = 'bda3014626f78569cebb49bc524185d1c5869c3728a51e7d581f007b515d7168'
VERSIONS = {'xgboost': '3.0.5', 'scikit-learn': '1.6.1',
            'numpy': '2.1.3', 'pandas': '2.3.3'}
PROTOCOL = dict(name='week6-paired-old-new-1024-adaptive-v1', seeds=SEEDS,
    outer_folds=5, inner_folds=3, shortlist=1024, margin=.01,
    stopping='First inner mean accuracy >= XGBoost full inner mean - .01; K may reach full',
    old_formula='mean_inner_train(joint_MI - mean_redundancy_to_S)',
    new_formula='mean_inner_train(minmax(joint_MI)+minmax(G)+minmax(C_AF)-minmax(R))',
    weights=dict(alpha=1., beta=1., lambda_=1.),
    normalization='Per component, per inner-training fold, over ALL currently available pairs; constant component -> zero',
    gain='G=joint_MI-max(single_MI_a,single_MI_b)',
    AF='dosage sum/(2*n); ten unordered ancestry pairs, no smoothing',
    coverage='D(T)=mean_uv max_j_in_T (p_ju-p_jv)^2; D(empty)=0',
    complementarity='C_AF=D(S+a+b)-max(D(S+a),D(S+b))',
    objective='Classifier mean inner accuracy, first lexicographic candidate wins ties',
    odd_tail='If one SNP remains, add singleton; full is scored explicitly',
    outer_rule='Freeze BOTH old and new paths before scoring outer test; never extend K based on outer results',
    tabpfn='Use existing full-SNP OOF predictions on identical splits as historical benchmark only; no new TabPFN fits',
    xgboost=core.XGB_PARAMS, scorer_sha256=ENGINE_SHA,
    score_versions=VERSIONS, variants=['old','new'])


def minmax(a):
    a = np.asarray(a, dtype=float)
    spread = np.ptp(a)
    return (a-a.min())/spread if spread > 1e-15 else np.zeros_like(a)


def add_statistics(folds, y):
    for f in folds:
        x, labels = f['train_x'], y[f['train']]
        classes = np.unique(labels)
        f['single_mi'] = np.array([core.discrete_mi(x[:,j], labels, 3, len(classes)) for j in range(x.shape[1])])
        af = np.array([x[labels == c].mean(axis=0)/2 for c in classes])
        f['af_distance'] = np.array([(af[u]-af[v])**2 for u,v in itertools.combinations(range(len(classes)), 2)]).T


def components(moves, selected, f):
    ab = np.asarray(moves, dtype=int)
    a, b = ab[:,0], ab[:,1]
    joint = f['pair_joint'][a,b]
    gain = joint-np.maximum(f['single_mi'][a],f['single_mi'][b])
    red = (f['redundancy'][a][:,selected].mean(axis=1) +
           f['redundancy'][b][:,selected].mean(axis=1))/2 if selected else np.zeros(len(a))
    dist = f['af_distance']
    covered = dist[selected].max(axis=0) if selected else np.zeros(dist.shape[1])
    da, db = np.maximum(covered,dist[a]), np.maximum(covered,dist[b])
    caf = np.maximum(da,db).mean(axis=1)-np.maximum(da.mean(axis=1),db.mean(axis=1))
    assert caf.min() >= -1e-12
    return dict(joint=joint, G=gain, C_AF=np.maximum(caf,0), R=red)


def shortlist(moves, selected, folds, variant, limit=1024):
    if variant == 'old':
        return core.shortlist_moves(moves, selected, folds, limit)
    if len(moves) <= limit:
        return moves
    scores=[]
    for f in folds:
        c=components(moves,selected,f)
        scores.append(minmax(c['joint'])+minmax(c['G'])+minmax(c['C_AF'])-minmax(c['R']))
    rank=np.mean(scores,axis=0)
    chosen=sorted(range(len(moves)),key=lambda i:(-rank[i],moves[i]))[:limit]
    return [moves[i] for i in sorted(chosen)]


def import_scores(folder, baseline, data, row, dataset):
    marker=folder/'cache_provenance.json'
    if marker.exists(): return
    src=baseline/f'{dataset}_xgboost_s{row["seed"]}_f{row["outer_fold"]}'
    assert (src/'complete.json').exists(), src
    cfg=json.loads((src/'config.json').read_text())
    assert cfg['split']==row and cfg['model']=='xgboost' and cfg['dataset']==dataset
    assert cfg['code_sha256']==ENGINE_SHA and cfg['xgboost']==core.XGB_PARAMS
    assert cfg['outer_folds']==5 and cfg['inner_folds']==3 and cfg['xgboost_device']=='cpu'
    for name,sha in cfg['data_sha256'].items(): assert core.digest(data/name)==sha
    # Only scalar INNER subset scores enter this database. No previous winning
    # panels or outer predictions are used to initialize either search.
    with sqlite3.connect(f'file:{src / "scores.sqlite"}?mode=ro',uri=True) as conn:
        with sqlite3.connect(folder/'scores.sqlite') as out:
            out.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            rows=conn.execute('SELECT key,value FROM scores').fetchall()
            out.executemany('INSERT OR IGNORE INTO scores VALUES (?,?)',rows)
    core.atomic(marker,dict(source=str(src),source_config_sha256=core.digest(src/'config.json'),
        source_database_sha256=core.digest(src/'scores.sqlite'),imported_scores=len(rows),
        rule='Inner scores only; identical data, split, scorer, classifier and package versions; max K and shortlist do not affect a subset score'))


def search(scores, folds, d, variant):
    full=scores.many([('subset',tuple(range(d)))],variant+'_full')[0]
    threshold=full['accuracy']-.01
    trace_path=scores.folder/f'{variant}_trace.json'
    trace=json.loads(trace_path.read_text()) if trace_path.exists() else []
    selected=trace[-1]['columns'] if trace else []
    if trace and trace[-1]['metric']['accuracy'] >= threshold-1e-12:
        return trace,full,threshold
    while len(selected)<d:
        remaining=[j for j in range(d) if j not in selected]
        width=min(2,len(remaining))
        moves=list(itertools.combinations(remaining,width))
        before=selected.copy()
        available=len(moves)
        if width==2: moves=shortlist(moves,selected,folds,variant)
        tasks=[('subset',tuple(sorted((*selected,*move)))) for move in moves]
        n_before=len(scores.cache)
        values=scores.many(tasks,f'{variant}_k{len(selected)+width}')
        win=max(range(len(tasks)),key=lambda i: values[i]['accuracy'])
        selected=list(tasks[win][1])
        component_mean={}
        if width==2:
            # Raw components of the selected move, for a compact audit CSV.
            cs=[components([moves[win]],before,f) for f in folds]
            component_mean={key:float(np.mean([c[key][0] for c in cs])) for key in cs[0]}
        trace.append(dict(k=len(selected),added=list(moves[win]),columns=selected.copy(),
            candidates_available=available,candidates_evaluated=len(tasks),
            scores_new=len(scores.cache)-n_before,metric=values[win],
            inner_deficit_pp=100*(full['accuracy']-values[win]['accuracy']),
            selected_pair_components=component_mean))
        core.atomic(trace_path,trace)
        print(f'PROGRESS {scores.folder.name} {variant} K={len(selected)} inner={values[win]["accuracy"]:.6f} deficit_pp={trace[-1]["inner_deficit_pp"]:.4f}',flush=True)
        if values[win]['accuracy']>=threshold-1e-12: break
    return trace,full,threshold


def metrics(y,p):
    pr,re,f1,_=precision_recall_fscore_support(y,p,average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(pr),macro_recall=float(re),macro_f1=float(f1))


def run_fold(args,row):
    import fcntl
    ds=args.dataset;seed=row['seed'];fold=row['outer_fold']
    folder=args.output/f'{ds}_s{seed}_f{fold}';folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(protocol=PROTOCOL,dataset=ds,seed=seed,outer_fold=fold,split=row,
        wrapper_sha256=core.digest(__file__),
        data_sha256={n:core.digest(args.data/n) for n in ['samples.csv',f'{ds}_dosage.csv']})
    cp=folder/'config.json'
    if cp.exists(): assert json.loads(cp.read_text())==config,'Changed config: use new output'
    else: core.atomic(cp,config)
    if (folder/'complete.json').exists(): lock.close();return
    start=time.time()
    meta=pd.read_csv(args.data/'samples.csv');frame=pd.read_csv(args.data/f'{ds}_dosage.csv')
    assert frame['sample'].tolist()==meta['sample'].tolist()
    x=frame.iloc[:,1:].to_numpy(np.float32)
    enc=LabelEncoder().fit(meta.superpopulation);y=enc.transform(meta.superpopulation)
    keep,folds,masks=core.prepare_inner(x,y,row['inner'],screen_pairs=True)
    add_statistics(folds,y);names=frame.columns[1:].to_numpy()[keep];d=len(names)
    pd.DataFrame(dict(rsid=frame.columns[1:],retained=keep,**{f'inner_{i}_retained':m for i,m in enumerate(masks)})).to_csv(folder/'qc.csv',index=False)
    if args.baseline: import_scores(folder,args.baseline,args.data,row,ds)
    scores=core.Scores(folder,folds,y,'xgboost',seed,['cpu'],'',args.workers,args.deadline)
    searches={}
    try:
        for variant in ['old','new']:
            trace,full,threshold=search(scores,folds,d,variant)
            frozen=dict(variant=variant,dataset=ds,seed=seed,outer_fold=fold,
                feature_names=names.tolist(),class_names=enc.classes_.tolist(),
                chosen_k=trace[-1]['k'],threshold=threshold,full_inner_metric=full,
                chosen_inner_deficit_pp=trace[-1]['inner_deficit_pp'],
                compact=trace[-1]['k']<d,
                path={str(t['k']):dict(columns=t['columns'],rsids=names[t['columns']].tolist(),inner_metric=t['metric']) for t in trace})
            fpath=folder/f'{variant}_frozen_selection.json'
            if fpath.exists(): assert json.loads(fpath.read_text())==frozen
            else: core.atomic(fpath,frozen)
            searches[variant]=frozen
        core.atomic(folder/'search_complete.json',dict(frozen_sha256={v:core.digest(folder/f'{v}_frozen_selection.json') for v in searches},cached_scores=len(scores.cache),frozen_unix=time.time()))
    finally: scores.close()
    # Only now read outer-test genotype/labels. The stopping decision is final.
    hashes={v:core.digest(folder/f'{v}_frozen_selection.json') for v in searches}
    dev,test=np.array(row['development']),np.array(row['test'])
    imp=SimpleImputer(strategy='most_frequent').fit(x[dev][:,keep])
    xd=imp.transform(x[dev][:,keep]);xt=imp.transform(x[test][:,keep])
    pred_cache={};records=[];preds=[]
    for variant,frozen in searches.items():
        path=dict(frozen['path'])
        path[str(d)]=dict(columns=list(range(d)),rsids=names.tolist(),inner_metric=frozen['full_inner_metric'])
        for k,panel in path.items():
            cols=tuple(panel['columns'])
            if cols not in pred_cache:
                model=core.model('xgboost',seed,'cpu','');tick=time.perf_counter()
                model.fit(xd[:,cols],y[dev]);prob=model.predict_proba(xt[:,cols])
                pred=model.classes_[np.argmax(prob,axis=1)]
                pred_cache[cols]=(pred,prob,time.perf_counter()-tick)
            pred,prob,seconds=pred_cache[cols]
            info=dict(dataset=ds,variant=variant,seed=seed,outer_fold=fold,k=int(k),
                selected=int(k)==frozen['chosen_k'],is_full=int(k)==d,n_test=len(test))
            records.append(dict(**info,**metrics(y[test],pred),inner_accuracy=panel['inner_metric']['accuracy'],
                inner_deficit_pp=100*(frozen['full_inner_metric']['accuracy']-panel['inner_metric']['accuracy']),seconds=seconds))
            for ix,truth,pr,pp in zip(test,y[test],pred,prob):
                preds.append(dict(**info,sample=meta.iloc[ix]['sample'],population=meta.iloc[ix]['population'],
                    true=int(truth),predicted=int(pr),**{f'p_{j}':float(z) for j,z in enumerate(pp)}))
    pd.DataFrame(records).to_csv(folder/'metrics.csv',index=False)
    pd.DataFrame(preds).to_csv(folder/'predictions.csv',index=False)
    for v,h in hashes.items(): assert core.digest(folder/f'{v}_frozen_selection.json')==h
    core.atomic(folder/'complete.json',dict(status='completed',frozen_sha256=hashes,
        metrics_sha256=core.digest(folder/'metrics.csv'),predictions_sha256=core.digest(folder/'predictions.csv'),
        elapsed_seconds=time.time()-start,completed_unix=time.time()))
    print('COMPLETE',folder.name,flush=True);lock.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline',type=Path)
    p.add_argument('--dataset',choices=['kidd','seldin'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--hours',type=float,default=10.2);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();args.deadline=time.time()+args.hours*3600
    assert core.digest(core.__file__)==ENGINE_SHA
    actual={k:importlib.metadata.version(k) for k in VERSIONS};assert actual==VERSIONS,actual
    args.output.mkdir(parents=True,exist_ok=True)
    core.atomic(args.output/'protocol.json',PROTOCOL)
    meta=pd.read_csv(args.data/'samples.csv');manifest=core.make_manifest(meta,SEEDS,5,3)
    core.atomic(args.output/'split_manifest.json',dict(seeds=SEEDS,sample_ids=meta['sample'].tolist(),folds=manifest))
    try:
        for row in manifest:
            if row['seed'] in args.seeds:run_fold(args,row)
    except core.BudgetReached:
        print('SESSION CHECKPOINTED: resume identical code/config',flush=True);return 75
    core.atomic(args.output/'experiment_complete.json',dict(status='completed',dataset=args.dataset,seeds=args.seeds))
    return 0


if __name__=='__main__':raise SystemExit(main())
