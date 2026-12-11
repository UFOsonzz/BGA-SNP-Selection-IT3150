"""Repeated nested CV of exhaustive SNP pair selection, with resumable scores.

No Week-2 results are imported. Outer test labels are used only after a frozen
selection file exists. Filters learn a separate ordering in each inner training
fold; fitting them once on the entire development set would bias inner CV.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import random
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mutual_info_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

PROTOCOL = 'week3-repeated-nested-cv-v1'
XGB_PARAMS = dict(n_estimators=80, max_depth=3, learning_rate=.08,
                  subsample=1., colsample_bytree=1., reg_lambda=1.,
                  objective='multi:softprob', eval_metric='mlogloss',
                  tree_method='hist', n_jobs=1)
METHODS = ['greedy_pair', 'greedy_single', 'top_mi', 'mrmr']


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qc(x):
    missing = np.mean(np.isnan(x), axis=0)
    with np.errstate(invalid='ignore'):
        af = np.nanmean(x, axis=0) / 2.
        maf = np.minimum(af, 1-af)
        keep = (missing <= .05) & (maf >= .01) & (np.nanvar(x, axis=0) > 0)
    return keep


def rankings(x, y):
    """All ranking inputs belong to this particular training fold."""
    mi = np.array([discrete_mi(x[:, j], y, 3, len(np.unique(y))) for j in range(x.shape[1])])
    top = np.argsort(-mi, kind='stable').tolist()
    redundancy = np.zeros((len(mi), len(mi)))
    for a in range(len(mi)):
        for b in range(a+1, len(mi)):
            redundancy[a, b] = redundancy[b, a] = discrete_mi(x[:, a], x[:, b], 3, 3)
    chosen = []
    todo = set(range(len(mi)))
    while todo:
        j = max(sorted(todo), key=lambda j: mi[j] - (redundancy[j, chosen].mean() if chosen else 0))
        chosen.append(j)
        todo.remove(j)
    return {'top_mi': top, 'mrmr': chosen}


def discrete_mi(a, b, a_levels=3, b_levels=5):
    """Bincount MI is equivalent to sklearn for these integer dosage tables."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    counts = np.bincount(a*b_levels+b, minlength=a_levels*b_levels).reshape(a_levels,b_levels).astype(float)
    p = counts/counts.sum()
    denominator = p.sum(axis=1)[:,None]*p.sum(axis=0)[None,:]
    nz = p > 0
    return float(np.sum(p[nz]*np.log(p[nz]/denominator[nz])))


def pair_screen(x, y):
    """Train-only joint ancestry information and single-SNP redundancy."""
    d=x.shape[1]
    joint=np.zeros((d,d)); redundancy=np.zeros((d,d))
    for a in range(d):
        for b in range(a+1,d):
            joint[a,b]=joint[b,a]=discrete_mi(3*x[:,a]+x[:,b],y,9,len(np.unique(y)))
            redundancy[a,b]=redundancy[b,a]=discrete_mi(x[:,a],x[:,b],3,3)
    return joint,redundancy


def shortlist_moves(moves, selected, folds, limit):
    if limit <= 0 or len(moves) <= limit:
        return moves
    # Joint information rewards informative complementary pairs; mean redundancy
    # penalizes repeating the already selected panel. All statistics are fitted
    # separately inside inner training folds, then averaged. No outer test input.
    ranked=[]
    for move in moves:
        a,b=move
        score=np.mean([f['pair_joint'][a,b] - (float(f['redundancy'][[a,b]][:,selected].mean()) if selected else 0.) for f in folds])
        ranked.append(float(score))
    chosen=sorted(range(len(moves)),key=lambda i:(-ranked[i],moves[i]))[:limit]
    return [moves[i] for i in sorted(chosen)]


def make_manifest(meta, seeds, outer_folds=5, inner_folds=3):
    rows = []
    all_indices = np.arange(len(meta))
    for seed in seeds:
        outer = StratifiedKFold(outer_folds, shuffle=True, random_state=int(seed))
        for fold, (dev, test) in enumerate(outer.split(all_indices, meta.population)):
            inner_seed = int(seed) * 1009 + fold * 97 + 13
            inner = StratifiedKFold(inner_folds, shuffle=True, random_state=inner_seed)
            parts = []
            for train_local, val_local in inner.split(dev, meta.population.iloc[dev]):
                parts.append({'train': dev[train_local].tolist(), 'validation': dev[val_local].tolist()})
            rows.append(dict(seed=int(seed), outer_fold=fold, development=dev.tolist(), test=test.tolist(), inner=parts, inner_seed=inner_seed))
    verify_manifest(meta, rows, seeds, outer_folds, inner_folds)
    return rows


def verify_manifest(meta, rows, seeds, outer_folds, inner_folds):
    all_ids = set(range(len(meta)))
    for seed in seeds:
        rs = [r for r in rows if r['seed'] == seed]
        assert len(rs) == outer_folds
        coverage = []
        for r in rs:
            dev, test = set(r['development']), set(r['test'])
            assert not dev & test and dev | test == all_ids
            assert len(r['inner']) == inner_folds
            val_coverage = []
            for part in r['inner']:
                tr, va = set(part['train']), set(part['validation'])
                assert not tr & va and tr | va == dev
                assert not (tr | va) & test
                assert set(meta.iloc[list(tr)].superpopulation) == set(meta.superpopulation)
                val_coverage.extend(va)
            assert sorted(val_coverage) == sorted(dev)
            coverage.extend(test)
        assert sorted(coverage) == sorted(all_ids), 'Every sample must be tested exactly once per seed'


def setup_tabpfn():
    """Cache pristine weights only; every candidate gets a fresh deep copy."""
    import torch
    import tabpfn.classifier as module
    torch.set_num_threads(1)
    if getattr(module, '_week3_setup_complete', False):
        return
    original = module.initialize_tabpfn_model
    cached = lru_cache(maxsize=4)(original)
    def fresh(**kwargs):
        return copy.deepcopy(cached(**kwargs))
    module.initialize_tabpfn_model = fresh
    # Exact duplicate-aware fingerprint hashing avoids quadratic collision work
    # on small genotype panels. Attention and model predictions stay upstream.
    from tabpfn.model.preprocessing import AddFingerprintFeaturesStep, float_hash_arr
    def fingerprint(self, X, *, is_test=False):
        hashes=np.zeros(X.shape[0],dtype=X.dtype); salted=X+self.rnd_salt_
        if is_test:
            memo={}
            for i,row in enumerate(salted):
                key=row.tobytes()
                if key not in memo:
                    memo[key]=float_hash_arr(row+self.rnd_salt_)
                hashes[i]=memo[key]
        else:
            seen=set(); offsets={}
            for i,row in enumerate(salted):
                key=row.tobytes(); offset=offsets.get(key,0)
                h=float_hash_arr(row if offset==0 else row+offset)
                while h in seen:
                    offset+=1; h=float_hash_arr(row+offset)
                offsets[key]=offset+1; seen.add(h); hashes[i]=h
        return np.concatenate([X,hashes.reshape(-1,1)],axis=1)
    AddFingerprintFeaturesStep._transform=fingerprint
    module._week3_setup_complete=True


def model(kind, seed, device, weights):
    if kind == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**XGB_PARAMS, random_state=seed, device=device)
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(n_estimators=1, device=device, n_jobs=1,
                            random_state=seed, model_path=weights,
                            ignore_pretraining_limits=True, fit_mode='low_memory')


def worker_init(folds, y, kind, seed, devices, weights):
    global W_FOLDS, W_Y, W_KIND, W_SEED, W_DEVICE, W_WEIGHTS
    import multiprocessing
    ident = multiprocessing.current_process()._identity
    offset = (ident[-1]-1) if ident else 0
    W_FOLDS, W_Y, W_KIND, W_SEED = folds, y, kind, seed
    W_DEVICE, W_WEIGHTS = devices[offset % len(devices)], weights
    random.seed(seed)
    np.random.seed(seed)
    if kind == 'tabpfn':
        import torch
        torch.manual_seed(seed)
        torch.cuda.set_device(W_DEVICE)
        setup_tabpfn()


def worker_score(task):
    tag, value = task
    results = []
    start = time.perf_counter()
    for fold in W_FOLDS:
        cols = tuple(sorted(fold['rankings'][tag][:value])) if tag in ('top_mi', 'mrmr') else tuple(value)
        m = model(W_KIND, W_SEED, W_DEVICE, W_WEIGHTS)
        m.fit(fold['train_x'][:, cols], W_Y[fold['train']])
        pred = m.predict(fold['validation_x'][:, cols])
        true = W_Y[fold['validation']]
        results.append(dict(accuracy=float(accuracy_score(true, pred)),
                            macro_f1=float(f1_score(true, pred, average='macro', zero_division=0)),
                            n=len(true), correct=int(np.sum(pred == true))))
        del m
    return task, dict(accuracy=float(np.mean([r['accuracy'] for r in results])),
                      macro_f1=float(np.mean([r['macro_f1'] for r in results])),
                      fold_metrics=results, seconds=time.perf_counter()-start)


class BudgetReached(Exception):
    pass


class Scores:
    def __init__(self, folder, folds, y, kind, seed, devices, weights, workers, deadline):
        import multiprocessing
        self.folder, self.deadline = folder, deadline
        self.db = sqlite3.connect(folder / 'scores.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.db.commit()
        self.cache = {k: json.loads(v) for k, v in self.db.execute('SELECT key,value FROM scores')}
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=worker_init, initargs=(folds, y, kind, seed, devices, weights))
        self.last_status = 0

    @staticmethod
    def key(task):
        return json.dumps(task, separators=(',', ':'))

    def get(self, task):
        return self.cache[self.key(task)]

    def many(self, tasks, stage):
        tasks = list(dict((self.key(t), t) for t in tasks).values())
        todo = [t for t in tasks if self.key(t) not in self.cache]
        # Bounded batches keep outstanding GPU work small when the session ends.
        for start in range(0, len(todo), max(4, self.pool._max_workers*4)):
            if time.time() > self.deadline:
                raise BudgetReached()
            batch = todo[start:start+max(4, self.pool._max_workers*4)]
            for task, result in self.pool.map(worker_score, batch, chunksize=1):
                key = self.key(task)
                self.db.execute('INSERT OR REPLACE INTO scores VALUES (?,?)', (key, json.dumps(result)))
                self.cache[key] = result
            self.db.commit()
            if time.time()-self.last_status > 20:
                atomic(self.folder/'progress.json', dict(status='running', stage=stage, done=len(tasks)-len(todo)+min(start+len(batch),len(todo)), total=len(tasks), cached_scores=len(self.cache), updated_unix=time.time()))
                self.last_status = time.time()
        return [self.get(t) for t in tasks]

    def close(self):
        self.db.commit()
        self.db.close()
        self.pool.shutdown(wait=True, cancel_futures=True)


def prepare_inner(x, y, parts, screen_pairs=False):
    # Each mask is learned without its validation rows. Intersection defines a
    # single assayed panel usable across folds. This dataset retains all markers.
    masks = [qc(x[p['train']]) for p in parts]
    keep = np.logical_and.reduce(masks)
    assert keep.sum() >= 2
    folds = []
    for part in parts:
        tr, va = np.array(part['train']), np.array(part['validation'])
        imputer = SimpleImputer(strategy='most_frequent').fit(x[tr][:, keep])
        tx, vx = imputer.transform(x[tr][:, keep]), imputer.transform(x[va][:, keep])
        item=dict(train=tr, validation=va, train_x=tx, validation_x=vx, rankings=rankings(tx, y[tr]))
        if screen_pairs:
            item['pair_joint'],item['redundancy']=pair_screen(tx,y[tr])
        folds.append(item)
    return keep, folds, masks


def select_panels(scores, d, cap, margin, folds, pair_candidates=0):
    full = ('subset', tuple(range(d)))
    full_metric = scores.many([full], 'full')[0]
    threshold = full_metric['accuracy'] - margin
    panels, traces = {}, {}
    # A full K path within the prespecified cap supports fair same-K curves.
    # Stopping K is selected after this path using INNER CV only.
    cap = min(cap, d-d%2)
    for method, width in [('greedy_pair', 2), ('greedy_single', 1)]:
        selected, trace = [], []
        panels[method] = {}
        for k in range(width, cap+1, width):
            remaining = [j for j in range(d) if j not in selected]
            moves = list(itertools.combinations(remaining, width))
            total_candidates=len(moves)
            if width==2:
                moves=shortlist_moves(moves,selected,folds,pair_candidates)
            keys = [('subset', tuple(sorted((*selected, *move)))) for move in moves]
            metrics = scores.many(keys, f'{method}_k{k}')
            # Lexicographic enumeration resolves exact accuracy ties.
            winner = max(range(len(keys)), key=lambda i: metrics[i]['accuracy'])
            selected = list(keys[winner][1])
            trace.append(dict(k=k, added=list(moves[winner]), columns=selected.copy(),
                              candidates_evaluated=len(keys), candidates_available=total_candidates, metric=metrics[winner]))
            if k % 2 == 0:
                panels[method][k] = dict(columns=selected.copy(), metric=metrics[winner])
            atomic(scores.folder/f'{method}_trace.json', trace)
            print(scores.folder.name, method, k, metrics[winner]['accuracy'], flush=True)
        traces[method] = trace
        panels[method][d] = dict(columns=list(range(d)), metric=full_metric)
    for method in ['top_mi', 'mrmr']:
        ks = list(range(2, cap+1, 2))
        metrics = scores.many([(method, k) for k in ks], method)
        panels[method] = {k: dict(metric=m, columns=None) for k, m in zip(ks, metrics)}
        panels[method][d] = dict(columns=list(range(d)), metric=full_metric)
    chosen = {method: min(k for k, v in path.items() if v['metric']['accuracy'] >= threshold-1e-12)
              for method, path in panels.items()}
    return panels, chosen, threshold, full_metric


def run_fold(args, manifest_row, dataset, kind):
    seed, fold = manifest_row['seed'], manifest_row['outer_fold']
    folder = args.output / f'{dataset}_{kind}_s{seed}_f{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (folder/'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = pd.read_csv(args.data/'samples.csv')
    frame = pd.read_csv(args.data/f'{dataset}_dosage.csv')
    assert frame['sample'].tolist() == meta['sample'].tolist()
    x = frame.iloc[:, 1:].to_numpy(np.float32)
    encoder = LabelEncoder().fit(meta.superpopulation)
    y = encoder.transform(meta.superpopulation)
    config = dict(protocol=PROTOCOL, dataset=dataset, model=kind, seed=seed, outer_fold=fold,
                  outer_folds=args.outer_folds, inner_folds=args.inner_folds, max_k=args.max_k,
                  margin=args.margin, seeds=args.seeds, xgboost=XGB_PARAMS,
                  pair_candidates=args.pair_candidates, search='exhaustive' if args.pair_candidates==0 else 'train-only MI joint-information/redundancy shortlist, then classifier inner-CV accuracy',
                  xgboost_device=args.xgb_device, tabpfn=dict(version='2.0.9', n_estimators=1, fit_mode='low_memory', context='all training rows'),
                  test_rule='freeze all panel paths and chosen K before outer test',
                  qc_rule='intersection of train-only inner masks, imputer fit separately per fold',
                  data_sha256={n: digest(args.data/n) for n in ['samples.csv', f'{dataset}_dosage.csv']},
                  code_sha256=digest(__file__), split=manifest_row)
    cp = folder/'config.json'
    if cp.exists():
        assert json.loads(cp.read_text()) == config, 'Protocol/code/data changed: create a new output directory'
    else:
        atomic(cp, config)
    if (folder/'complete.json').exists():
        lock.close()
        return
    start = time.time()
    keep, folds, masks = prepare_inner(x, y, manifest_row['inner'],screen_pairs=args.pair_candidates>0)
    names = frame.columns[1:].to_numpy()[keep]
    pd.DataFrame(dict(rsid=frame.columns[1:], retained=keep, **{f'inner_{i}_retained': mask for i, mask in enumerate(masks)})).to_csv(folder/'qc.csv', index=False)
    d = len(names)
    devices = args.gpu_devices if kind == 'tabpfn' else [args.xgb_device]
    workers = len(devices) if kind == 'tabpfn' else args.workers
    scores = Scores(folder, folds, y, kind, seed, devices, str(args.weights), workers, args.deadline)
    try:
        panels, chosen, threshold, full_metric = select_panels(scores, d, args.max_k, args.margin, folds, args.pair_candidates)
    except BudgetReached:
        atomic(folder/'progress.json', dict(status='checkpointed', reason='session time budget; resume identical config', cached_scores=len(scores.cache), updated_unix=time.time()))
        raise
    finally:
        scores.close()
    # Refit filter rankings on OUTER training only. Never reuse globally fitted MI.
    dev, test = np.array(manifest_row['development']), np.array(manifest_row['test'])
    final_imputer = SimpleImputer(strategy='most_frequent').fit(x[dev][:, keep])
    xd = final_imputer.transform(x[dev][:, keep])
    order = rankings(xd, y[dev])
    for method in ['top_mi','mrmr']:
        for k, p in panels[method].items():
            p['columns'] = sorted(order[method][:k])
    frozen = dict(protocol=PROTOCOL, dataset=dataset, model=kind, seed=seed, outer_fold=fold,
                  feature_names=names.tolist(), chosen_k=chosen, threshold=threshold,
                  full_inner_metric=full_metric, max_k=args.max_k,
                  panels={m: {str(k): dict(rsids=names[p['columns']].tolist(), columns=p['columns'], inner_metric=p['metric']) for k,p in path.items()} for m,path in panels.items()},
                  frozen_unix=time.time(), class_names=encoder.classes_.tolist())
    atomic(folder/'frozen_selection.json', frozen)
    freeze_hash = digest(folder/'frozen_selection.json')
    # First access to OUTER test genotypes/labels occurs after the freeze above.
    xe = final_imputer.transform(x[test][:, keep])
    pred_cache, metrics, predictions = {}, [], []
    final_device = devices[0]
    if kind == 'tabpfn':
        setup_tabpfn()
    for method, path in panels.items():
        for k, panel in path.items():
            cols = tuple(panel['columns'])
            if cols not in pred_cache:
                m = model(kind, seed, final_device, str(args.weights))
                tick = time.perf_counter()
                m.fit(xd[:, cols], y[dev])
                prob = m.predict_proba(xe[:, cols])
                pred = m.classes_[np.argmax(prob, axis=1)]
                pred_cache[cols] = (pred, prob, time.perf_counter()-tick)
                del m
            pred, prob, seconds = pred_cache[cols]
            metrics.append(dict(dataset=dataset, model=kind, seed=seed, outer_fold=fold, method=method, k=k,
                                accuracy=float(accuracy_score(y[test], pred)), macro_f1=float(f1_score(y[test], pred, average='macro', zero_division=0)),
                                inner_accuracy=panel['metric']['accuracy'], inner_macro_f1=panel['metric']['macro_f1'],
                                selected=(k == chosen[method]), threshold_reached=(chosen[method] < d), n_test=len(test), seconds=seconds))
            for ix, true, pr, probabilities in zip(test, y[test], pred, prob):
                predictions.append(dict(dataset=dataset, model=kind, seed=seed, outer_fold=fold, method=method, k=k,
                                        selected=(k == chosen[method]), sample=meta.iloc[ix]['sample'],
                                        population=meta.iloc[ix]['population'], true=int(true), predicted=int(pr),
                                        **{f'p_{j}': float(v) for j,v in enumerate(probabilities)}))
    pd.DataFrame(metrics).to_csv(folder/'metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(folder/'predictions.csv', index=False)
    assert digest(folder/'frozen_selection.json') == freeze_hash
    atomic(folder/'complete.json', dict(status='completed', frozen_sha256=freeze_hash, elapsed_seconds=time.time()-start,
                                       n_development=len(dev), n_test=len(test), metrics_sha256=digest(folder/'metrics.csv'),
                                       predictions_sha256=digest(folder/'predictions.csv'), completed_unix=time.time()))
    atomic(folder/'progress.json', dict(status='completed', updated_unix=time.time()))
    print('COMPLETE',folder.name,flush=True)
    lock.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data/processed')
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/week3/raw')
    p.add_argument('--weights',type=Path,default=Path.home()/'.cache/tabpfn/tabpfn-v2-classifier.ckpt')
    p.add_argument('--datasets',nargs='+',default=['kidd','seldin'])
    p.add_argument('--models',nargs='+',choices=['xgboost','tabpfn'],default=['xgboost','tabpfn'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,2024,2026])
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--folds',nargs='+',type=int,default=None)
    p.add_argument('--max-k',type=int,default=20)
    p.add_argument('--pair-candidates',type=int,default=0,help='0 = exhaustive; >0 = explicitly labeled MI shortlist')
    p.add_argument('--margin',type=float,default=.01)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--xgb-device',default='cpu')
    p.add_argument('--gpu-devices',nargs='+',default=['cuda:0','cuda:1'])
    p.add_argument('--hours',type=float,default=10.5)
    a=p.parse_args(argv)
    a.deadline=time.time()+a.hours*3600
    a.output.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(a.data/'samples.csv')
    assert meta['sample'].is_unique
    manifest=make_manifest(meta,a.seeds,a.outer_folds,a.inner_folds)
    atomic(a.output/'split_manifest.json',dict(protocol=PROTOCOL,seeds=a.seeds,outer_folds=a.outer_folds,inner_folds=a.inner_folds,
                                             sample_ids=meta['sample'].tolist(),folds=manifest))
    try:
        for kind in a.models:
            for row in manifest:
                if a.folds is not None and row['outer_fold'] not in a.folds:
                    continue
                for dataset in a.datasets:
                    run_fold(a,row,dataset,kind)
    except BudgetReached:
        print('SESSION CHECKPOINTED: continue identical code/config on the next session',flush=True)
        return 75
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
