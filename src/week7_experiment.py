"""Continue the verified Week-6 inner paths to a 0.5 percentage-point margin.

The historical scorer and shortlist code stay byte-identical. Only the stopping
margin changes. Existing outer predictions never enter candidate selection.
"""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_key]='1'
from pathlib import Path
import argparse
import importlib.metadata
import itertools
import json
import shutil
import sqlite3
import time
import numpy as np
import pandas as pd
import week3_cv as core
import week6_experiment as previous

MARGIN=.005
PROTOCOL={**previous.PROTOCOL,'name':'week7-paired-old-new-1024-margin005-v1',
          'margin':MARGIN,'stopping':'First inner mean accuracy >= XGBoost full inner mean - .005; K may reach full',
          'initialization':'Verified inner-only search prefix and subset-score cache from Week6; identical split, inputs and scorer'}


def search(scores,folds,d,variant):
    full=scores.many([('subset',tuple(range(d)))],variant+'_full')[0]
    threshold=full['accuracy']-MARGIN
    path=scores.folder/f'{variant}_trace.json'
    trace=json.loads(path.read_text()) if path.exists() else []
    # The old path stops at1pp. A prefix can already meet0.5pp, so explicitly
    # take the FIRST passing point rather than blindly retaining its tail.
    passing=next((i for i,t in enumerate(trace) if t['metric']['accuracy']>=threshold-1e-12),None)
    if passing is not None:
        trace=trace[:passing+1];core.atomic(path,trace)
        return trace,full,threshold
    selected=trace[-1]['columns'] if trace else []
    while len(selected)<d:
        remaining=[j for j in range(d) if j not in selected]
        width=min(2,len(remaining));moves=list(itertools.combinations(remaining,width));before=selected.copy()
        available=len(moves)
        if width==2:moves=previous.shortlist(moves,selected,folds,variant)
        tasks=[('subset',tuple(sorted((*selected,*move)))) for move in moves]
        n_before=len(scores.cache);values=scores.many(tasks,f'{variant}_k{len(selected)+width}')
        win=max(range(len(tasks)),key=lambda i:values[i]['accuracy']);selected=list(tasks[win][1])
        components={}
        if width==2:
            cs=[previous.components([moves[win]],before,f) for f in folds]
            components={k:float(np.mean([c[k][0] for c in cs])) for k in cs[0]}
        trace.append(dict(k=len(selected),added=list(moves[win]),columns=selected.copy(),
            candidates_available=available,candidates_evaluated=len(tasks),scores_new=len(scores.cache)-n_before,
            metric=values[win],inner_deficit_pp=100*(full['accuracy']-values[win]['accuracy']),
            selected_pair_components=components))
        core.atomic(path,trace)
        print(f'PROGRESS {scores.folder.name} {variant} K={len(selected)} inner={values[win]["accuracy"]:.6f} deficit_pp={trace[-1]["inner_deficit_pp"]:.4f}',flush=True)
        if values[win]['accuracy']>=threshold-1e-12:break
    return trace,full,threshold


def initialize(args,row):
    parent=args.parent/f'{args.dataset}_s{row["seed"]}_f{row["outer_fold"]}'
    dest=args.output/parent.name;dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'parent_provenance.json'
    if marker.exists():
        assert json.loads(marker.read_text())['runner_sha256']==core.digest(__file__)
        return
    cfg=json.loads((parent/'config.json').read_text());done=json.loads((parent/'complete.json').read_text())
    assert cfg['split']==row and cfg['dataset']==args.dataset
    assert cfg['protocol']['margin']==.01 and cfg['protocol']['shortlist']==1024
    assert cfg['wrapper_sha256']==core.digest(previous.__file__)
    for name,h in cfg['data_sha256'].items():assert core.digest(args.data/name)==h
    for v in ['old','new']:
        assert core.digest(parent/f'{v}_frozen_selection.json')==done['frozen_sha256'][v]
        trace=json.loads((parent/f'{v}_trace.json').read_text())
        frozen=json.loads((parent/f'{v}_frozen_selection.json').read_text())
        assert trace[-1]['k']==frozen['chosen_k']
        for t in trace:
            assert frozen['path'][str(t['k'])]['columns']==t['columns']
        shutil.copy2(parent/f'{v}_trace.json',dest/f'{v}_trace.json')
    # Online backup leaves the parent cache unchanged and supports recovery.
    with sqlite3.connect(f'file:{parent / "scores.sqlite"}?mode=ro',uri=True) as src,sqlite3.connect(dest/'scores.sqlite') as dst:
        src.backup(dst)
        assert dst.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        count=dst.execute('SELECT count(*) FROM scores').fetchone()[0]
    core.atomic(marker,dict(parent_config_sha256=core.digest(parent/'config.json'),
        parent_database_sha256=core.digest(parent/'scores.sqlite'),imported_scores=count,
        runner_sha256=core.digest(__file__),scorer_sha256=core.digest(core.__file__),
        rule='Reuse inner search path and inner scores only; outer labels/predictions excluded'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['kidd','seldin'],required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--hours',type=float,default=10.2)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();args.deadline=time.time()+args.hours*3600;args.baseline=None
    assert core.digest(core.__file__)==previous.ENGINE_SHA
    assert {k:importlib.metadata.version(k) for k in previous.VERSIONS}==previous.VERSIONS
    args.output.mkdir(parents=True,exist_ok=True)
    core.atomic(args.output/'protocol.json',PROTOCOL)
    core.atomic(args.output/'runner.json',dict(sha256=core.digest(__file__),approved_date='2026-12-07'))
    previous.PROTOCOL=PROTOCOL;previous.search=search
    meta=pd.read_csv(args.data/'samples.csv');manifest=core.make_manifest(meta,previous.SEEDS,5,3)
    try:
        for row in manifest:
            if row['seed'] in args.seeds:
                initialize(args,row);previous.run_fold(args,row)
    except core.BudgetReached:
        print('SESSION CHECKPOINTED',flush=True);return 75
    core.atomic(args.output/'experiment_complete.json',dict(status='completed',dataset=args.dataset,seeds=args.seeds))
    return 0


if __name__=='__main__':raise SystemExit(main())
