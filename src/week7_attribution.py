"""Conditional single-SNP ablation of the original frozen1pp panels.

Outer labels describe importance only; no panel or threshold is selected here.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import week3_cv as core
from week6_experiment import metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(args.data/'samples.csv');frame=pd.read_csv(args.data/(args.dataset+'_dosage.csv'))
    assert frame['sample'].tolist()==meta['sample'].tolist()
    x=frame.iloc[:,1:].to_numpy(np.float32);y=LabelEncoder().fit_transform(meta.superpopulation)
    for seed in args.seeds:
        for fold in range(5):
            src=args.parent/f'{args.dataset}_s{seed}_f{fold}'
            dest=args.output/src.name;dest.mkdir(exist_ok=True)
            if (dest/'complete.json').exists():continue
            cfg=json.loads((src/'config.json').read_text());row=cfg['split']
            dev,test=np.array(row['development']),np.array(row['test'])
            frozen={v:json.loads((src/f'{v}_frozen_selection.json').read_text()) for v in ['old','new']}
            names=frozen['old']['feature_names'];assert names==frozen['new']['feature_names']
            ids=[frame.columns[1:].tolist().index(n) for n in names]
            imputer=SimpleImputer(strategy='most_frequent').fit(x[dev][:,ids])
            xd=imputer.transform(x[dev][:,ids]);xt=imputer.transform(x[test][:,ids])
            cache={};records=[]
            def evaluate(cols):
                cols=tuple(sorted(cols))
                if cols not in cache:
                    model=core.model('xgboost',seed,'cpu','');model.fit(xd[:,cols],y[dev])
                    cache[cols]=metrics(y[test],model.predict(xt[:,cols]))
                return cache[cols]
            for v,f in frozen.items():
                chosen=f['path'][str(f['chosen_k'])]['columns'];baseline=evaluate(chosen)
                for dropped in chosen:
                    score=evaluate([j for j in chosen if j!=dropped])
                    records.append(dict(dataset=args.dataset,variant=v,seed=seed,outer_fold=fold,k=len(chosen),
                        rsid=names[dropped],accuracy_with=baseline['accuracy'],accuracy_without=score['accuracy'],
                        accuracy_drop_pp=100*(baseline['accuracy']-score['accuracy']),
                        macro_f1_with=baseline['macro_f1'],macro_f1_without=score['macro_f1'],
                        macro_f1_drop_pp=100*(baseline['macro_f1']-score['macro_f1'])))
            target=dest/'single_snp_ablation.csv';pd.DataFrame(records).to_csv(target,index=False)
            core.atomic(dest/'complete.json',dict(status='completed',csv_sha256=core.digest(target),
                unique_fits=len(cache),parent_config_sha256=core.digest(src/'config.json'),
                runner_sha256=core.digest(__file__),interpretation='Conditional effect within frozen panel; descriptive outer assessment only'))
            print('ATTRIBUTION COMPLETE',src.name,'fits',len(cache),flush=True)


if __name__=='__main__':main()
