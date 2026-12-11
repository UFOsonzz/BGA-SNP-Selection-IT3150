"""Verify all continued paths and regenerate threshold/attribution summaries."""
from pathlib import Path
import itertools
import json
import sqlite3
import importlib.metadata
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import week3_cv as core
import week6_experiment as old
from week7_experiment import PROTOCOL,MARGIN

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/week7/analysis';FIG=ROOT/'figures/week7'
DS={'kidd':'Kidd-55','seldin':'Seldin-127'}


def save(df,name):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')


def main():
    assert {k:importlib.metadata.version(k) for k in old.VERSIONS}==old.VERSIONS
    assert core.digest(core.__file__)==old.ENGINE_SHA
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'results/week7/jobs.json').read_text());assert all(j.get('downloaded') for j in cfg['jobs'])
    meta=pd.read_csv(ROOT/'data/processed/samples.csv');y=LabelEncoder().fit_transform(meta.superpopulation)
    selected=[];chosen=[];audits=[];frequencies=[];attribution=[];trace_rows=[]
    for ds in DS:
        frame=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv');x=frame.iloc[:,1:].to_numpy(np.float32)
        for row in core.make_manifest(meta,old.SEEDS,5,3):
            folder=ROOT/f'results/week7/raw/{ds}_s{row["seed"]}_f{row["outer_fold"]}'
            done=json.loads((folder/'complete.json').read_text());config=json.loads((folder/'config.json').read_text())
            assert config['split']==row and config['protocol']==PROTOCOL
            provenance=json.loads((folder/'parent_provenance.json').read_text());assert provenance['runner_sha256']==cfg['runner_sha256']
            for name in ['metrics.csv','predictions.csv']:assert core.digest(folder/name)==done[name.replace('.csv','_sha256')]
            for name,h in config['data_sha256'].items():assert core.digest(ROOT/'data/processed'/name)==h
            freeze=json.loads((folder/'search_complete.json').read_text());assert freeze['frozen_unix']<=done['completed_unix']
            p=pd.read_csv(folder/'predictions.csv');metrics=pd.read_csv(folder/'metrics.csv')
            parent=ROOT/f'results/week6/raw/{folder.name}'
            pp=pd.read_csv(parent/'predictions.csv')
            keep,folds,_=core.prepare_inner(x,y,row['inner'],screen_pairs=True);old.add_statistics(folds,y)
            names=frame.columns[1:].to_numpy()[keep];d=len(names)
            with sqlite3.connect(f'file:{folder / "scores.sqlite"}?mode=ro',uri=True) as conn:
                cache={k:json.loads(v) for k,v in conn.execute('SELECT key,value FROM scores')}
            for v in ['old','new']:
                fpath=folder/f'{v}_frozen_selection.json';assert core.digest(fpath)==done['frozen_sha256'][v]
                frozen=json.loads(fpath.read_text());assert frozen['feature_names']==names.tolist()
                trace=json.loads((folder/f'{v}_trace.json').read_text())
                original=json.loads((parent/f'{v}_trace.json').read_text())
                assert trace[:min(len(trace),len(original))]==original[:min(len(trace),len(original))]
                last=[];full=cache[core.Scores.key(('subset',tuple(range(d))))]
                for n,t in enumerate(trace):
                    assert t['k']==len(last)+min(2,d-len(last))
                    if n:assert trace[n-1]['inner_deficit_pp']>100*MARGIN-1e-10
                    if n>=len(original):
                        rem=[j for j in range(d) if j not in last];width=min(2,len(rem))
                        moves=list(itertools.combinations(rem,width));available=len(moves)
                        if width==2:moves=old.shortlist(moves,last,folds,v)
                        tasks=[tuple(sorted((*last,*move))) for move in moves]
                        values=[cache[core.Scores.key(('subset',cols))] for cols in tasks]
                        winner=max(range(len(tasks)),key=lambda i:values[i]['accuracy'])
                        assert list(tasks[winner])==t['columns'] and list(moves[winner])==t['added']
                        assert values[winner]==t['metric'] and available==t['candidates_available']
                        assert len(tasks)==t['candidates_evaluated']
                    assert abs(100*(full['accuracy']-t['metric']['accuracy'])-t['inner_deficit_pp'])<1e-10
                    trace_rows.append(dict(dataset=ds,variant=v,seed=row['seed'],outer_fold=row['outer_fold'],
                        k=t['k'],inner_accuracy=t['metric']['accuracy'],inner_deficit_pp=t['inner_deficit_pp'],
                        added=';'.join(names[t['added']]),new_step=n>=len(original)))
                    last=t['columns']
                assert trace[-1]['inner_deficit_pp']<=.5+1e-10 and frozen['chosen_k']==trace[-1]['k']
                q=p[(p.variant==v)&p.selected].copy();assert len(q)==len(row['test']) and q['sample'].is_unique
                assert set(q['sample'])==set(meta.iloc[row['test']]['sample'])
                recomputed=old.metrics(q.true,q.predicted);stored=metrics[(metrics.variant==v)&metrics.selected].iloc[0]
                for name,value in recomputed.items():assert abs(value-stored[name])<1e-12
                # Refit predictions for reused subsets must stay exactly equal.
                for k in set(q.k)&set(pp[pp.variant==v].k):
                    a=q[q.k==k].set_index('sample').sort_index();b=pp[(pp.variant==v)&(pp.k==k)].set_index('sample').sort_index()
                    assert np.array_equal(a.predicted,b.predicted)
                selected.append(q)
                chosen.append(dict(dataset=ds,variant=v,seed=row['seed'],outer_fold=row['outer_fold'],k=frozen['chosen_k'],
                    full_k=d,inner_deficit_pp=trace[-1]['inner_deficit_pp'],rsids=';'.join(names[last]),**recomputed))
                for rs in names[last]:frequencies.append(dict(dataset=ds,variant=v,rsid=rs))
            adir=ROOT/'results/week7/attribution'/folder.name;ac=json.loads((adir/'complete.json').read_text())
            assert core.digest(adir/'single_snp_ablation.csv')==ac['csv_sha256']
            a=pd.read_csv(adir/'single_snp_ablation.csv')
            original_selected=pd.read_csv(ROOT/'results/week6/analysis/selected_panels_by_fold.csv')
            for v,q in a.groupby('variant'):
                r=original_selected[(original_selected.dataset==ds)&(original_selected.variant==v)&
                    (original_selected.seed==row['seed'])&(original_selected.outer_fold==row['outer_fold'])].iloc[0]
                assert len(q)==r.k and q.rsid.is_unique
                np.testing.assert_allclose(q.accuracy_with,r.accuracy,atol=1e-12,rtol=0)
                np.testing.assert_allclose(q.macro_f1_with,r.macro_f1,atol=1e-12,rtol=0)
            attribution.append(a)
            audits.append(dict(dataset=ds,seed=row['seed'],outer_fold=row['outer_fold'],status='passed',
                               new_steps_verified=sum(t['new_step'] for t in trace_rows if t['dataset']==ds and t['seed']==row['seed'] and t['outer_fold']==row['outer_fold'])))
            print('AUDIT PASSED',folder.name,flush=True)
    p=pd.concat(selected,ignore_index=True);save(p,'selected_oof_predictions')
    chosen=pd.DataFrame(chosen);save(chosen,'selected_panels_by_fold')
    save(pd.DataFrame(trace_rows),'selection_trace');save(pd.DataFrame(audits),'audit_by_fold')
    oof=[]
    for (ds,v,seed),q in p.groupby(['dataset','variant','seed']):
        assert len(q)==q['sample'].nunique()==2504
        oof.append(dict(dataset=ds,variant=v,seed=seed,margin_pp=.5,n=2504,
            k_mean=q.groupby('outer_fold').k.first().mean(),**old.metrics(q.true,q.predicted)))
    old_oof=pd.read_csv(ROOT/'results/week7/preflight/threshold_complete_seed_oof.csv')
    combined=pd.concat([pd.DataFrame(oof),old_oof[old_oof.margin_pp!=.5]],ignore_index=True)
    save(combined,'threshold_metrics_oof_by_seed')
    summary=combined.groupby(['dataset','variant','margin_pp']).agg(n_seeds=('seed','size'),
        **{m+'_'+stat:(m,stat) for m in ['accuracy','macro_f1','k_mean'] for stat in ['mean','std']}).reset_index()
    assert (summary.n_seeds==5).all() and len(summary)==16
    summary['complete_five_seeds']=True;save(summary,'threshold_summary')
    a=pd.concat(attribution,ignore_index=True);save(a,'single_snp_ablation_by_fold')
    aggregate=a.groupby(['dataset','variant','rsid']).agg(n_panels=('outer_fold','size'),
        **{m+'_'+s:(m,s) for m in ['accuracy_drop_pp','macro_f1_drop_pp'] for s in ['mean','std']}).reset_index()
    aggregate['interpretation']='Conditional drop within original1pp frozen panels; descriptive repeated-CV results'
    save(aggregate,'snp_ablation_summary')
    freq=pd.DataFrame(frequencies).groupby(['dataset','variant','rsid']).size().rename('selected_count').reset_index()
    freq['selection_frequency']=freq.selected_count/25;save(freq,'selection_frequency_delta005')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.6))
    for ax,ds in zip(axes,DS):
        for v,color in [('old','#B3243B'),('new','#087BA0')]:
            q=summary[(summary.dataset==ds)&(summary.variant==v)].sort_values('margin_pp')
            ax.errorbar(q.margin_pp,q.accuracy_mean*100,yerr=q.accuracy_std*100,fmt='o-',color=color,label='Cũ' if v=='old' else 'Mới',capsize=3)
            for r in q.itertuples():ax.annotate(f'{r.accuracy_mean*100:.2f}\nK={r.k_mean_mean:.1f}',(r.margin_pp,r.accuracy_mean*100),
                xytext=(0,11 if v=='old' else -29),textcoords='offset points',fontsize=8,ha='center',color=color)
        ax.set(title=DS[ds],xlabel='Delta cho phép trên inner CV (pp)',ylabel='Accuracy OOF (%)',xticks=[.5,1,1.5,2]);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(FIG/'thresholds.png',dpi=200,bbox_inches='tight');fig.savefig(FIG/'thresholds.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.7))
    for ax,ds in zip(axes,DS):
        q=aggregate[(aggregate.dataset==ds)&(aggregate.variant=='new')].nlargest(8,'accuracy_drop_pp_mean').iloc[::-1]
        ax.barh(q.rsid,q.accuracy_drop_pp_mean,color='#087BA0');ax.set(title=DS[ds],xlabel='Giảm accuracy khi bỏ SNP (pp)')
        for i,r in enumerate(q.itertuples()):ax.text(r.accuracy_drop_pp_mean,i,f' {r.accuracy_drop_pp_mean:+.2f} (n={r.n_panels})',va='center',fontsize=9)
        ax.margins(x=.4);ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(FIG/'snp_ablation.png',dpi=200,bbox_inches='tight');plt.close(fig)
    core.atomic(OUT/'verification.json',dict(status='passed',paired_outer_folds=50,formula_paths=100,threshold_rows=16,
        oof_samples_per_seed=2504,stopping='First inner deficit<=0.5pp',argmax='Every new step reconstructed; prior prefix unchanged',
        attribution='Baseline predictions match original1pp panels; descriptive single-SNP ablation',
        runner_sha256=cfg['runner_sha256'],scorer_sha256=cfg['scorer_sha256']))
    print('WEEK7 RESULTS VERIFIED',flush=True)


if __name__=='__main__':main()
