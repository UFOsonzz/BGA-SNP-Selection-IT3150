"""Audit completed nested-CV artifacts and create analysis tables and figures.

Publication requires all 60 outer-fold runs. Smoke tests and partial runs are
never imported into the final report. Fold SDs describe variability, not an IID
confidence interval: repeated folds share individuals and training data.
"""
from pathlib import Path
import argparse
import itertools
import json
import sqlite3
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from week3_cv import digest, atomic, METHODS, PROTOCOL, make_manifest, prepare_inner, shortlist_moves

ROOT=Path(__file__).resolve().parents[1]
DS=['kidd','seldin']; MODELS=['xgboost','tabpfn']; SEEDS=[42,2024,2026]
COLORS={'greedy_pair':'#C00000','greedy_single':'#2874A6','top_mi':'#D99813','mrmr':'#22936A'}
LABELS={'greedy_pair':'Pair (128 candidates)','greedy_single':'Greedy single','top_mi':'Top MI','mrmr':'mRMR'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','savefig.facecolor':'white'})


def expected_folders(raw):
    return [raw/f'{ds}_{model}_s{seed}_f{fold}' for ds in DS for model in MODELS for seed in SEEDS for fold in range(5)]


def audit(raw, output, require_complete=True):
    expected=expected_folders(raw)
    missing=[p.name for p in expected if not (p/'complete.json').exists()]
    if missing and require_complete:
        raise RuntimeError(f'Not ready for final publication: {60-len(missing)}/60 complete; missing {missing[:6]}')
    if not require_complete:
        expected=[p for p in expected if (p/'complete.json').exists()]
        if not expected:raise RuntimeError('No completed runs available for a preflight check')
    meta=pd.read_csv(ROOT/'data/processed/samples.csv')
    manifest=make_manifest(meta,SEEDS)
    splits={(r['seed'],r['outer_fold']):r for r in manifest}
    metrics=[];predictions=[];panels=[];configs=[]
    codehashes=set()
    inner_cache={}
    for folder in expected:
        c=json.loads((folder/'config.json').read_text())
        done=json.loads((folder/'complete.json').read_text())
        frozen=json.loads((folder/'frozen_selection.json').read_text())
        m=pd.read_csv(folder/'metrics.csv');p=pd.read_csv(folder/'predictions.csv')
        assert c['protocol']==PROTOCOL
        assert c['split']==splits[(c['seed'],c['outer_fold'])]
        assert c['pair_candidates']==128 and c['max_k']==20
        assert c['seeds']==SEEDS and c['outer_folds']==5 and c['inner_folds']==3
        for name,h in c['data_sha256'].items():assert digest(ROOT/'data/processed'/name)==h
        codehashes.add(c['code_sha256'])
        assert digest(folder/'frozen_selection.json')==done['frozen_sha256']
        assert digest(folder/'metrics.csv')==done['metrics_sha256']
        assert digest(folder/'predictions.csv')==done['predictions_sha256']
        assert frozen['frozen_unix']<=done['completed_unix']
        test_samples=set(meta.iloc[c['split']['test']]['sample'])
        assert set(p['sample'])==test_samples
        d=len(frozen['feature_names'])
        screen_key=(c['dataset'],c['seed'],c['outer_fold'])
        if screen_key not in inner_cache:
            data=pd.read_csv(ROOT/f'data/processed/{c["dataset"]}_dosage.csv')
            from sklearn.preprocessing import LabelEncoder
            target=LabelEncoder().fit_transform(meta.superpopulation)
            keep,inner,mask=prepare_inner(data.iloc[:,1:].to_numpy(np.float32),target,c['split']['inner'],screen_pairs=True)
            assert data.columns[1:].to_numpy()[keep].tolist()==frozen['feature_names']
            # Retain only the compact screening statistics for the second model.
            inner_cache[screen_key]=[dict(pair_joint=f['pair_joint'],redundancy=f['redundancy']) for f in inner]
        for method in METHODS:
            path=frozen['panels'][method]
            expected_k=min(int(k) for k,v in path.items() if v['inner_metric']['accuracy']>=frozen['threshold']-1e-12)
            assert frozen['chosen_k'][method]==expected_k
            for k,panel in path.items():
                k=int(k)
                assert len(panel['rsids'])==len(set(panel['rsids']))==k
                q=p[(p.method==method)&(p.k==k)]
                assert len(q)==len(test_samples) and q['sample'].is_unique
                row=m[(m.method==method)&(m.k==k)].iloc[0]
                assert abs(row.accuracy-accuracy_score(q.true,q.predicted))<1e-12
                assert abs(row.macro_f1-f1_score(q.true,q.predicted,average='macro',zero_division=0))<1e-12
                assert bool(row.selected)==(k==expected_k)
                assert abs(row.inner_accuracy-panel['inner_metric']['accuracy'])<1e-12
                panels.append(dict(dataset=c['dataset'],model=c['model'],seed=c['seed'],outer_fold=c['outer_fold'],method=method,k=k,selected=k==expected_k,rsids=panel['rsids']))
        # Verify winner maximizes inner accuracy across the actual screened pool.
        # Cache contains full-fold metrics and is unique to this exact config.
        db=sqlite3.connect(folder/'scores.sqlite')
        cache={key:json.loads(value) for key,value in db.execute('SELECT key,value FROM scores')};db.close()
        for method,width in [('greedy_pair',2),('greedy_single',1)]:
            trace=json.loads((folder/f'{method}_trace.json').read_text())
            prev=[]
            for t in trace:
                assert len(set(t['columns'])-set(prev))==width
                assert t['candidates_available']==__import__('math').comb(d-len(prev),width)
                expected_count=min(128,t['candidates_available']) if width==2 else t['candidates_available']
                assert t['candidates_evaluated']==expected_count
                remaining=[j for j in range(d) if j not in prev]
                moves=list(itertools.combinations(remaining,width))
                if width==2:moves=shortlist_moves(moves,prev,inner_cache[screen_key],128)
                keys=[json.dumps(['subset',sorted((*prev,*move))],separators=(',',':')) for move in moves]
                assert all(key in cache for key in keys)
                winner=max(range(len(keys)),key=lambda i:cache[keys[i]]['accuracy'])
                assert t['added']==list(moves[winner])
                assert t['columns']==sorted((*prev,*moves[winner]))
                key=json.dumps(['subset',sorted(t['columns'])],separators=(',',':'))
                assert abs(cache[key]['accuracy']-t['metric']['accuracy'])<1e-12
                assert len(cache[key]['fold_metrics'])==3
                assert abs(cache[key]['accuracy']-np.mean([v['accuracy'] for v in cache[key]['fold_metrics']]))<1e-12
                prev=t['columns']
        metrics.append(m);predictions.append(p);configs.append(c)
        print('AUDITED',folder.name,flush=True)
    assert len(codehashes)==1
    m=pd.concat(metrics,ignore_index=True);p=pd.concat(predictions,ignore_index=True)
    for (ds,model,seed,method,k),q in p.groupby(['dataset','model','seed','method','k']):
        assert len(q)==len(meta) and q['sample'].is_unique,(ds,model,seed,method,k)
    output.mkdir(parents=True,exist_ok=True)
    m.to_csv(output/'all_metrics.csv',index=False)
    p.to_csv(output/'all_predictions.csv',index=False)
    atomic(output/'all_panels.json',panels)
    atomic(output/'verification.json',dict(status='passed' if require_complete else 'checked_partial',completed_outer_runs=len(expected),code_sha256=next(iter(codehashes)),
        nested_split_disjointness='passed',out_of_fold_coverage='each individual exactly once per seed per method and K',
        metrics_recomputed_from_predictions='passed',frozen_panels_and_artifact_hashes='passed',
        screened_candidates_and_accuracy_argmax='reconstructed and verified at every step',
        note='15 repeated folds are dependent; SD is descriptive, not an IID confidence interval'))
    return m,p,pd.DataFrame(panels),configs


def axes_four(title):
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.1),layout='constrained')
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            axes[i,j].set_title(('Kidd-55' if ds=='kidd' else 'Seldin (127 SNPs)')+' / '+('XGBoost' if model=='xgboost' else 'TabPFN'))
    return fig,axes


def save(fig,path):
    fig.savefig(path,dpi=210,bbox_inches='tight');fig.savefig(path.with_suffix('.svg'),bbox_inches='tight');plt.close(fig)


def plot_same_k(same,figures):
    """Expose the small pair-versus-single effect instead of hiding it in K=2 gains."""
    fig,axes=axes_four('Same K=10')
    baselines=['greedy_single','mrmr','top_mi']
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            for row,method in enumerate(baselines):
                values=same[(same.dataset==ds)&(same.model==model)&(same.k==10)&(same.baseline==method)].delta_accuracy_pp
                assert len(values)==15
                mean,sd=values.mean(),values.std()
                ax.errorbar(mean,row,xerr=sd,fmt='o',color=COLORS[method],capsize=5,markersize=7,lw=2)
                ax.annotate(f'{mean:+.2f} pp',(mean,row),xytext=(0,11),textcoords='offset points',ha='center',fontsize=11,fontweight='bold',color=COLORS[method])
            ax.axvline(0,color='#666666',ls='--',lw=1)
            ax.set(yticks=range(3),yticklabels=[LABELS[b] for b in baselines],xlabel='Pair minus baseline accuracy (pp), K=10',ylim=(2.5,-.6))
            ax.grid(axis='x',alpha=.2);ax.margins(x=.18)
    save(fig,figures/'same_k_gain.png')


def analyze(m,p,panels,configs,output,figures):
    figures.mkdir(parents=True,exist_ok=True)
    full=m[(m.method=='greedy_pair')&(m.k>20)].rename(columns={'accuracy':'full_accuracy','macro_f1':'full_f1'})
    full=full[['dataset','model','seed','outer_fold','full_accuracy','full_f1']]
    selected=m[m.selected].merge(full,on=['dataset','model','seed','outer_fold'],validate='many_to_one')
    selected['delta_full_pp']=100*(selected.accuracy-selected.full_accuracy)
    selected['inner_outer_gap_pp']=100*(selected.inner_accuracy-selected.accuracy)
    selected.to_csv(output/'selected_metrics.csv',index=False)
    compact=m[(m.method=='greedy_pair')&(m.k==20)].merge(full,on=['dataset','model','seed','outer_fold'])
    compact['delta_full_pp']=100*(compact.accuracy-compact.full_accuracy)
    compact.to_csv(output/'compact_k20_metrics.csv',index=False)
    summary=selected.groupby(['dataset','model','method']).agg(n_folds=('accuracy','size'),accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),k_median=('k','median'),k_min=('k','min'),k_max=('k','max'),delta_full_mean_pp=('delta_full_pp','mean'),delta_full_sd_pp=('delta_full_pp','std'),inner_outer_gap_mean_pp=('inner_outer_gap_pp','mean'),compact_threshold_success=('threshold_reached','sum')).reset_index()
    summary.to_csv(output/'summary.csv',index=False)
    seed_rows=[]
    for key,q in p[p.selected].groupby(['dataset','model','seed','method']):
        assert len(q)==2504 and q['sample'].is_unique
        seed_rows.append(dict(zip(['dataset','model','seed','method'],key),accuracy=accuracy_score(q.true,q.predicted),macro_f1=f1_score(q.true,q.predicted,average='macro',zero_division=0)))
    seeds=pd.DataFrame(seed_rows);seeds.to_csv(output/'seed_oof_metrics.csv',index=False)
    same=[]
    for (ds,model,seed,fold,k),q in m[m.k<=20].groupby(['dataset','model','seed','outer_fold','k']):
        pair=q[q.method=='greedy_pair'].iloc[0]
        for method in ['greedy_single','top_mi','mrmr']:
            b=q[q.method==method].iloc[0]
            same.append(dict(dataset=ds,model=model,seed=seed,outer_fold=fold,k=k,baseline=method,delta_accuracy_pp=100*(pair.accuracy-b.accuracy),delta_macro_f1_pp=100*(pair.macro_f1-b.macro_f1)))
    same=pd.DataFrame(same);same.to_csv(output/'same_k_comparisons.csv',index=False)

    fig,axes=axes_four('Accuracy')
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j];q=m[(m.dataset==ds)&(m.model==model)]
            for method in METHODS:
                g=q[(q.method==method)&(q.k<=20)].groupby('k').accuracy.agg(['mean','std'])
                ax.plot(g.index,100*g['mean'],color=COLORS[method],label=LABELS[method],lw=1.8)
                ax.fill_between(g.index,100*(g['mean']-g['std']),100*(g['mean']+g['std']),color=COLORS[method],alpha=.09)
            baseline=100*q[(q.method=='greedy_pair')&(q.k>20)].accuracy.mean()
            ax.axhline(baseline,color='#555555',ls='--',lw=1.2,label='Full panel')
            ax.set(xlabel='Assayed SNPs (K)',ylabel='Outer accuracy (%)',xticks=[2,6,10,14,18,20]);ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=9)
    save(fig,figures/'accuracy_k.png')

    plot_same_k(same,figures)

    fig,axes=axes_four('Seed robustness')
    seed_colors=['#C00000','#2874A6','#22936A']
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            q=selected[(selected.dataset==ds)&(selected.model==model)&(selected.method=='greedy_pair')]
            for seed,color,offset in zip(SEEDS,seed_colors,[-.2,0,.2]):
                v=q[q.seed==seed].sort_values('outer_fold')
                ax.scatter(v.outer_fold+1+offset,100*v.accuracy,c=color,label=f'Seed {seed}',s=35)
                ax.plot(v.outer_fold+1+offset,100*v.accuracy,c=color,alpha=.35,lw=.8)
            ax.set(xlabel='Outer fold',ylabel='Selected panel accuracy (%)',xticks=[1,2,3,4,5]);ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    save(fig,figures/'seed_robustness.png')

    fig,axes=axes_four('Confusions')
    classes=['AFR','AMR','EAS','EUR','SAS']
    recalls=[]
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            q=p[(p.dataset==ds)&(p.model==model)&(p.method=='greedy_pair')&(p.k==20)]
            cm=confusion_matrix(q.true,q.predicted,labels=list(range(5)),normalize='true')
            ax.imshow(cm,vmin=0,vmax=1,cmap='Reds')
            for a in range(5):
                recalls.append(dict(dataset=ds,model=model,ancestry=classes[a],recall=cm[a,a]))
                for b in range(5):ax.text(b,a,f'{100*cm[a,b]:.0f}',ha='center',va='center',fontsize=9,color='white' if cm[a,b]>.6 else '#222222')
            ax.set(xticks=range(5),xticklabels=classes,yticks=range(5),yticklabels=classes,xlabel='Predicted ancestry',ylabel='True ancestry')
    save(fig,figures/'confusions.png')
    pd.DataFrame(recalls).to_csv(output/'class_recall.csv',index=False)

    fig,axes=axes_four('Stability')
    stability=[]
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            q=panels[(panels.dataset==ds)&(panels.model==model)&(panels.method=='greedy_pair')&(panels.k==10)]
            counts={}
            for ids in q.rsids:
                for rs in ids:counts[rs]=counts.get(rs,0)+1
            top=sorted(counts,key=lambda s:(-counts[s],s))[:10]
            sets=[set(v) for v in q.rsids]
            jac=[len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)]
            stability.append(dict(dataset=ds,model=model,k=10,n_panels=len(sets),jaccard_mean=float(np.mean(jac)),jaccard_median=float(np.median(jac))))
            ax.barh(range(len(top)),[100*counts[s]/15 for s in top],color=COLORS['greedy_pair'],alpha=.82)
            ax.set(yticks=range(len(top)),yticklabels=top,xlim=(0,105),xlabel='Selection frequency across 15 folds (%)')
            ax.invert_yaxis();ax.tick_params(axis='y',labelsize=8);ax.text(.98,.02,f'Median Jaccard {np.median(jac):.2f}',transform=ax.transAxes,ha='right',fontsize=9)
    save(fig,figures/'stability.png')
    pd.DataFrame(stability).to_csv(output/'stability.csv',index=False)

    fig,axes=axes_four('Selection optimism')
    for i,ds in enumerate(DS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            q=selected[(selected.dataset==ds)&(selected.model==model)&(selected.method=='greedy_pair')]
            for seed,color in zip(SEEDS,seed_colors):
                v=q[q.seed==seed];ax.scatter(100*v.inner_accuracy,100*v.accuracy,color=color,label=str(seed),s=32)
            lo=min(q.inner_accuracy.min(),q.accuracy.min())*100-1;hi=max(q.inner_accuracy.max(),q.accuracy.max())*100+1
            ax.plot([lo,hi],[lo,hi],ls='--',c='#777777');ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Inner CV accuracy (%)',ylabel='Outer test accuracy (%)');ax.grid(alpha=.15)
            ax.text(.03,.97,f'Mean inner minus outer: {q.inner_outer_gap_pp.mean():+.2f} pp',transform=ax.transAxes,va='top',fontsize=9)
    save(fig,figures/'selection_gap.png')
    from week3_classification_metrics import run as classification_metrics
    classification_metrics(predictions=p,existing=m,output=output)
    return summary,selected,seeds,same


def main():
    a=argparse.ArgumentParser();a.add_argument('--raw',type=Path,default=ROOT/'results/week3/raw')
    a.add_argument('--check-available',action='store_true',help='Audit completed jobs only; never publish partial results')
    args=a.parse_args()
    if args.check_available:
        audit(args.raw,ROOT/'results/week3/preflight',require_complete=False)
        print('PREFLIGHT PASSED; final publication still requires all 60 runs',flush=True)
        return
    out=ROOT/'results/week3/analysis'
    m,p,panels,configs=audit(args.raw,out)
    analyze(m,p,panels,configs,out,ROOT/'figures/week3')
    print('VERIFIED AND ANALYZED: 60 outer-fold runs',flush=True)

if __name__=='__main__':main()
