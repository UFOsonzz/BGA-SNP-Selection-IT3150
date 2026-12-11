"""Audit every adaptive search and recompute all outer metrics from predictions."""
from pathlib import Path
import itertools
import importlib.metadata
import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import week3_cv as core
import week6_experiment as w

ROOT=Path(__file__).resolve().parents[1];RAW=ROOT/'results/week6/raw'
OUT=ROOT/'results/week6/analysis';FIG=ROOT/'figures/week6'
LABELS=['AFR','AMR','EAS','EUR','SAS'];DS={'kidd':'Kidd-55','seldin':'Seldin-127'}
COLORS={'old':'#BB2439','new':'#126EA0','xgboost_full':'#666666','tabpfn_full':'#6F4A9E'}
NAMES={'old':'Công thức cũ','new':'Công thức mới','xgboost_full':'XGBoost full','tabpfn_full':'TabPFN full (mốc cũ)'}


def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close(fig)


def export(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')


def audit(datasets=None,allow_incomplete=False):
    assert core.digest(core.__file__)==w.ENGINE_SHA
    assert {k:importlib.metadata.version(k) for k in w.VERSIONS}==w.VERSIONS,'Audit in the pinned Week6 scoring environment'
    jobcfg=json.loads((ROOT/'results/week6/jobs.json').read_text())
    if not allow_incomplete:assert all(j.get('downloaded') for j in jobcfg['jobs'])
    meta=pd.read_csv(ROOT/'data/processed/samples.csv')
    manifest=core.make_manifest(meta,w.SEEDS,5,3)
    frozen_source=json.loads((ROOT/'results/week6/source_deck.json').read_text())
    assert core.digest(ROOT/frozen_source['source'])==frozen_source['sha256']
    all_metrics=[];all_pred=[];selected=[];panels=[];traces=[];costs=[];hashes={};auditrows=[]
    for ds in datasets or ['kidd','seldin']:
        frame=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv')
        x=frame.iloc[:,1:].to_numpy(np.float32);y=pd.Categorical(meta.superpopulation,categories=LABELS).codes
        for row in manifest:
            folder=RAW/f'{ds}_s{row["seed"]}_f{row["outer_fold"]}'
            if allow_incomplete and not (folder/'complete.json').exists():continue
            cfg=json.loads((folder/'config.json').read_text());done=json.loads((folder/'complete.json').read_text())
            freeze=json.loads((folder/'search_complete.json').read_text())
            assert freeze['frozen_sha256']==done['frozen_sha256'] and freeze['frozen_unix']<=done['completed_unix']
            assert cfg['split']==row and cfg['protocol']==w.PROTOCOL
            assert cfg['wrapper_sha256']==jobcfg['wrapper_sha256']==core.digest(w.__file__)
            for n,h in cfg['data_sha256'].items():assert core.digest(ROOT/'data/processed'/n)==h
            assert done['metrics_sha256']==core.digest(folder/'metrics.csv')
            assert done['predictions_sha256']==core.digest(folder/'predictions.csv')
            q=pd.read_csv(folder/'metrics.csv');p=pd.read_csv(folder/'predictions.csv')
            keep,folds,_=core.prepare_inner(x,y,row['inner'],screen_pairs=True);w.add_statistics(folds,y)
            names=frame.columns[1:].to_numpy()[keep];d=len(names)
            with sqlite3.connect(f'file:{folder / "scores.sqlite"}?mode=ro',uri=True) as conn:
                cache={key:json.loads(value) for key,value in conn.execute('SELECT key,value FROM scores')}
            key=lambda cols:core.Scores.key(('subset',tuple(sorted(cols))))
            full=cache[key(range(d))];threshold=full['accuracy']-.01
            for variant in ['old','new']:
                fpath=folder/f'{variant}_frozen_selection.json'
                f=json.loads(fpath.read_text());assert core.digest(fpath)==done['frozen_sha256'][variant]
                assert f['class_names']==LABELS and f['feature_names']==names.tolist()
                trace=json.loads((folder/f'{variant}_trace.json').read_text());prev=[]
                for step in trace:
                    remaining=[j for j in range(d) if j not in prev];width=min(2,len(remaining))
                    moves=list(itertools.combinations(remaining,width));available=len(moves)
                    if width==2:moves=w.shortlist(moves,prev,folds,variant)
                    tasks=[tuple(sorted((*prev,*move))) for move in moves]
                    values=[cache[key(cols)] for cols in tasks]
                    win=max(range(len(tasks)),key=lambda i:values[i]['accuracy'])
                    assert list(tasks[win])==step['columns'] and list(moves[win])==step['added']
                    assert values[win]==step['metric'] and len(tasks)==step['candidates_evaluated']
                    assert available==step['candidates_available']
                    assert step['k']==len(prev)+width
                    if prev:assert previous_accuracy<threshold-1e-12,'Search continued after first passing step'
                    previous_accuracy=step['metric']['accuracy'];prev=step['columns']
                    assert f['path'][str(step['k'])]['rsids']==names[prev].tolist()
                    traces.append(dict(dataset=ds,variant=variant,seed=row['seed'],outer_fold=row['outer_fold'],
                        k=step['k'],added=';'.join(names[step['added']]),rsids=';'.join(names[prev]),
                        inner_accuracy=step['metric']['accuracy'],inner_deficit_pp=step['inner_deficit_pp'],
                        candidates_available=available,candidates_evaluated=len(tasks),
                        **step['selected_pair_components']))
                    for j in prev:panels.append(dict(dataset=ds,variant=variant,seed=row['seed'],outer_fold=row['outer_fold'],k=step['k'],rsid=names[j],selected=step['k']==f['chosen_k']))
                assert trace[-1]['k']==f['chosen_k'] and trace[-1]['metric']['accuracy']>=threshold-1e-12
                assert f['compact']==(f['chosen_k']<d)
                qm=q[(q.variant==variant)&q.selected].iloc[0]
                full_outer=float(q[(q.variant==variant)&q.is_full].accuracy.iloc[0])
                selected.append(dict(dataset=ds,variant=variant,seed=row['seed'],outer_fold=row['outer_fold'],
                    k=f['chosen_k'],full_k=d,retained_fraction=f['chosen_k']/d,
                    inner_deficit_pp=f['chosen_inner_deficit_pp'],compact=f['compact'],
                    rsids=';'.join(names[prev]),full_inner_accuracy=full['accuracy'],
                    selected_inner_accuracy=trace[-1]['metric']['accuracy'],
                    full_outer_accuracy=full_outer,outer_deficit_xgboost_full_pp=100*(full_outer-qm.accuracy),
                    outer_within_1pp=full_outer-qm.accuracy<=.01+1e-12,
                    **{k:float(qm[k]) for k in ['accuracy','macro_precision','macro_recall','macro_f1']}))
                # Every saved outer metric must equal a fresh calculation.
                for mr in q[q.variant==variant].itertuples():
                    pp=p[(p.variant==variant)&(p.k==mr.k)]
                    assert set(pp['sample'])==set(meta.iloc[row['test']]['sample']) and pp['sample'].is_unique
                    expected=pd.Series(y[row['test']],index=meta.iloc[row['test']]['sample'])
                    assert np.array_equal(pp.true.to_numpy(),pp['sample'].map(expected).to_numpy())
                    mm=w.metrics(pp.true,pp.predicted)
                    assert all(abs(mm[k]-getattr(mr,k))<1e-12 for k in mm)
                auditrows.append(dict(dataset=ds,variant=variant,seed=row['seed'],outer_fold=row['outer_fold'],
                    steps=len(trace),chosen_k=f['chosen_k'],winner_reconstructed=True,stopped_at_first_threshold=True,
                    frozen_before_outer=True))
                hashes[str(fpath.relative_to(ROOT))]=core.digest(fpath)
            # Shared full XGBoost predictions must be exactly equal.
            a=p[(p.variant=='old')&p.is_full].sort_values('sample');b=p[(p.variant=='new')&p.is_full].sort_values('sample')
            assert np.array_equal(a[['sample','true','predicted']].to_numpy(),b[['sample','true','predicted']].to_numpy())
            imported=json.loads((folder/'cache_provenance.json').read_text())['imported_scores']
            costs.append(dict(dataset=ds,seed=row['seed'],outer_fold=row['outer_fold'],scores_total=len(cache),
                scores_imported=imported,scores_new=len(cache)-imported,new_inner_fits=3*(len(cache)-imported),
                candidate_panels_evaluated=sum(t['candidates_evaluated'] for t in traces if t['dataset']==ds and t['seed']==row['seed'] and t['outer_fold']==row['outer_fold']),
                last_attempt_fold_seconds=done['elapsed_seconds']))
            all_metrics.append(q);all_pred.append(p)
            for name in ['config.json','complete.json','metrics.csv','predictions.csv','search_complete.json','scores.sqlite']:
                hashes[str((folder/name).relative_to(ROOT))]=core.digest(folder/name)
            print('AUDIT PASSED',folder.name,flush=True)
    return pd.concat(all_metrics,ignore_index=True),pd.concat(all_pred,ignore_index=True),pd.DataFrame(selected),pd.DataFrame(panels),pd.DataFrame(traces),pd.DataFrame(costs),pd.DataFrame(auditrows),hashes


def historical_full(meta,manifest):
    allp=[];evidence=[]
    for ds in ['kidd','seldin']:
        full_k=55 if ds=='kidd' else 127
        for row in manifest:
            folder=ROOT/f'results/week4/raw/budget256/{ds}_tabpfn_s{row["seed"]}_f{row["outer_fold"]}'
            cfg=json.loads((folder/'config.json').read_text());complete=json.loads((folder/'complete.json').read_text())
            assert cfg['split']==row
            assert cfg['dataset']==ds and cfg['model']=='tabpfn' and cfg['code_sha256']==w.ENGINE_SHA
            assert cfg['tabpfn']==dict(version='2.0.9',n_estimators=1,fit_mode='low_memory',context='all training rows')
            assert core.digest(folder/'predictions.csv')==complete['predictions_sha256']
            assert core.digest(folder/'frozen_selection.json')==complete['frozen_sha256']
            frozen=json.loads((folder/'frozen_selection.json').read_text())
            assert frozen['class_names']==LABELS and len(frozen['feature_names'])==full_k
            for n,h in cfg['data_sha256'].items():assert core.digest(ROOT/'data/processed'/n)==h
            p=pd.read_csv(folder/'predictions.csv')
            p=p[(p.method=='greedy_pair')&(p.k==full_k)].copy();assert len(p)==len(row['test'])
            assert set(p['sample'])==set(meta.iloc[row['test']]['sample']) and p['sample'].is_unique
            p['variant']='tabpfn_full';allp.append(p)
            evidence.append(dict(dataset=ds,seed=row['seed'],outer_fold=row['outer_fold'],
                source=str((folder/'predictions.csv').relative_to(ROOT)),sha256=complete['predictions_sha256'],
                source_model='TabPFN v2.0.9 full training context, 1 estimator',split_identical=True))
    return pd.concat(allp,ignore_index=True),pd.DataFrame(evidence)


def summaries(pred,chosen,panels,baseline):
    selected=pred[pred.selected].copy();selected['evaluation']='selected'
    full=pred[(pred.variant=='old')&pred.is_full].copy();full['variant']='xgboost_full';full['evaluation']='full'
    baseline=baseline.copy();baseline['evaluation']='full'
    main=pd.concat([selected,full,baseline],ignore_index=True)
    rows=[];classes=[]
    for (ds,v,seed),p in main.groupby(['dataset','variant','seed']):
        assert len(p)==2504 and p['sample'].nunique()==2504
        r=dict(dataset=ds,variant=v,seed=seed,n=2504,**w.metrics(p.true,p.predicted))
        qs=chosen[(chosen.dataset==ds)&(chosen.variant==v)&(chosen.seed==seed)]
        r.update(k_mean=float(qs.k.mean()) if len(qs) else int(p.k.iloc[0]),
            k_median=float(qs.k.median()) if len(qs) else int(p.k.iloc[0]),
            k_min=int(qs.k.min()) if len(qs) else int(p.k.iloc[0]),k_max=int(qs.k.max()) if len(qs) else int(p.k.iloc[0]))
        rows.append(r)
        pr,re,f1,support=precision_recall_fscore_support(p.true,p.predicted,labels=range(5),zero_division=0)
        for i,label in enumerate(LABELS):classes.append(dict(dataset=ds,variant=v,seed=seed,ancestry=label,precision=pr[i],recall=re[i],f1=f1[i],support=int(support[i])))
    oof=pd.DataFrame(rows);byclass=pd.DataFrame(classes)
    summary=oof.groupby(['dataset','variant']).agg(
        **{k+'_mean':(k,'mean') for k in ['accuracy','macro_precision','macro_recall','macro_f1','k_mean']},
        **{k+'_sd':(k,'std') for k in ['accuracy','macro_f1']}).reset_index()
    pairs=[]
    for (ds,seed),p in oof.groupby(['dataset','seed']):
        p=p.set_index('variant');r=dict(dataset=ds,seed=seed)
        for v in ['old','new']:
            for k in ['accuracy','macro_precision','macro_recall','macro_f1','k_mean','k_min','k_max']:r[v+'_'+k]=p.loc[v,k]
            r[v+'_deficit_xgboost_full_pp']=100*(p.loc['xgboost_full','accuracy']-p.loc[v,'accuracy'])
            r[v+'_deficit_tabpfn_full_pp']=100*(p.loc['tabpfn_full','accuracy']-p.loc[v,'accuracy'])
        r['new_minus_old_accuracy_pp']=100*(p.loc['new','accuracy']-p.loc['old','accuracy'])
        r['new_minus_old_macro_f1_pp']=100*(p.loc['new','macro_f1']-p.loc['old','macro_f1'])
        r['new_minus_old_k_mean']=p.loc['new','k_mean']-p.loc['old','k_mean'];pairs.append(r)
    overlap=[]
    for (ds,seed,fold),q in chosen.groupby(['dataset','seed','outer_fold']):
        common=int(q.k.min());ps=panels[(panels.dataset==ds)&(panels.seed==seed)&(panels.outer_fold==fold)&(panels.k==common)]
        a=set(ps[ps.variant=='old'].rsid);b=set(ps[ps.variant=='new'].rsid)
        assert len(a)==len(b)==common
        overlap.append(dict(dataset=ds,seed=seed,outer_fold=fold,k=common,jaccard=len(a&b)/len(a|b),n_overlap=len(a&b),same_panel=a==b))
    freq=panels[panels.selected].groupby(['dataset','variant','rsid']).size().rename('selected_count').reset_index()
    freq['panel_count']=25;freq['selection_frequency']=freq.selected_count/25
    freq['warning']='Adaptive K differs; descriptive frequency, not a same-K stability comparison'
    return main,oof,summary,byclass,pd.DataFrame(pairs),pd.DataFrame(overlap),freq


def curves(pred,chosen):
    rows=[]
    for (ds,v,seed,k),p in pred[~pred.is_full].groupby(['dataset','variant','seed','k']):
        if p.outer_fold.nunique()==5 and len(p)==2504:
            rows.append(dict(dataset=ds,variant=v,seed=seed,k=k,**w.metrics(p.true,p.predicted)))
    curve=pd.DataFrame(rows)
    # Only K values present in all 25 outer folds AND both search variants are
    # used for the paired curve. Later adaptive tails are never pooled as if
    # they came from the same set of cases.
    flags=curve.groupby(['dataset','variant','k']).seed.nunique()
    keep=[]
    for ds in ['kidd','seldin']:
        ks=sorted(set(curve[curve.dataset==ds].k))
        for k in ks:
            if all(flags.get((ds,v,k),0)==5 for v in ['old','new']):keep.append((ds,k))
    curve['complete_paired_support']=[(ds,k) in keep for ds,k in zip(curve.dataset,curve.k)]
    return curve


def figures(main,oof,summary,chosen,paired,curve,byclass,freq,costs):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        for v in ['old','new']:
            c=curve[(curve.dataset==ds)&(curve.variant==v)&curve.complete_paired_support]
            s=c.groupby('k').accuracy.agg(['mean','std'])
            ax.plot(s.index,100*s['mean'],marker='o',color=COLORS[v],label=NAMES[v])
            ax.fill_between(s.index,100*(s['mean']-s['std']),100*(s['mean']+s['std']),alpha=.12,color=COLORS[v])
        for v in ['xgboost_full','tabpfn_full']:
            acc=summary[(summary.dataset==ds)&(summary.variant==v)].accuracy_mean.iloc[0]
            ax.axhline(100*acc,color=COLORS[v],ls='--',label=NAMES[v])
        ax.set(title=DS[ds],xlabel='Số SNP K',ylabel='Accuracy OOF (%)');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8,loc='lower right');fig.tight_layout();savefig(fig,'accuracy_common_K')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        q=chosen[chosen.dataset==ds]
        for i,v in enumerate(['old','new']):
            z=q[q.variant==v].k.to_numpy();ax.boxplot([z],positions=[i],widths=.45,showfliers=False)
            ax.scatter(i+np.linspace(-.12,.12,len(z)),z,s=22,alpha=.7,color=COLORS[v])
        ax.axhline(20,color='#888888',ls=':',label='Giới hạn cũ K=20')
        ax.set(xticks=[0,1],xticklabels=['Cũ','Mới'],ylabel='K* chọn bằng inner CV',title=DS[ds]);ax.legend(fontsize=8)
    fig.tight_layout();savefig(fig,'selected_K')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        for v in ['old','new']:
            q=oof[(oof.dataset==ds)&(oof.variant==v)].set_index('seed').loc[w.SEEDS]
            ax.plot(range(5),100*q.accuracy,marker='o',label=NAMES[v],color=COLORS[v])
        for v in ['xgboost_full','tabpfn_full']:
            q=oof[(oof.dataset==ds)&(oof.variant==v)].set_index('seed').loc[w.SEEDS]
            ax.plot(range(5),100*q.accuracy,marker='.',ls='--',label=NAMES[v],color=COLORS[v])
        ax.set(xticks=range(5),xticklabels=w.SEEDS,title=DS[ds],xlabel='Seed',ylabel='Accuracy OOF (%)');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.tight_layout();savefig(fig,'selected_accuracy_by_seed')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        q=paired[paired.dataset==ds].set_index('seed').loc[w.SEEDS]
        ax.bar(np.arange(5)-.17,q.new_minus_old_accuracy_pp,.34,label='Δ accuracy (pp)',color='#126EA0')
        ax.bar(np.arange(5)+.17,q.new_minus_old_macro_f1_pp,.34,label='Δ macro-F1 (pp)',color='#509B68')
        ax.axhline(0,color='#777777',lw=.8);ax.set(xticks=range(5),xticklabels=w.SEEDS,title=DS[ds],ylabel='Mới − cũ (điểm phần trăm)')
    axes[1].legend(fontsize=8);fig.tight_layout();savefig(fig,'paired_seed_gains')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        q=summary[summary.dataset==ds].set_index('variant')
        for i,v in enumerate(['old','new','xgboost_full','tabpfn_full']):
            vals=[100*q.loc[v,k+'_mean'] for k in ['accuracy','macro_precision','macro_recall','macro_f1']]
            ax.bar(np.arange(4)+(i-1.5)*.19,vals,.19,label=NAMES[v],color=COLORS[v])
        ax.set(xticks=range(4),xticklabels=['Accuracy','Precision','Recall','F1'],title=DS[ds],ylabel='OOF mean 5 seed (%)');ax.set_ylim(75,100)
    axes[1].legend(fontsize=7,loc='lower right');fig.tight_layout();savefig(fig,'classification_metrics')
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for row,ds in enumerate(['kidd','seldin']):
        for col,v in enumerate(['old','new']):
            q=main[(main.dataset==ds)&(main.variant==v)]
            cm=confusion_matrix(q.true,q.predicted,labels=range(5));norm=100*cm/cm.sum(axis=1,keepdims=True)
            ax=axes[row,col];ax.imshow(norm,vmin=0,vmax=100,cmap='Blues')
            for i in range(5):
                for j in range(5):ax.text(j,i,f'{norm[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if norm[i,j]>60 else '#202020')
            ax.set(xticks=range(5),yticks=range(5),xticklabels=LABELS,yticklabels=LABELS,title=DS[ds]+' · '+NAMES[v],xlabel='Dự đoán',ylabel='Nhãn thật')
            pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_counts_{ds}_{v}.csv',encoding='utf-8-sig')
            pd.DataFrame(norm,index=LABELS,columns=LABELS).to_csv(OUT/f'confusion_percent_{ds}_{v}.csv',encoding='utf-8-sig')
    fig.tight_layout();savefig(fig,'confusion_selected')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        q=freq[freq.dataset==ds];top=q.groupby('rsid').selection_frequency.max().nlargest(10).index
        for i,v in enumerate(['old','new']):
            vals=q[q.variant==v].set_index('rsid').selection_frequency.reindex(top,fill_value=0)
            ax.barh(np.arange(len(top))+(i-.5)*.35,vals,.35,label=NAMES[v],color=COLORS[v])
        ax.set(yticks=range(len(top)),yticklabels=top,xlim=(0,1.05),title=DS[ds],xlabel='Tần suất trong 25 panel K* khác nhau');ax.invert_yaxis()
    axes[1].legend(fontsize=8);fig.tight_layout();savefig(fig,'marker_frequency_adaptive')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,ds in zip(axes,['kidd','seldin']):
        q=paired[paired.dataset==ds]
        for i,v in enumerate(['old','new']):
            vals=q[v+'_deficit_xgboost_full_pp'];ax.scatter(np.arange(5)+(i-.5)*.12,vals,label=NAMES[v],color=COLORS[v])
        ax.axhline(1,ls='--',color='#BB2439',label='Ngưỡng 1 pp (chỉ chọn ở inner)')
        ax.axhline(0,color='#888888',lw=.8);ax.set(xticks=range(5),xticklabels=q.seed,title=DS[ds],ylabel='Full XGBoost − panel OOF (pp)',xlabel='Seed')
    axes[1].legend(fontsize=8);fig.tight_layout();savefig(fig,'outer_deficit_vs_full')


def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    q,p,chosen,panels,trace,cost,audits,hashes=audit()
    meta=pd.read_csv(ROOT/'data/processed/samples.csv');manifest=core.make_manifest(meta,w.SEEDS,5,3)
    baseline,provenance=historical_full(meta,manifest)
    mainp,oof,summary,byclass,paired,overlap,freq=summaries(p,chosen,panels,baseline)
    curve=curves(p,chosen)
    frames={'metrics_by_fold':q,'selected_panels_by_fold':chosen,'panels_long':panels,
        'selection_trace':trace,'compute_cost':cost,'audit_by_fold':audits,
        'tabpfn_full_provenance':provenance,'metrics_oof_by_seed':oof,'summary':summary,
        'metrics_by_class_oof':byclass,'paired_five_seeds':paired,'panel_overlap_same_K':overlap,
        'selection_frequency_adaptive':freq,'accuracy_curve_by_seed':curve}
    for name,frame in frames.items():export(frame,name)
    with pd.ExcelWriter(OUT/'BGA_Tuan6_SoSanh_5Seed.xlsx',engine='xlsxwriter') as writer:
        for name,frame in frames.items():
            if len(frame)>100000:continue
            sheet=name[:31];frame.to_excel(writer,sheet_name=sheet,index=False)
            ws=writer.sheets[sheet];ws.freeze_panes(1,0);ws.autofilter(0,0,len(frame),len(frame.columns)-1);ws.set_column(0,len(frame.columns)-1,18)
    figures(mainp,oof,summary,chosen,paired,curve,byclass,freq,cost)
    core.atomic(OUT/'artifact_hashes.json',hashes)
    core.atomic(OUT/'verification.json',dict(status='passed',paired_outer_folds=50,outer_evaluations=100,
        seeds=w.SEEDS,old_formula='exact historical shortlist function',new_formula=w.PROTOCOL['new_formula'],
        adaptive_stop='first inner deficit <=1 pp; no K20 cap',
        winners='all shortlisted argmax decisions reconstructed',metrics='recomputed from predictions',
        oof_coverage='2504 unique samples per dataset/variant/seed',tabpfn_full='historical predictions, identical splits and input hashes',
        wrapper_sha256=core.digest(w.__file__),artifact_hashes_sha256=core.digest(OUT/'artifact_hashes.json'),
        audit_package_versions={k:importlib.metadata.version(k) for k in w.VERSIONS},
        output_sha256={p.name:core.digest(p) for p in OUT.glob('*.csv')},
        limitations='Repeated seeds reuse individuals; adaptive K differs; descriptive SD, no IID significance or external validation'))
    print('AUDITED 100 outer evaluations; exported CSV/XLSX/PNG/SVG',flush=True)


if __name__=='__main__':main()
