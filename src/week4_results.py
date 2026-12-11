"""Audit all 200 paired fold artifacts, then derive tables and figures.

Every reported classification metric is recomputed from saved outer predictions.
The five seed repetitions share people; SD is descriptive, never an IID CI.
"""
from pathlib import Path
from itertools import combinations
import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import week3_cv as core
from week4_experiment import SEEDS, OLD_SEEDS, ENGINE_SHA, validate_source, invariant_context

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/week4/analysis'
FIG=ROOT/'figures/week4'
DATASETS=['kidd','seldin'];MODELS=['xgboost','tabpfn'];BUDGETS=[128,256]
CLASS_NAMES=['AFR','AMR','EAS','EUR','SAS']
COLORS={128:'#276A9C',256:'#BF1932'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})


def scores(q):
    p,r,f,_=precision_recall_fscore_support(q.true,q.predicted,labels=range(5),average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(q.true,q.predicted),macro_precision=p,macro_recall=r,macro_f1=f)


def verify_search(folder,c,frozen,inner):
    with sqlite3.connect(f'file:{folder/"scores.sqlite"}?mode=ro',uri=True) as db:
        cache={key:json.loads(value) for key,value in db.execute('SELECT key,value FROM scores')}
    d=len(frozen['feature_names'])
    requested={json.dumps(['subset',list(range(d))],separators=(',',':'))}
    for method in ['top_mi','mrmr']:
        requested.update(json.dumps([method,k],separators=(',',':')) for k in range(2,21,2))
    for method,width in [('greedy_pair',2),('greedy_single',1)]:
        trace=json.loads((folder/f'{method}_trace.json').read_text())
        assert len(trace)==20//width
        prev=[]
        for t in trace:
            remaining=[j for j in range(d) if j not in prev]
            moves=list(combinations(remaining,width))
            assert t['candidates_available']==len(moves)
            if width==2:moves=core.shortlist_moves(moves,prev,inner,c['pair_candidates'])
            assert t['candidates_evaluated']==len(moves)
            keys=[json.dumps(['subset',sorted((*prev,*move))],separators=(',',':')) for move in moves]
            requested.update(keys)
            assert all(key in cache for key in keys)
            winner=max(range(len(keys)),key=lambda i:cache[keys[i]]['accuracy'])
            assert t['added']==list(moves[winner]) and t['columns']==sorted((*prev,*moves[winner]))
            value=cache[keys[winner]]
            assert abs(value['accuracy']-t['metric']['accuracy'])<1e-12
            assert len(value['fold_metrics'])==3
            assert abs(value['accuracy']-np.mean([x['accuracy'] for x in value['fold_metrics']]))<1e-12
            prev=t['columns']
    assert requested<=set(cache)
    return set(cache),requested


def audit(raw):
    expected=[raw/f'budget{b}'/f'{ds}_{model}_s{seed}_f{fold}' for b in BUDGETS for ds in DATASETS for model in MODELS for seed in SEEDS for fold in range(5)]
    missing=[str(p) for p in expected if not (p/'complete.json').exists()]
    if missing:raise RuntimeError(f'Only {200-len(missing)}/200 folds complete: {missing[:3]}')
    assert core.digest(core.__file__)==ENGINE_SHA
    for ds in DATASETS:
        for kind in MODELS:
            paths=list((ROOT/'results/week4/runtimes').glob(f'{ds}_{kind}_attempt*.json'))
            runtimes=[json.loads(p.read_text()) for p in paths]
            assert runtimes and any(v['exit_code']==0 for v in runtimes)
            old=json.loads((ROOT/f'results/week3/runtimes/{ds}_{kind}.json').read_text())
            for v in runtimes:
                assert v['versions']==old['versions']
                assert v['engine_sha256']==ENGINE_SHA
                assert v['wrapper_sha256']==core.digest(ROOT/'src/week4_experiment.py')
                if kind=='tabpfn':assert len(v['gpus'])>=2
    meta=pd.read_csv(ROOT/'data/processed/samples.csv')
    splits={(x['seed'],x['outer_fold']):x for x in core.make_manifest(meta,SEEDS)}
    target=LabelEncoder().fit_transform(meta.superpopulation)
    all_metrics=[];all_panels=[];oof=[];classes=[];computations=[];hashes={};screen_cache={}
    for b in BUDGETS:
        for ds in DATASETS:
            frame=pd.read_csv(ROOT/f'data/processed/{ds}_dosage.csv')
            x=frame.iloc[:,1:].to_numpy(np.float32)
            for model in MODELS:
                for seed in SEEDS:
                    predictions=[]
                    for fold in range(5):
                        folder=raw/f'budget{b}'/f'{ds}_{model}_s{seed}_f{fold}'
                        c=validate_source(folder,ROOT/'data/processed',splits[(seed,fold)],ds,model)
                        assert c['pair_candidates']==b and c['seeds']==(OLD_SEEDS if b==128 and seed in OLD_SEEDS else SEEDS)
                        frozen=json.loads((folder/'frozen_selection.json').read_text())
                        assert frozen['class_names']==CLASS_NAMES
                        done=json.loads((folder/'complete.json').read_text())
                        assert frozen['frozen_unix']<=done['completed_unix']
                        key=(ds,seed,fold)
                        if key not in screen_cache:
                            keep,inner,_=core.prepare_inner(x,target,c['split']['inner'],screen_pairs=True)
                            assert frame.columns[1:].to_numpy()[keep].tolist()==frozen['feature_names']
                            screen_cache[key]=[dict(pair_joint=v['pair_joint'],redundancy=v['redundancy']) for v in inner]
                        score_keys,requested_keys=verify_search(folder,c,frozen,screen_cache[key])
                        n_scores=len(score_keys)
                        p=pd.read_csv(folder/'predictions.csv');m=pd.read_csv(folder/'metrics.csv')
                        test=set(meta.iloc[c['split']['test']]['sample'])
                        assert set(p['sample'])==test
                        for field,value in [('dataset',ds),('model',model),('seed',seed),('outer_fold',fold)]:
                            assert (p[field]==value).all() and (m[field]==value).all()
                        truth=meta.set_index('sample').superpopulation.map(dict(zip(CLASS_NAMES,range(5))))
                        assert (p['true'].to_numpy()==p['sample'].map(truth).to_numpy()).all()
                        for method in core.METHODS:
                            path=frozen['panels'][method]
                            chosen=min(int(k) for k,v in path.items() if v['inner_metric']['accuracy']>=frozen['threshold']-1e-12)
                            assert chosen==frozen['chosen_k'][method]
                            for k,panel in path.items():
                                k=int(k)
                                assert len(panel['rsids'])==len(set(panel['rsids']))==k
                                q=p[(p.method==method)&(p.k==k)]
                                assert len(q)==len(test) and q['sample'].is_unique
                                old=m[(m.method==method)&(m.k==k)]
                                assert len(old)==1
                                old=old.iloc[0];v=scores(q)
                                assert abs(old.accuracy-v['accuracy'])<1e-12 and abs(old.macro_f1-v['macro_f1'])<1e-12
                                assert bool(old.selected)==(k==chosen) and (q.selected==(k==chosen)).all()
                                assert abs(old.inner_accuracy-panel['inner_metric']['accuracy'])<1e-12
                                all_metrics.append(dict(budget=b,**{**old.to_dict(),**v}))
                                all_panels.append(dict(budget=b,dataset=ds,model=model,seed=seed,outer_fold=fold,
                                    method=method,k=k,selected=k==chosen,rsids=panel['rsids']))
                        provenance=folder/'cache_provenance.json'
                        imported=0;reused=0;unused=0
                        if provenance.exists():
                            prov=json.loads(provenance.read_text())
                            assert b==256 and invariant_context(prov['source_config'])==invariant_context(c)
                            baseline=raw/'budget128'/folder.name
                            assert core.digest(baseline/'scores.sqlite')==prov['source_database_sha256']
                            imported=prov['imported_score_count']
                            with sqlite3.connect(f'file:{baseline/"scores.sqlite"}?mode=ro',uri=True) as db:
                                initial={v[0] for v in db.execute('SELECT key FROM scores')}
                            assert len(initial)==imported and score_keys==initial|requested_keys
                            reused=len(initial&requested_keys);unused=len(initial-requested_keys)
                        else:assert score_keys==requested_keys
                        computations.append(dict(budget=b,dataset=ds,model=model,seed=seed,outer_fold=fold,
                            scores_total=n_scores,scores_imported=imported,scores_reused=reused,scores_imported_unused=unused,
                            historical_score_count=n_scores if b==128 and seed in OLD_SEEDS else 0,
                            scores_new=0 if b==128 and seed in OLD_SEEDS else n_scores-imported,
                            historical_import=b==128 and seed in OLD_SEEDS,elapsed_seconds=done['elapsed_seconds']))
                        hashes[str(folder.relative_to(ROOT))]={n:core.digest(folder/n) for n in ['config.json','complete.json','frozen_selection.json','metrics.csv','predictions.csv']}
                        predictions.append(p)
                        print('AUDITED',b,folder.name,flush=True)
                    pred=pd.concat(predictions,ignore_index=True)
                    groups=list(pred.groupby(['method','k']))+[((method,'selected'),q) for method,q in pred[pred.selected].groupby('method')]
                    for (method,k),q in groups:
                        assert len(q)==len(meta) and q['sample'].is_unique
                        row=dict(budget=b,dataset=ds,model=model,seed=seed,method=method,k=k,**scores(q))
                        oof.append(row)
                        pr,re,f1,support=precision_recall_fscore_support(q.true,q.predicted,labels=range(5),zero_division=0)
                        for j,name in enumerate(CLASS_NAMES):
                            classes.append(dict(budget=b,dataset=ds,model=model,seed=seed,method=method,k=k,
                                ancestry=name,precision=pr[j],recall=re[j],f1=f1[j],support=int(support[j])))
                    # Deterministic untouched baselines should not depend on pair budget.
                    for method in ['greedy_single','top_mi','mrmr']:
                        for fold in range(5):
                            other=raw/'budget128'/f'{ds}_{model}_s{seed}_f{fold}'
                            if b==256:
                                old=pd.read_csv(other/'predictions.csv')
                                a=pred[(pred.method==method)&(pred.outer_fold==fold)].sort_values(['k','sample'])
                                z=old[old.method==method].sort_values(['k','sample'])
                                assert np.array_equal(a.predicted.to_numpy(),z.predicted.to_numpy()),'Unchanged baseline predictions differ'
    OUT.mkdir(parents=True,exist_ok=True)
    m=pd.DataFrame(all_metrics);o=pd.DataFrame(oof);panels=pd.DataFrame(all_panels);cost=pd.DataFrame(computations)
    m.to_csv(OUT/'metrics_by_fold.csv',index=False)
    o.to_csv(OUT/'metrics_oof_by_seed.csv',index=False)
    pd.DataFrame(classes).to_csv(OUT/'metrics_by_class_oof.csv',index=False)
    cost.to_csv(OUT/'compute_cost.csv',index=False)
    core.atomic(OUT/'panels.json',all_panels)
    core.atomic(OUT/'artifact_hashes.json',hashes)
    return m,o,panels,cost


def stability(panels):
    rows=[];frequencies=[];paired=[]
    q=panels[(panels.method=='greedy_pair')&panels.k.isin([10,20])]
    for key,g in q.groupby(['budget','dataset','model','k']):
        sets=[set(v) for v in g.rsids]
        assert len(sets)==25
        js=[len(a&b)/len(a|b) for a,b in combinations(sets,2)]
        rows.append(dict(zip(['budget','dataset','model','k'],key),jaccard_mean=np.mean(js),jaccard_median=np.median(js),n_panels=25))
        for rs in sorted(set.union(*sets)):
            n=sum(rs in a for a in sets)
            frequencies.append(dict(zip(['budget','dataset','model','k'],key),rsid=rs,n_selected=n,frequency=n/25))
    for key,g in q.groupby(['dataset','model','seed','outer_fold','k']):
        assert len(g)==2
        a,b=[set(g[g.budget==budget].iloc[0].rsids) for budget in BUDGETS]
        paired.append(dict(zip(['dataset','model','seed','outer_fold','k'],key),jaccard=len(a&b)/len(a|b),same_panel=a==b,n_overlap=len(a&b)))
    return pd.DataFrame(rows),pd.DataFrame(frequencies),pd.DataFrame(paired)


def savefig(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f'{name}.png',dpi=200,bbox_inches='tight')
    fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close(fig)


def four_axes():
    fig,axes=plt.subplots(2,2,figsize=(10.5,5.7),layout='constrained')
    for i,ds in enumerate(DATASETS):
        for j,model in enumerate(MODELS):
            axes[i,j].set_title(f'{"Kidd-55" if ds=="kidd" else "Seldin-127"} / {"XGBoost" if model=="xgboost" else "TabPFN"}')
    return fig,axes


def analyze(m,o,panels,cost):
    # CSV round-trips and mixed numeric/"selected" K values retain object dtype.
    # Keep the sentinel for summaries and pass explicit float arrays to plots.
    o=o.copy()
    o['k']=o['k'].map(lambda v:'selected' if str(v)=='selected' else int(v))
    ids=['dataset','model','seed']
    pair=o[(o.method=='greedy_pair')&(o.k==20)]
    joined=pair[pair.budget==128].drop(columns='budget').merge(pair[pair.budget==256].drop(columns='budget'),on=ids+['method','k'],suffixes=('_128','_256'),validate='one_to_one')
    names=['accuracy','macro_precision','macro_recall','macro_f1']
    for name in names:joined[f'delta_{name}_pp']=100*(joined[f'{name}_256']-joined[f'{name}_128'])
    assert len(joined)==20
    joined.to_csv(OUT/'paired_five_seed_K20.csv',index=False)
    selected=o[o.k=='selected'].copy();selected.to_csv(OUT/'selected_oof_by_seed.csv',index=False)
    compact=m[(m.method=='greedy_pair')&(m.k==20)].copy()
    full=m[(m.method=='greedy_pair')&(m.k>20)][['budget','dataset','model','seed','outer_fold','accuracy']].rename(columns={'accuracy':'full_accuracy'})
    compact=compact.merge(full,on=['budget','dataset','model','seed','outer_fold'],validate='one_to_one')
    compact['delta_full_pp']=100*(compact.accuracy-compact.full_accuracy)
    compact['inner_outer_gap_pp']=100*(compact.inner_accuracy-compact.accuracy)
    compact.to_csv(OUT/'compact_K20_vs_full.csv',index=False)
    compression=[]
    for (budget,ds,model),g in m[(m.method=='greedy_pair')&m.selected].groupby(['budget','dataset','model']):
        q=selected[(selected.budget==budget)&(selected.dataset==ds)&(selected.model==model)]
        c=compact[(compact.budget==budget)&(compact.dataset==ds)&(compact.model==model)]
        compression.append(dict(budget=budget,dataset=ds,model=model,k_median=g.k.median(),k_min=g.k.min(),k_max=g.k.max(),
            compact_success_count=int(g.threshold_reached.sum()),n_outer_folds=25,
            selected_oof_accuracy_mean=q.accuracy.mean(),selected_oof_macro_f1_mean=q.macro_f1.mean(),
            fixed_K20_minus_full_mean_pp=c.delta_full_pp.mean(),inner_outer_gap_K20_mean_pp=c.inner_outer_gap_pp.mean()))
    compression=pd.DataFrame(compression);compression.to_csv(OUT/'compression_summary.csv',index=False)
    summary=pair.groupby(['dataset','model','budget'])[names].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns];summary=summary.reset_index()
    summary.to_csv(OUT/'summary_K20.csv',index=False)
    st,freq,overlap=stability(panels)
    st.to_csv(OUT/'stability.csv',index=False);freq.to_csv(OUT/'selection_frequency.csv',index=False)
    overlap.to_csv(OUT/'paired_panel_overlap.csv',index=False)
    decisions=[]
    for (ds,model),g in joined.groupby(['dataset','model']):
        acc=g.delta_accuracy_pp;f1=g.delta_macro_f1_pp
        next_step=bool(acc.mean()>=.5 and (acc>1e-12).sum()>=4 and f1.mean()>=-1e-12)
        decisions.append(dict(dataset=ds,model=model,mean_accuracy_gain_pp=acc.mean(),min_gain_pp=acc.min(),max_gain_pp=acc.max(),
            improved_seeds=int((acc>1e-12).sum()),tied_seeds=int((acc.abs()<=1e-12).sum()),mean_f1_gain_pp=f1.mean(),
            exploratory_rule_met=next_step,next_budget_authorized=False))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUT/'doubling_decision.csv',index=False)
    by_class=pd.read_csv(OUT/'metrics_by_class_oof.csv')
    by_class=by_class[(by_class.method=='greedy_pair')&(by_class.k.astype(str)=='20')]
    class_summary=by_class.groupby(['budget','dataset','model','ancestry'])[['precision','recall','f1']].agg(['mean','std'])
    class_summary.columns=['_'.join(v) for v in class_summary.columns];class_summary=class_summary.reset_index()
    class_summary.to_csv(OUT/'class_summary_K20.csv',index=False)
    # Workbook is a compact comparison artifact, with all five repetitions visible.
    with pd.ExcelWriter(OUT/'So_sanh_5_lan_chay_128_256.xlsx',engine='openpyxl') as writer:
        for title,df in [('5_seed_K20',joined),('Tong_hop_K20',summary),('Theo_lop_K20',class_summary),('Tat_ca_OOF',o),('Theo_fold',m),('Nen_panel',compression),('K20_so_full',compact),('On_dinh',st),('Tan_suat_SNP',freq),('Trung_panel',overlap),('Chi_phi',cost),('Quyet_dinh',decisions)]:
            df.to_excel(writer,sheet_name=title,index=False)
        pd.DataFrame({'Ghi_chu':[
            'Stored metrics are fractions; metric cells display as percentages. delta_*_pp are percentage points.',
            'Each seed pools five held-out folds: 2504 predictions, one per person.',
            'Five seeds reuse people; their SD is descriptive, not an IID confidence interval.',
            'K20 is fixed; selected uses inner-CV full-minus-1pp rule and may fall back to 55/127.',
            'Five runs mean five random seeds, not five independent cohorts.',
            '256 reuses identical inner subset scores. Timings are incremental, not cold-start speed comparisons.',
            'scores_imported counts cache entries copied; scores_reused counts imported keys actually requested. Unused imported entries are separate.',
            'Only 128 and 256 were run; no 512 or exhaustive pair search.']}).to_excel(writer,sheet_name='Doc_truoc',index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Font,PatternFill,Alignment
            for cell in ws[1]:
                cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='BF1932');cell.alignment=Alignment(wrap_text=True,vertical='center')
            ws.row_dimensions[1].height=34
            for col in ws.columns:
                name=str(col[0].value)
                ws.column_dimensions[col[0].column_letter].width=min(45,max(14,len(name)+2))
                percentage=name in ['accuracy','macro_precision','macro_recall','macro_f1','inner_accuracy','inner_macro_f1','frequency'] or name.startswith(('accuracy_','macro_precision_','macro_recall_','macro_f1_','precision_','recall_','f1_'))
                for cell in col[1:]:
                    if isinstance(cell.value,(int,float)):
                        if percentage:cell.number_format='0.00%'
                        elif name.startswith('delta_'):cell.number_format='+0.000;-0.000;0.000'
    fig,axes=four_axes()
    for i,ds in enumerate(DATASETS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            for budget in BUDGETS:
                g=o[(o.dataset==ds)&(o.model==model)&(o.budget==budget)&(o.method=='greedy_pair')&o.k.apply(lambda v:isinstance(v,int) and v<=20)]
                z=g.groupby('k').accuracy.agg(['mean','std'])
                xx=z.index.to_numpy(dtype=float)
                mean=z['mean'].to_numpy(dtype=float)*100
                sd=z['std'].to_numpy(dtype=float)*100
                ax.plot(xx,mean,label=f'Shortlist {budget}',color=COLORS[budget],lw=2)
                ax.fill_between(xx,mean-sd,mean+sd,alpha=.08,color=COLORS[budget])
            full=o[(o.dataset==ds)&(o.model==model)&(o.budget==128)&(o.method=='greedy_pair')&o.k.apply(lambda v:isinstance(v,int) and v>20)].accuracy.mean()
            ax.axhline(full*100,color='#555555',ls='--',label='Full panel')
            ax.set(xlabel='Assayed SNPs (K)',ylabel='OOF accuracy (%)',xticks=[2,6,10,14,18,20]);ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    savefig(fig,'accuracy_by_K')
    fig,axes=four_axes()
    for i,ds in enumerate(DATASETS):
        for j,model in enumerate(MODELS):
            q=joined[(joined.dataset==ds)&(joined.model==model)].set_index('seed').loc[SEEDS]
            ax=axes[i,j]
            ax.bar(range(5),q.delta_accuracy_pp,color=[COLORS[256] if v>=0 else COLORS[128] for v in q.delta_accuracy_pp])
            ax.axhline(0,color='#555555',lw=1);ax.axhline(.5,color='#999999',ls=':',label='0.5 pp threshold')
            ax.set(xticks=range(5),xticklabels=[str(s) for s in SEEDS],ylabel='256 minus 128 accuracy (pp)',xlabel='Seed');ax.grid(axis='y',alpha=.15)
    savefig(fig,'paired_seed_gains')
    fig,axes=four_axes()
    for i,ds in enumerate(DATASETS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j];g=summary[(summary.dataset==ds)&(summary.model==model)].set_index('budget')
            xx=np.arange(4)
            for offset,budget in [(-.18,128),(.18,256)]:
                values=[100*g.loc[budget,f'{v}_mean'] for v in names]
                err=[100*g.loc[budget,f'{v}_std'] for v in names]
                ax.bar(xx+offset,values,.34,yerr=err,capsize=3,label=str(budget),color=COLORS[budget])
            ax.set(xticks=xx,xticklabels=['Accuracy','Precision','Recall','F1'],ylabel='OOF macro metrics (%)',ylim=(75,100));ax.grid(axis='y',alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    savefig(fig,'classification_metrics')
    fig,axes=four_axes()
    for i,ds in enumerate(DATASETS):
        for j,model in enumerate(MODELS):
            ax=axes[i,j]
            q=freq[(freq.dataset==ds)&(freq.model==model)&(freq.k==10)]
            top=q[q.budget==256].nlargest(8,'frequency').rsid.tolist()
            for offset,budget in [(-.18,128),(.18,256)]:
                values=q[q.budget==budget].set_index('rsid').frequency.reindex(top,fill_value=0)
                ax.barh(np.arange(len(top))+offset,values*100,.34,color=COLORS[budget],label=str(budget))
            ax.set(yticks=range(len(top)),yticklabels=top,xlim=(0,105),xlabel='Selection frequency at K=10 (%)');ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    savefig(fig,'SNP_stability')
    # Cost counts are true new inner-score tasks; each task fits three models.
    cold=cost.assign(new_fits=3*cost.scores_new).groupby(['dataset','model','budget']).new_fits.sum().reset_index()
    cold.to_csv(OUT/'new_inner_fit_counts.csv',index=False)
    artifact_outputs={p.name:core.digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['verification.json']}
    core.atomic(OUT/'verification.json',dict(status='passed',completed_outer_runs=200,
        historical_baseline_runs=60,new_outer_runs=140,seeds=SEEDS,budgets=BUDGETS,
        engine_sha256=ENGINE_SHA,split_coverage='2504 unique OOF samples per seed/method/K',
        metrics='accuracy, macro P/R/F1 recomputed from outer predictions',
        unchanged_baseline_predictions='exact equality between budgets',
        candidate_argmax='reconstructed for every pair and single step',
        artifact_hashes=core.digest(OUT/'artifact_hashes.json'),output_sha256=artifact_outputs,
        warning='Repeated folds and seeds share people. SD and Jaccard distributions are descriptive; no IID CI or p-values.'))
    print(decisions.to_string(index=False),flush=True)


def load_audited_tables():
    """Resume plotting after a completed audit, rechecking all raw file hashes.

    artifact_hashes.json and base tables are written only after all 200 audit
    loops, prediction checks, and candidate reconstructions have succeeded.
    """
    hashes=json.loads((OUT/'artifact_hashes.json').read_text())
    expected={str((ROOT/'results/week4/raw'/f'budget{b}'/f'{ds}_{model}_s{seed}_f{fold}').relative_to(ROOT))
              for b in BUDGETS for ds in DATASETS for model in MODELS for seed in SEEDS for fold in range(5)}
    assert set(hashes)==expected and len(hashes)==200
    for folder,files in hashes.items():
        for name,h in files.items():assert core.digest(ROOT/folder/name)==h,(folder,name)
    m=pd.read_csv(OUT/'metrics_by_fold.csv')
    o=pd.read_csv(OUT/'metrics_oof_by_seed.csv')
    panels=pd.DataFrame(json.loads((OUT/'panels.json').read_text()))
    cost=pd.read_csv(OUT/'compute_cost.csv')
    assert len(m)==len(panels)==8800 and len(o)==1920 and len(cost)==200
    core.atomic(OUT/'audit_resume.json',dict(raw_fold_artifacts_rechecked=200,raw_file_hashes_rechecked=sum(map(len,hashes.values())),
        source='Base tables saved after completed raw audit; resume only analysis/export following plot dtype fix',
        base_table_sha256={n:core.digest(OUT/n) for n in ['metrics_by_fold.csv','metrics_oof_by_seed.csv','metrics_by_class_oof.csv','compute_cost.csv','panels.json','artifact_hashes.json']}))
    return m,o,panels,cost


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--from-audited-tables',action='store_true');args=parser.parse_args()
    m,o,panels,cost=load_audited_tables() if args.from_audited_tables else audit(ROOT/'results/week4/raw')
    analyze(m,o,panels,cost)

if __name__=='__main__':main()
