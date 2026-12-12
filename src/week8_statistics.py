"""Paired threshold and incremental-pair statistics from saved predictions only."""
from pathlib import Path
import json, hashlib
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/week8'; FIG=ROOT/'figures/week8'
LABELS=['AFR','AMR','EAS','EUR','SAS']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def save(frame,name):
    frame.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    baseline=pd.read_csv(ROOT/'results/week6/analysis/selected_panels_by_fold.csv')
    final=pd.read_csv(ROOT/'results/week7/analysis/selected_panels_by_fold.csv')
    keys=['dataset','variant','seed','outer_fold']
    matched=baseline.merge(final,on=keys,suffixes=('_1pp','_05pp'),validate='one_to_one')
    assert len(matched)==100
    folds=[];steps=[];snps=[];changes=[];provenance={}
    compact=OUT/'inputs'
    packed=None
    if (compact/'manifest.json').exists():
        hashes=json.loads((compact/'manifest.json').read_text())
        for name,digest in hashes.items():assert sha(compact/name)==digest,name
        packed=json.loads((compact/'selection_paths.json').read_text())
        path_groups={k:g for k,g in pd.read_csv(compact/'path_predictions.csv.gz').groupby(['dataset','seed','outer_fold'])}
        base_groups={k:g for k,g in pd.read_csv(compact/'baseline_predictions.csv.gz').groupby(['dataset','seed','outer_fold'])}
        provenance={str((compact/n).relative_to(ROOT)):h for n,h in hashes.items()}
    for (ds,seed,fold),rows in matched.groupby(['dataset','seed','outer_fold']):
        folder=ROOT/f'results/week7/raw/{ds}_s{seed}_f{fold}'
        parent=ROOT/f'results/week6/raw/{folder.name}'
        if packed is not None:
            predictions=path_groups[(ds,seed,fold)];parentpred=base_groups[(ds,seed,fold)]
        else:
            predictions=pd.read_csv(folder/'predictions.csv')
            parentpred=pd.read_csv(parent/'predictions.csv')
            done=json.loads((folder/'complete.json').read_text())
            assert sha(folder/'predictions.csv')==done['predictions_sha256']
            provenance[str((folder/'predictions.csv').relative_to(ROOT))]=done['predictions_sha256']
        for row in rows.itertuples():
            ctx=dict(dataset=ds,variant=row.variant,seed=int(seed),outer_fold=int(fold))
            a=set(row.rsids_1pp.split(';'));b=set(row.rsids_05pp.split(';'))
            assert a<=b and len(b-a)==row.k_05pp-row.k_1pp
            if packed is not None:
                trace=packed[folder.name]['traces'][row.variant];frozen=packed[folder.name]['frozen'][row.variant]
            else:
                trace=json.loads((folder/f'{row.variant}_trace.json').read_text())
                frozen=json.loads((folder/f'{row.variant}_frozen_selection.json').read_text())
            names=frozen['feature_names']
            base=predictions[(predictions.variant==row.variant)&(predictions.k==row.k_1pp)].set_index('sample').sort_index()
            original=parentpred[(parentpred.variant==row.variant)&parentpred.selected].set_index('sample').sort_index()
            last=predictions[(predictions.variant==row.variant)&predictions.selected].set_index('sample').sort_index()
            assert base.index.equals(original.index) and base.index.equals(last.index)
            assert np.array_equal(base.predicted,original.predicted) and np.array_equal(base.true,last.true)
            y=base.true.to_numpy();prev=base.predicted.to_numpy();end=last.predicted.to_numpy()
            fix=int(((prev!=y)&(end==y)).sum());broken=int(((prev==y)&(end!=y)).sum())
            n=len(y);net=fix-broken
            assert abs(net/n-(row.accuracy_05pp-row.accuracy_1pp))<1e-12
            folds.append(dict(**ctx,k_1pp=row.k_1pp,k_05pp=row.k_05pp,n_added=len(b-a),added_rsids=';'.join(sorted(b-a)),n_test=n,
                corrected=fix,broken=broken,net_correct=net,accuracy_gain_pp=100*net/n,
                f1_gain_pp=100*(f1_score(y,end,average='macro')-f1_score(y,prev,average='macro'))))
            for sample,truth,p1,p05 in zip(base.index,y,prev,end):
                changes.append(dict(**ctx,sample=sample,true=int(truth),ancestry=LABELS[int(truth)],pred_1pp=int(p1),pred_05pp=int(p05),
                    corrected=int(p1!=truth and p05==truth),broken=int(p1==truth and p05!=truth)))
            previous_k=row.k_1pp;previous_inner=row.selected_inner_accuracy if hasattr(row,'selected_inner_accuracy') else np.nan
            path_net=0
            for t in trace:
                if t['k']<=row.k_1pp:previous_inner=t['metric']['accuracy'];continue
                if t['k']>row.k_05pp:break
                added=sorted(names[j] for j in t['added'])
                q=predictions[(predictions.variant==row.variant)&(predictions.k==t['k'])].set_index('sample').sort_index()
                assert q.index.equals(base.index)
                current=q.predicted.to_numpy()
                sf=int(((prev!=y)&(current==y)).sum());sb=int(((prev==y)&(current!=y)).sum())
                step=dict(**ctx,k_before=previous_k,k_after=t['k'],added_pair=';'.join(added),n_test=n,corrected=sf,broken=sb,
                    net_correct=sf-sb,outer_gain_pp=100*(sf-sb)/n,inner_gain_pp=100*(t['metric']['accuracy']-previous_inner))
                steps.append(step)
                for rsid in added:
                    snps.append(dict(**ctx,rsid=rsid,added_pair=step['added_pair'],k_before=previous_k,k_after=t['k'],
                        step_net_correct=sf-sb,step_outer_gain_pp=step['outer_gain_pp']))
                path_net+=sf-sb;prev=current;previous_k=t['k'];previous_inner=t['metric']['accuracy']
            assert path_net==net and previous_k==row.k_05pp
    folds=pd.DataFrame(folds);steps=pd.DataFrame(steps);snps=pd.DataFrame(snps);changes=pd.DataFrame(changes)
    save(folds,'matched_panels');save(steps,'incremental_pair_steps');save(snps,'added_snps_by_fold');save(changes,'paired_prediction_changes')
    seed=folds.groupby(['dataset','variant','seed']).agg(n_test=('n_test','sum'),corrected=('corrected','sum'),broken=('broken','sum'),
        net_correct=('net_correct','sum'),n_added_mean=('n_added','mean')).reset_index()
    assert seed.n_test.eq(2504).all()
    seed['accuracy_gain_pp']=100*seed.net_correct/seed.n_test;save(seed,'gains_by_seed')
    summary=seed.groupby(['dataset','variant']).agg(corrected_total=('corrected','sum'),broken_total=('broken','sum'),
        net_correct_total=('net_correct','sum'),accuracy_gain_pp=('accuracy_gain_pp','mean'),accuracy_gain_std_pp=('accuracy_gain_pp','std'),
        added_mean=('n_added_mean','mean'),seeds_improved=('accuracy_gain_pp',lambda s:int((s>1e-10).sum()))).reset_index()
    extra=folds.groupby(['dataset','variant']).agg(panels_extended=('n_added',lambda s:int((s>0).sum())),panels_total=('n_added','size')).reset_index()
    summary=summary.merge(extra,on=['dataset','variant']);save(summary,'threshold_gain_summary')
    freq=snps.groupby(['dataset','variant','rsid']).agg(n_added_panels=('seed','size'),step_net_sum=('step_net_correct','sum'),
        step_gain_mean_pp=('step_outer_gain_pp','mean'),step_gain_positive=('step_net_correct',lambda s:int((s>0).sum())),
        partner_groups=('added_pair','nunique')).reset_index()
    freq['added_frequency_pct']=100*freq.n_added_panels/25
    freq=freq.sort_values(['dataset','variant','n_added_panels','rsid'],ascending=[True,True,False,True]);save(freq,'added_snp_frequency')
    pairs=steps.groupby(['dataset','variant','added_pair']).agg(n_steps=('seed','size'),net_correct_sum=('net_correct','sum'),
        corrected_sum=('corrected','sum'),broken_sum=('broken','sum'),outer_gain_mean_pp=('outer_gain_pp','mean')).reset_index()
    pairs['contribution_to_mean_oof_pp']=100*pairs.net_correct_sum/(5*2504)
    pairs=pairs.sort_values(['dataset','variant','net_correct_sum'],ascending=[True,True,False]);save(pairs,'pair_contributions')
    np.testing.assert_allclose(pairs.groupby(['dataset','variant']).contribution_to_mean_oof_pp.sum().sort_index(),
        summary.set_index(['dataset','variant']).accuracy_gain_pp.sort_index(),atol=1e-12)
    # Each row describes the observed steps containing a marker. The two
    # markers in a pair share that observation; their row totals overlap.
    context=snps.merge(steps[['dataset','variant','seed','outer_fold','k_after','corrected','broken']],
        on=['dataset','variant','seed','outer_fold','k_after'],validate='many_to_one')
    ranked=context.groupby(['dataset','variant','rsid']).agg(
        n_steps=('seed','size'),n_seeds=('seed','nunique'),
        positive_steps=('step_net_correct',lambda q:int((q>0).sum())),
        zero_steps=('step_net_correct',lambda q:int((q==0).sum())),
        negative_steps=('step_net_correct',lambda q:int((q<0).sum())),
        corrected_in_steps=('corrected','sum'),broken_in_steps=('broken','sum'),
        net_correct_in_steps=('step_net_correct','sum'),partner_groups=('added_pair','nunique')).reset_index()
    ranked=ranked.merge(summary[['dataset','variant','net_correct_total']],on=['dataset','variant'],validate='many_to_one')
    ranked['associated_oof_gain_pp']=100*ranked.net_correct_in_steps/(5*2504)
    ranked['share_of_total_net_pct']=100*ranked.net_correct_in_steps/ranked.net_correct_total
    ranked=ranked.sort_values(['dataset','variant','net_correct_in_steps','positive_steps','rsid'],ascending=[True,True,False,False,True])
    ranked['rank']=ranked.groupby(['dataset','variant']).cumcount()+1
    assert (ranked.groupby(['dataset','variant']).net_correct_in_steps.sum()==2*summary.set_index(['dataset','variant']).net_correct_total).all()
    save(ranked,'snp_gain_ranking')
    groups=[]
    for ds,markers in [('kidd',['rs12913832']),('seldin',['rs4984913','rs12130799','rs12544346'])]:
        q=steps[(steps.dataset==ds)&(steps.variant=='new')]
        q=q[q.added_pair.map(lambda pair:bool(set(pair.split(';'))&set(markers)))]
        total=int(summary[(summary.dataset==ds)&(summary.variant=='new')].net_correct_total.iloc[0])
        groups.append(dict(dataset=ds,variant='new',rsids=';'.join(markers),n_distinct_steps=len(q),
            corrected_in_steps=int(q.corrected.sum()),broken_in_steps=int(q.broken.sum()),
            net_correct_in_steps=int(q.net_correct.sum()),associated_oof_gain_pp=100*q.net_correct.sum()/(5*2504),
            share_of_total_net_pct=100*q.net_correct.sum()/total))
    save(pd.DataFrame(groups),'highlighted_snp_groups')
    cls=changes.groupby(['dataset','variant','ancestry']).agg(n=('sample','size'),corrected=('corrected','sum'),broken=('broken','sum')).reset_index()
    cls['net_correct']=cls.corrected-cls.broken;cls['recall_gain_pp']=100*cls.net_correct/cls.n;save(cls,'class_prediction_changes')
    ref=pd.read_csv(ROOT/'results/week7/analysis/paired_differences_summary.csv')
    for r in summary.itertuples():
        expected=ref[(ref.dataset==r.dataset)&(ref.comparison==r.variant+'_0.5_minus_1')].iloc[0]
        assert abs(r.accuracy_gain_pp-expected.accuracy_delta_pp_mean)<1e-10
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.1))
    for ax,ds,name in zip(axes,['kidd','seldin'],['Kidd-55','Seldin-127']):
        q=ranked[(ranked.dataset==ds)&(ranked.variant=='new')].head(8).iloc[::-1]
        bars=ax.barh(q.rsid,q.net_correct_in_steps,color='#157F91')
        for bar,r in zip(bars,q.itertuples()):
            ax.text(r.net_correct_in_steps+.25,bar.get_y()+bar.get_height()/2,
                f'+{r.net_correct_in_steps} · {r.positive_steps}/{r.n_steps} bước tăng',va='center',fontsize=9)
        ax.set(title=name,xlabel='Số lượt đúng tăng ròng ở các bước chứa SNP')
        ax.set_xlim(0,q.net_correct_in_steps.max()*1.65);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.text(.5,.015,'Mỗi bước gồm hai SNP và fit lại classifier; số liệu giữa các SNP cùng cặp có phần giao nhau.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(FIG/'snp_gain_ranking.png',dpi=180);plt.close(fig)
    for v in ['new','old']:
        fig,axes=plt.subplots(1,2,figsize=(12.8,4.8))
        for ax,ds,name in zip(axes,['kidd','seldin'],['Kidd-55','Seldin-127']):
            q=freq[(freq.dataset==ds)&(freq.variant==v)].head(10).iloc[::-1]
            ax.barh(q.rsid,q.n_added_panels,color='#157F91');ax.set(title=name,xlabel='Số panel có bổ sung SNP (trên 25 panel)',xlim=(0,26),xticks=range(0,26,5))
            for i,n in enumerate(q.n_added_panels):ax.text(n+.25,i,str(n),va='center')
            ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        fig.tight_layout();fig.savefig(FIG/f'added_snp_frequency_{v}.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.7))
    for ax,ds,name in zip(axes,['kidd','seldin'],['Kidd-55','Seldin-127']):
        q=pairs[(pairs.dataset==ds)&(pairs.variant=='new')].head(8).iloc[::-1]
        ax.barh(q.added_pair.str.replace(';',' + '),q.contribution_to_mean_oof_pp,color='#157F91')
        ax.set(title=name,xlabel='Đóng góp của bước thêm cặp vào Δ accuracy OOF (pp)')
        for i,g in enumerate(q.contribution_to_mean_oof_pp):ax.text(g+.001,i,f'{g:+.3f}',va='center',fontsize=9)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.margins(x=.25)
    fig.tight_layout();fig.savefig(FIG/'pair_gain_decomposition.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.2))
    for ax,ds,name in zip(axes,['kidd','seldin'],['Kidd-55','Seldin-127']):
        q=cls[(cls.dataset==ds)&(cls.variant=='new')].set_index('ancestry').loc[LABELS]
        ax.bar(LABELS,q.recall_gain_pp,color=['#B61B36' if x<0 else '#157F91' for x in q.recall_gain_pp]);ax.axhline(0,color='#555',lw=.7)
        ax.set(title=name,ylabel='Thay đổi recall khi hạ ngưỡng (pp)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(FIG/'class_recall_gain.png',dpi=180);plt.close(fig)
    verification=dict(status='passed',matched_panels=len(folds),incremental_steps=len(steps),prediction_pairs=len(changes),
        added_snp_events=len(snps),model_fits=0,all_panels_nested=True,all_steps_telescope=True,
        independent_subjects=2504,repeated_oof_per_dataset_variant=12520,
        interpretation='Paired descriptive analysis; pair-step contributions depend on path and refit; per-SNP frequencies are not isolated causal effects',
        source_predictions=provenance)
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    print(summary.to_string(index=False));print(freq[freq.variant=='new'].groupby('dataset').head(8).to_string(index=False));print(pairs[pairs.variant=='new'].groupby('dataset').head(6).to_string(index=False))

if __name__=='__main__':main()
