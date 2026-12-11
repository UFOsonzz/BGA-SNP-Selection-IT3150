"""Descriptive paired comparisons from audited OOF predictions; no model fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             f1_score, matthews_corrcoef, cohen_kappa_score)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from week3_cv import atomic, digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/week7/analysis'
FIG = ROOT/'figures/week7'
DS = {'kidd': 'Kidd-55', 'seldin': 'Seldin-127'}
METRICS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
           'weighted_f1', 'mcc', 'kappa', 'k_mean']


def save(frame, name):
    frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def main():
    check = json.loads((OUT/'verification.json').read_text())
    assert check['status'] == 'passed' and check['paired_outer_folds'] == 50
    p = pd.read_csv(OUT/'selected_oof_predictions.csv')
    old = pd.read_csv(ROOT/'results/week6/revision/metrics_extended_by_seed.csv')
    rows, classes = [], []
    for (ds, v, seed), q in p.groupby(['dataset', 'variant', 'seed']):
        assert len(q) == q['sample'].nunique() == 2504
        pr, re, f1, _ = precision_recall_fscore_support(q.true, q.predicted,
                                                       average='macro', zero_division=0)
        rows.append(dict(dataset=ds, variant=v, seed=seed,
            accuracy=accuracy_score(q.true, q.predicted), macro_precision=pr,
            macro_recall=re, macro_f1=f1,
            weighted_f1=f1_score(q.true, q.predicted, average='weighted'),
            mcc=matthews_corrcoef(q.true, q.predicted),
            kappa=cohen_kappa_score(q.true, q.predicted),
            k_mean=q.groupby('outer_fold').k.first().mean()))
        cpr, cre, cf1, support = precision_recall_fscore_support(q.true, q.predicted,
            labels=range(5), zero_division=0)
        for n, label in enumerate(['AFR', 'AMR', 'EAS', 'EUR', 'SAS']):
            classes.append(dict(dataset=ds, variant=v, seed=seed, ancestry=label,
                precision=cpr[n], recall=cre[n], f1=cf1[n], support=support[n]))
    rows = pd.DataFrame(rows)
    full = old[old.variant.isin(['xgboost_full', 'tabpfn_full'])]
    combined = pd.concat([rows, full[rows.columns]], ignore_index=True)
    assert len(combined) == 40
    save(combined, 'delta005_extended_by_seed')
    summary = combined.groupby(['dataset', 'variant']).agg(
        **{m+'_'+s: (m, s) for m in METRICS for s in ['mean', 'std']}).reset_index()
    save(summary, 'delta005_extended_summary')
    save(pd.DataFrame(classes), 'delta005_class_metrics_by_seed')
    save(pd.DataFrame(classes).groupby(['dataset', 'variant', 'ancestry']).agg(
        **{m+'_'+s: (m, s) for m in ['precision', 'recall', 'f1'] for s in ['mean', 'std']}
        ).reset_index(), 'delta005_class_summary')
    threshold_input=OUT/'reported_threshold_metrics_oof_by_seed.csv'
    if not threshold_input.exists():threshold_input=OUT/'threshold_metrics_oof_by_seed.csv'
    thresholds=pd.read_csv(threshold_input)
    thresholds=thresholds[thresholds.margin_pp.isin([.5,1.])].copy()
    paired = []
    for ds in DS:
        for label, va, ma, vb, mb in [
            ('old_0.5_minus_1', 'old', .5, 'old', 1.),
            ('new_0.5_minus_1', 'new', .5, 'new', 1.),
            ('new_minus_old_0.5', 'new', .5, 'old', .5)]:
            a = thresholds[(thresholds.dataset == ds)&(thresholds.variant == va)&
                           (thresholds.margin_pp == ma)].set_index('seed')
            b = thresholds[(thresholds.dataset == ds)&(thresholds.variant == vb)&
                           (thresholds.margin_pp == mb)].set_index('seed')
            assert set(a.index) == set(b.index) and len(a) == 5
            for seed in a.index:
                paired.append(dict(dataset=ds, comparison=label, seed=seed,
                    accuracy_delta_pp=100*(a.loc[seed, 'accuracy']-b.loc[seed, 'accuracy']),
                    macro_f1_delta_pp=100*(a.loc[seed, 'macro_f1']-b.loc[seed, 'macro_f1']),
                    k_delta=a.loc[seed, 'k_mean']-b.loc[seed, 'k_mean']))
    paired = pd.DataFrame(paired)
    save(paired, 'paired_differences_by_seed')
    ps = paired.groupby(['dataset', 'comparison']).agg(
        accuracy_delta_pp_mean=('accuracy_delta_pp', 'mean'),
        accuracy_delta_pp_std=('accuracy_delta_pp', 'std'),
        macro_f1_delta_pp_mean=('macro_f1_delta_pp', 'mean'),
        k_delta_mean=('k_delta', 'mean'),
        accuracy_wins=('accuracy_delta_pp', lambda a: int((a > 1e-10).sum())),
        accuracy_ties=('accuracy_delta_pp', lambda a: int((a.abs() <= 1e-10).sum())),
        f1_wins=('macro_f1_delta_pp', lambda a: int((a > 1e-10).sum()))).reset_index()
    save(ps, 'paired_differences_summary')
    panels = pd.read_csv(OUT/'selected_panels_by_fold.csv')
    parent = pd.read_csv(ROOT/'results/week6/analysis/selected_panels_by_fold.csv')
    fs = []
    for (ds, v), q in panels.groupby(['dataset', 'variant']):
        full_acc = summary[(summary.dataset == ds)&(summary.variant == 'xgboost_full')].iloc[0].accuracy_mean
        full_tab = summary[(summary.dataset == ds)&(summary.variant == 'tabpfn_full')].iloc[0].accuracy_mean
        acc = summary[(summary.dataset == ds)&(summary.variant == v)].iloc[0].accuracy_mean
        original = parent[(parent.dataset == ds)&(parent.variant == v)][['seed', 'outer_fold', 'k']]
        matched = q.merge(original, on=['seed', 'outer_fold'], suffixes=('', '_1pp'), validate='one_to_one')
        assert len(matched) == 25 and (matched.k >= matched.k_1pp).all()
        fs.append(dict(dataset=ds, variant=v, k_mean=q.k.mean(), k_min=q.k.min(),
            k_max=q.k.max(), k_median=q.k.median(),
            removed_pct=100*(1-(q.k/q.full_k).mean()),
            inner_deficit_pp_max=q.inner_deficit_pp.max(),
            outer_xgb_deficit_pp=100*(full_acc-acc), outer_tabpfn_deficit_pp=100*(full_tab-acc)))
    save(pd.DataFrame(fs), 'delta005_panel_summary')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    reported=thresholds[thresholds.margin_pp.isin([.5,1.])].copy()
    save(reported,'reported_threshold_metrics_oof_by_seed')
    reported_summary=reported.groupby(['dataset','variant','margin_pp']).agg(
        n_seeds=('seed','size'),**{m+'_'+s:(m,s) for m in ['accuracy','macro_f1','k_mean']
                                 for s in ['mean','std']}).reset_index()
    reported_summary['complete_five_seeds']=reported_summary.n_seeds.eq(5)
    assert len(reported_summary)==8 and len(reported)==40
    save(reported_summary,'reported_threshold_summary')
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.6))
    for ax,ds in zip(axes,DS):
        for v,color in [('old','#B3243B'),('new','#087BA0')]:
            q=reported_summary[(reported_summary.dataset==ds)&(reported_summary.variant==v)].sort_values('margin_pp')
            ax.errorbar(q.margin_pp,q.accuracy_mean*100,yerr=q.accuracy_std*100,
                fmt='o-',color=color,label='Cũ' if v=='old' else 'Mới',capsize=3)
            for r in q.itertuples():
                ax.annotate(f'{r.accuracy_mean*100:.2f}%\nK={r.k_mean_mean:.2f}',
                    (r.margin_pp,r.accuracy_mean*100),xytext=(0,12 if v=='old' else -31),
                    textcoords='offset points',fontsize=9,ha='center',color=color)
        ax.set(title=DS[ds],xlabel='Ngưỡng dừng trên inner CV (pp)',ylabel='Accuracy OOF (%)',xticks=[.5,1.])
        ax.margins(x=.2,y=.25);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout()
    fig.savefig(FIG/'thresholds_experiments.png',dpi=200,bbox_inches='tight')
    fig.savefig(FIG/'thresholds_experiments.svg',bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    labels = ['Mới / 1 pp', 'Cũ / 0,5 pp', 'Mới / 0,5 pp', 'XGB full', 'TabPFN full']
    for ax, ds in zip(axes, DS):
        values, errors = [], []
        for v, margin in [('new', 1.), ('old', .5), ('new', .5)]:
            q = thresholds[(thresholds.dataset == ds)&(thresholds.variant == v)&(thresholds.margin_pp == margin)]
            values.append(q.accuracy.mean()*100); errors.append(q.accuracy.std()*100)
        for v in ['xgboost_full', 'tabpfn_full']:
            q = full[(full.dataset == ds)&(full.variant == v)]
            values.append(q.accuracy.mean()*100); errors.append(q.accuracy.std()*100)
        bars = ax.bar(range(5), values, yerr=errors, capsize=3,
                      color=['#A5CAD5', '#B3243B', '#087BA0', '#556270', '#6F8050'])
        ax.set_xticks(range(5), labels, rotation=22, ha='right', fontsize=9)
        ax.set(title=DS[ds], ylabel='Accuracy OOF (%)', ylim=(88 if ds=='seldin' else 92, 99))
        for bar, value, error in zip(bars, values, errors):
            ax.text(bar.get_x()+bar.get_width()/2, value+error+.15,
                    f'{value:.2f}', ha='center', fontsize=9)
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG/'threshold_full_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    atomic(OUT/'comparison_verification.json', dict(status='passed', seeds=5,
        extended_metric_rows=len(combined), paired_difference_rows=len(paired),
        input_predictions_sha256=digest(OUT/'selected_oof_predictions.csv'),
        note='OOF recomputation and descriptive paired comparisons; no additional fits'))
    print(summary.to_string(index=False), flush=True)
    print(ps.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
