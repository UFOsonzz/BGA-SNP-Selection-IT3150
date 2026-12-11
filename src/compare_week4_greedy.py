"""Compare audited pair-128/pair-256 with the unchanged greedy-single baseline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from week3_cv import atomic, digest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT/'results/week4/analysis'
OUT = ROOT/'results/week4/comparison'
FIG = ROOT/'figures/week4'
METRICS = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
KEYS = ['dataset', 'model', 'seed', 'k']


def main():
    audited = json.loads((ANALYSIS/'verification.json').read_text())
    assert audited['status'] == 'passed' and audited['completed_outer_runs'] == 200
    for name in ['metrics_oof_by_seed.csv', 'metrics_by_fold.csv']:
        assert digest(ANALYSIS/name) == audited['output_sha256'][name]
    oof = pd.read_csv(ANALYSIS/'metrics_oof_by_seed.csv')
    oof['k'] = pd.to_numeric(oof.k, errors='coerce')
    fixed = oof[oof.k.between(2, 20)].copy()
    single = fixed[fixed.method == 'greedy_single']
    baseline = single[single.budget == 128].drop(columns=['budget', 'method'])
    repeated = baseline.merge(single[single.budget == 256], on=KEYS,
                              suffixes=('_128', '_256'), validate='one_to_one')
    assert len(repeated) == 200
    for metric in METRICS:
        assert np.array_equal(repeated[metric+'_128'], repeated[metric+'_256'])
    pairs = fixed[fixed.method == 'greedy_pair']
    joined = pairs.merge(baseline, on=KEYS, suffixes=('_pair', '_single'),
                         validate='many_to_one')
    assert len(joined) == 400 and not joined[METRICS[0]+'_single'].isna().any()
    for metric in METRICS:
        joined['delta_'+metric+'_pp'] = 100*(joined[metric+'_pair']-joined[metric+'_single'])
    joined['accuracy_win'] = joined.delta_accuracy_pp > 1e-10
    joined['accuracy_tie'] = joined.delta_accuracy_pp.abs() <= 1e-10
    rows = []
    for (ds, model, budget), g in joined[joined.k == 20].groupby(['dataset', 'model', 'budget']):
        assert set(g.seed) == {42, 2024, 2026, 7, 12345}
        row = dict(dataset=ds, model=model, budget=int(budget), k=20, n_seeds=5,
                   accuracy_wins=int(g.accuracy_win.sum()), accuracy_ties=int(g.accuracy_tie.sum()))
        for metric in METRICS:
            for method in ['single', 'pair']:
                row[f'{metric}_{method}_mean'] = g[f'{metric}_{method}'].mean()
                row[f'{metric}_{method}_std'] = g[f'{metric}_{method}'].std(ddof=1)
            delta = g[f'delta_{metric}_pp']
            row[f'delta_{metric}_mean_pp'] = delta.mean()
            row[f'delta_{metric}_std_pp'] = delta.std(ddof=1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    methods = pd.concat([
        single[(single.budget == 128)&(single.k == 20)].assign(comparison_method='Greedy single'),
        pairs[pairs.k == 20].assign(comparison_method=lambda q:'Pair '+q.budget.astype(str)),
    ])
    method_summary = methods.groupby(['dataset', 'model', 'comparison_method'])[METRICS].agg(['mean', 'std'])
    method_summary.columns = ['_'.join(c) for c in method_summary.columns]
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    joined.to_csv(OUT/'pair_vs_single_by_seed.csv', index=False)
    summary.to_csv(OUT/'pair_vs_single_K20_summary.csv', index=False)
    method_summary.reset_index().to_csv(OUT/'method_metrics_K20.csv', index=False)

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.7), layout='constrained')
    for i, ds in enumerate(['kidd', 'seldin']):
        for j, model in enumerate(['xgboost', 'tabpfn']):
            ax = axes[i,j]
            ax.set_title(f'{"Kidd-55" if ds=="kidd" else "Seldin-127"} / {"XGBoost" if model=="xgboost" else "TabPFN"}')
            for label, method, budget, color, style in [
                ('Greedy single', 'greedy_single', 128, '#26866B', '--'),
                ('Pair 128', 'greedy_pair', 128, '#276A9C', '-'),
                ('Pair 256', 'greedy_pair', 256, '#BF1932', '-')]:
                q = fixed[(fixed.dataset==ds)&(fixed.model==model)&(fixed.method==method)&(fixed.budget==budget)]
                z = q.groupby('k').accuracy.agg(['mean','std'])
                x=z.index.to_numpy(dtype=float); mean=z['mean'].to_numpy(dtype=float)*100
                sd=z['std'].to_numpy(dtype=float)*100
                ax.plot(x, mean, label=label, color=color, linestyle=style, linewidth=2)
                ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.065)
            ax.set(xlabel='Assayed SNPs (K)',ylabel='OOF accuracy (%)',xticks=[2,6,10,14,18,20])
            ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.savefig(FIG/'accuracy_vs_single_by_K.png',dpi=190,facecolor='white')
    plt.close(fig)
    atomic(OUT/'verification.json',dict(
        status='passed', source_verification_sha256=digest(ANALYSIS/'verification.json'),
        source_sha256={n:digest(ANALYSIS/n) for n in ['metrics_oof_by_seed.csv','metrics_by_fold.csv']},
        baseline='Greedy-single OOF metrics exactly identical across budgets; included once',
        pairing='same dataset, classifier, seed and fixed K; 2504 OOF individuals per seed',
        rows=400, summary_rows=8,
        caveat='SD describes five seeds sharing people; no IID CI or significance claim; K20 fixed, not selected on outer test',
        output_sha256={p.name:digest(p) for p in OUT.glob('*.csv')},
        figure_sha256=digest(FIG/'accuracy_vs_single_by_K.png')))
    print(summary[['dataset','model','budget','delta_accuracy_mean_pp','delta_macro_f1_mean_pp','accuracy_wins']].to_string(index=False))


if __name__ == '__main__':
    main()
