"""Paired shortlist ablation, using the immutable Week-3 scoring engine.

Only 128 and 256 are authorized. Scores may be shared across these budgets
because a score is a function of split, classifier and subset, not search path.
No old test prediction is used to initialize the 256 search.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import shutil
import sqlite3
import time
import week3_cv as core

SEEDS = [42, 2024, 2026, 7, 12345]
OLD_SEEDS = [42, 2024, 2026]
ENGINE_SHA = 'bda3014626f78569cebb49bc524185d1c5869c3728a51e7d581f007b515d7168'


def invariant_context(config):
    """Fields that determine every cached inner-CV score, including QC."""
    keys = ['protocol', 'dataset', 'model', 'seed', 'outer_fold', 'outer_folds',
            'inner_folds', 'max_k', 'margin', 'xgboost', 'xgboost_device',
            'tabpfn', 'test_rule', 'qc_rule', 'data_sha256', 'code_sha256', 'split']
    return {key: config[key] for key in keys}


def validate_source(folder, data, row, dataset, kind):
    c = json.loads((folder/'config.json').read_text())
    assert c['dataset'] == dataset and c['model'] == kind
    assert c['split'] == row
    assert c['code_sha256'] == ENGINE_SHA == core.digest(core.__file__)
    assert c['outer_folds'] == 5 and c['inner_folds'] == 3
    assert c['max_k'] == 20 and c['margin'] == .01
    assert c['xgboost'] == core.XGB_PARAMS and c['xgboost_device'] == 'cpu'
    assert c['tabpfn'] == dict(version='2.0.9', n_estimators=1, fit_mode='low_memory', context='all training rows')
    for name, sha in c['data_sha256'].items():
        assert core.digest(data/name) == sha
    if (folder/'complete.json').exists():
        done = json.loads((folder/'complete.json').read_text())
        for name, field in [('frozen_selection.json','frozen_sha256'), ('predictions.csv','predictions_sha256'), ('metrics.csv','metrics_sha256')]:
            assert core.digest(folder/name) == done[field]
    return c


def seed_scores(source, target, data, row, dataset, kind):
    c = validate_source(source, data, row, dataset, kind)
    assert c['pair_candidates'] == 128
    target.mkdir(parents=True, exist_ok=True)
    database = target/'scores.sqlite'
    if database.exists():
        return
    with sqlite3.connect(f'file:{source / "scores.sqlite"}?mode=ro', uri=True) as src:
        with sqlite3.connect(database) as dst:
            src.backup(dst)
            n = dst.execute('SELECT COUNT(*) FROM scores').fetchone()[0]
    core.atomic(target/'cache_provenance.json', dict(
        source_config=c, source_database_sha256=core.digest(source/'scores.sqlite'),
        imported_score_count=n, target_budget=256,
        rule='Only inner CV scores; identical scorer/data/model/seed/split/QC. No outer predictions imported.',
        imported_unix=time.time()))


def run(args):
    import pandas as pd
    assert core.digest(core.__file__) == ENGINE_SHA
    meta = pd.read_csv(args.data/'samples.csv')
    manifest = core.make_manifest(meta, SEEDS, 5, 3)
    args.output.mkdir(parents=True, exist_ok=True)
    core.atomic(args.output/'split_manifest.json', dict(seeds=SEEDS, folds=manifest, sample_ids=meta['sample'].tolist()))
    protocol = dict(protocol='week4-paired-shortlist-128-256-v1', seeds=SEEDS,
        budgets=[128,256], outer_folds=5, inner_folds=3, max_k=20, margin=.01,
        primary_comparison='OOF per seed at fixed K=20; report accuracy, macro precision/recall/F1',
        stability='Fixed K=10 and K=20; 25 outer panels per dataset/model/budget',
        next_doubling_rule='Exploratory: mean paired OOF accuracy gain >=0.5 pp, positive in >=4/5 seeds, mean macro F1 not lower; no 512 execution authorized',
        old_seeds_imported=OLD_SEEDS, engine_sha256=ENGINE_SHA)
    core.atomic(args.output/'protocol.json', protocol)
    started = time.time()
    deadline = started + args.hours*3600
    try:
        # Complete missing baseline seeds first, then use their scores in 256.
        for budget in [128,256]:
            for row in manifest:
                name = f'{args.dataset}_{args.model}_s{row["seed"]}_f{row["outer_fold"]}'
                dest = args.output/f'budget{budget}'/name
                if budget == 128 and row['seed'] in OLD_SEEDS:
                    source = args.baseline/name
                    c = validate_source(source, args.data, row, args.dataset, args.model)
                    assert c['pair_candidates'] == 128 and (source/'complete.json').exists()
                    if not (dest/'complete.json').exists():
                        shutil.copytree(source, dest, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('*.lock','*.tmp'))
                        core.atomic(dest/'import_provenance.json', dict(source=str(source),
                            source_complete_sha256=core.digest(source/'complete.json'),
                            rule='Unmodified completed Week-3 baseline; seed-list metadata differs, per-seed split is identical'))
                    print(f'IMPORTED budget128 {name}', flush=True)
                    continue
                if budget == 256:
                    seed_scores(args.output/'budget128'/name, dest, args.data, row, args.dataset, args.model)
                a = SimpleNamespace(data=args.data, output=args.output/f'budget{budget}',
                    outer_folds=5, inner_folds=3, max_k=20, margin=.01, seeds=SEEDS,
                    pair_candidates=budget, xgb_device='cpu', gpu_devices=['cuda:0','cuda:1'],
                    weights=args.weights, workers=4, deadline=deadline)
                print(f'BEGIN budget{budget} {name}', flush=True)
                core.run_fold(a, row, args.dataset, args.model)
                if budget == 256:
                    c = json.loads((dest/'config.json').read_text())
                    provenance = json.loads((dest/'cache_provenance.json').read_text())
                    assert invariant_context(c) == invariant_context(provenance['source_config'])
                print(f'DONE budget{budget} {name}', flush=True)
    except core.BudgetReached:
        print('SESSION CHECKPOINTED: resume identical source and config', flush=True)
        return 75
    core.atomic(args.output/'experiment_complete.json', dict(status='completed', elapsed_seconds=time.time()-started,
        completed_fold_artifacts=50, imported_old_fold_artifacts=15, newly_computed_fold_artifacts=35))
    return 0


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--dataset',choices=['kidd','seldin'],required=True)
    p.add_argument('--model',choices=['xgboost','tabpfn'],required=True)
    p.add_argument('--hours',type=float,default=10.5)
    return run(p.parse_args())


if __name__=='__main__':
    raise SystemExit(main())
