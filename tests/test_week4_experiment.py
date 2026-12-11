import json
import gzip
from pathlib import Path
import sys
import unittest
import sqlite3
import tempfile
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import week3_cv as core
import week4_experiment as w

ROOT=Path(__file__).resolve().parents[1]

class Week4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture=tempfile.TemporaryDirectory()
        cls.baseline=Path(cls.fixture.name)
        with gzip.open(ROOT/'results/provenance/week03_records.jsonl.gz','rt') as stream:
            record=next(json.loads(line) for line in stream if json.loads(line)['run']=='kidd_xgboost_s42_f0')
        folder=cls.baseline/'kidd_xgboost_s42_f0';folder.mkdir()
        (folder/'config.json').write_text(json.dumps(record['files']['config.json']))
        # Synthetic cache entries exercise copying and provenance; no model fit.
        with sqlite3.connect(folder/'scores.sqlite') as db:
            db.execute('CREATE TABLE scores (key TEXT PRIMARY KEY,value TEXT)')
            db.executemany('INSERT INTO scores VALUES (?,?)',[(str(i),json.dumps({'accuracy':.8,'macro_f1':.7})) for i in range(110)])
    @classmethod
    def tearDownClass(cls):cls.fixture.cleanup()

    def test_extra_seeds_do_not_change_old_splits(self):
        meta=pd.read_csv(ROOT/'data/processed/samples.csv')
        old=core.make_manifest(meta,w.OLD_SEEDS)
        new=core.make_manifest(meta,w.SEEDS)
        self.assertEqual(old,new[:15])
        self.assertEqual(len(new),25)

    def test_cache_invariants_allow_budget_only(self):
        folder=self.baseline/'kidd_xgboost_s42_f0'
        a=json.loads((folder/'config.json').read_text())
        b=json.loads(json.dumps(a));b.update(pair_candidates=256,seeds=w.SEEDS)
        self.assertEqual(w.invariant_context(a),w.invariant_context(b))
        for key in ['split','xgboost','data_sha256','code_sha256']:
            c=json.loads(json.dumps(b));c[key]='changed'
            self.assertNotEqual(w.invariant_context(a),w.invariant_context(c))

    def test_frozen_engine_and_baseline_provenance(self):
        self.assertEqual(core.digest(ROOT/'src/week3_cv.py'),w.ENGINE_SHA)
        row=core.make_manifest(pd.read_csv(ROOT/'data/processed/samples.csv'),w.SEEDS)[0]
        w.validate_source(self.baseline/'kidd_xgboost_s42_f0',ROOT/'data/processed',row,'kidd','xgboost')

    def test_warm_cache_contains_inner_scores_only_and_leaves_source_unchanged(self):
        source=self.baseline/'kidd_xgboost_s42_f0'
        row=core.make_manifest(pd.read_csv(ROOT/'data/processed/samples.csv'),w.SEEDS)[0]
        before=core.digest(source/'scores.sqlite')
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'budget256'
            w.seed_scores(source,target,ROOT/'data/processed',row,'kidd','xgboost')
            self.assertEqual({p.name for p in target.iterdir()},{'scores.sqlite','cache_provenance.json'})
            with sqlite3.connect(source/'scores.sqlite') as a,sqlite3.connect(target/'scores.sqlite') as b:
                self.assertEqual(a.execute('SELECT key,value FROM scores ORDER BY key').fetchall(),b.execute('SELECT key,value FROM scores ORDER BY key').fetchall())
            provenance=json.loads((target/'cache_provenance.json').read_text())
            self.assertGreater(provenance['imported_score_count'],100)
            self.assertEqual(provenance['source_database_sha256'],before)
        self.assertEqual(core.digest(source/'scores.sqlite'),before)

if __name__=='__main__':unittest.main()
