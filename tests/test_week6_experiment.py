"""Behavioral checks for AF coverage, original ranking, and train-only inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import itertools
import tempfile
import numpy as np
import week3_cv as core
import week6_experiment as w


class Week6Tests(unittest.TestCase):
    def folds(self):
        rng=np.random.default_rng(42)
        x=rng.integers(0,3,(90,55)).astype(float)
        y=np.tile(np.arange(5),18)
        f=dict(train_x=x,train=np.arange(90))
        f['pair_joint'],f['redundancy']=core.pair_screen(x,y)
        w.add_statistics([f],y)
        return f

    def test_original_shortlist_is_identical(self):
        f=self.folds();moves=list(itertools.combinations(range(55),2))
        for selected in [[],[0,2,4]]:
            ms=[p for p in moves if not set(p)&set(selected)]
            self.assertEqual(w.shortlist(ms,selected,[f],'old'),core.shortlist_moves(ms,selected,[f],1024))

    def test_AF_complementarity_matches_direct_coverage(self):
        f=self.folds();selected=[0,1,2];moves=[(3,4),(5,6),(7,8)]
        c=w.components(moves,selected,f)
        D=lambda ids:f['af_distance'][ids].max(axis=0).mean() if ids else 0.
        for i,(a,b) in enumerate(moves):
            expected=D(selected+[a,b])-max(D(selected+[a]),D(selected+[b]))
            self.assertAlmostEqual(c['C_AF'][i],expected,places=14)
            self.assertGreaterEqual(c['C_AF'][i],0)

    def test_AF_invariant_to_allele_flip(self):
        f=self.folds();y=np.tile(np.arange(5),18)
        changed=dict(train_x=2-f['train_x'],train=f['train'])
        w.add_statistics([changed],y)
        np.testing.assert_allclose(f['af_distance'],changed['af_distance'],atol=1e-15)

    def test_new_shortlist_size_ties_and_small_remainder(self):
        f=self.folds();moves=list(itertools.combinations(range(55),2))
        result=w.shortlist(moves,[],[f],'new')
        self.assertEqual(len(result),1024);self.assertEqual(result,sorted(result))
        self.assertEqual(w.shortlist(moves[:10],[],[f],'new'),moves[:10])
        np.testing.assert_array_equal(w.minmax(np.ones(10)),np.zeros(10))

    def test_train_statistics_ignore_validation_and_test_rows(self):
        rng=np.random.default_rng(7);x=rng.integers(0,3,(100,6)).astype(float)
        y=np.tile(np.arange(5),20);tr=np.arange(60)
        f=dict(train=tr,train_x=x[tr].copy());w.add_statistics([f],y)
        x[60:]=0;y[60:]=4
        g=dict(train=tr,train_x=x[tr].copy());w.add_statistics([g],y)
        np.testing.assert_array_equal(f['single_mi'],g['single_mi'])
        np.testing.assert_array_equal(f['af_distance'],g['af_distance'])

    def test_adaptive_search_can_pass_K20_and_resume_without_reselection(self):
        f=self.folds()
        with tempfile.TemporaryDirectory() as td:
            scores=FakeScores(td,31,False)
            trace,full,threshold=w.search(scores,[f],31,'old')
            self.assertEqual(trace[-1]['k'],24)
            self.assertTrue(all(t['metric']['accuracy']<threshold for t in trace[:-1]))
            self.assertGreater(trace[-1]['k'],20)
            before=len(scores.cache)
            resumed,_,_=w.search(scores,[f],31,'old')
            self.assertEqual(resumed,trace);self.assertEqual(len(scores.cache),before)

    def test_odd_full_tail_is_available_when_compression_fails(self):
        f=self.folds()
        with tempfile.TemporaryDirectory() as td:
            trace,full,threshold=w.search(FakeScores(td,5,True),[f],5,'new')
            self.assertEqual([t['k'] for t in trace],[2,4,5])
            self.assertEqual(len(trace[-1]['added']),1)
            self.assertEqual(trace[-1]['metric']['accuracy'],full['accuracy'])


class FakeScores:
    def __init__(self,folder,d,only_full):
        self.folder=Path(folder);self.d=d;self.only_full=only_full;self.cache={}

    def many(self,tasks,stage):
        values=[]
        for task in tasks:
            key=core.Scores.key(task)
            if key not in self.cache:
                k=len(task[1])
                acc=.95 if k==self.d else (.5 if self.only_full else .6+k/70)
                self.cache[key]=dict(accuracy=acc,macro_f1=acc,seconds=0.,fold_metrics=[])
            values.append(self.cache[key])
        return values


if __name__=='__main__':unittest.main()
