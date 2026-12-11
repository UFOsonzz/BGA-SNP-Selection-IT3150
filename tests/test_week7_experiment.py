from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import week7_experiment as exp


class FakeScores:
    def __init__(self,path):self.folder=Path(path);self.cache={};self.calls=[]
    def many(self,tasks,stage):
        self.calls.append(stage)
        result=[]
        for task in tasks:
            size=len(task[1]);self.cache[str(task)]=True
            result.append(dict(accuracy={2:.90,4:.948,5:.95,6:.946,8:.95}[size],macro_f1=.8,seconds=0))
        return result


class SearchTests(unittest.TestCase):
    def search(self,s,d,v):
        with patch.object(exp.previous,'components',return_value={'joint':np.array([0.]),'G':np.array([0.]),'C_AF':np.array([0.]),'R':np.array([0.])}):
            return exp.search(s,[{}],d,v)
    def test_strict_margin_continues_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'old_trace.json').write_text(json.dumps([dict(k=2,columns=[0,1],metric=dict(accuracy=.94))]))
            s=FakeScores(d);t,f,threshold=self.search(s,4,'old')
            self.assertAlmostEqual(threshold,.943);self.assertEqual(t[-1]['k'],4)
    def test_first_passing_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'old_trace.json').write_text(json.dumps([
                dict(k=2,columns=[0,1],metric=dict(accuracy=.944)),
                dict(k=4,columns=[0,1,2,3],metric=dict(accuracy=.946))]))
            s=FakeScores(d);t,_,_=self.search(s,4,'old')
            self.assertEqual(len(t),1);self.assertEqual(t[-1]['k'],2)
    def test_odd_singleton_tail(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'new_trace.json').write_text(json.dumps([dict(k=4,columns=[0,1,2,3],metric=dict(accuracy=.94))]))
            s=FakeScores(d);t,_,_=self.search(s,5,'new')
            self.assertEqual(t[-1]['added'],[4]);self.assertEqual(t[-1]['k'],5)


if __name__=='__main__':unittest.main()
