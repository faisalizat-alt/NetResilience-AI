import unittest,json
import pandas as pd
from pathlib import Path
from triage import queue,audit
class Review(unittest.TestCase):
    def setUp(self):
        self.s=pd.read_csv('results/scores.csv')
        self.info=json.loads(Path('results/study.json').read_text())
    def test_blind(self):
        a=queue(self.s)
        b=queue(self.s.drop(columns=['label','category','matched']))
        self.assertEqual(list(a.id),list(b.id))
        self.assertTrue(a.votes.is_monotonic_decreasing)
    def test_all_rules(self):
        d=audit(self.s,self.info)
        self.assertEqual(len(d),40)
        for r in d.itertuples():
            self.assertEqual(r.tp+r.tn+r.fp+r.fn,len(self.s) if r.sample=='all' else len(self.s)-self.s.matched.sum())
            if r.sample=='all' and r.percentile=='99' and r.rule in self.info['models']:
                self.assertEqual(r.fn,self.info['models'][r.rule]['metrics']['fn'])
    def test_boundary(self):
        sent={k:[m['cuts']['99']] for k,m in self.info['models'].items()}
        self.assertEqual(queue(pd.DataFrame(sent)).votes.iloc[0],2)
