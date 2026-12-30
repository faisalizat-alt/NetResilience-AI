import unittest
import pandas as pd
from engine import evaluate,synthetic,read_csv,monitor,FEATURES
from streamlit.testing.v1 import AppTest

class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=synthetic(42,600);cls.test=synthetic(43,300)
        cls.report,cls.models,cls.rows=evaluate(cls.train,cls.test,'synthetic test')
    def test_confusion_and_metrics(self):
        for m in self.report['models'].values():
            self.assertEqual(m['tn']+m['fp']+m['fn']+m['tp'],300)
            self.assertAlmostEqual(m['recall'],m['tp']/(m['tp']+m['fn']))
    def test_reproducibility(self):
        report,_,rows=evaluate(self.train,self.test,'synthetic test')
        pd.testing.assert_frame_equal(rows,self.rows)
    def test_label_exclusion(self):
        df=read_csv(self.test); flipped=df.assign(label=1-df.label,attack_cat='other')
        m=self.models['Random forest']
        pd.testing.assert_frame_equal(monitor(m,self.test),monitor(m,flipped.to_csv(index=False).encode()))
    def test_unlabeled_and_threshold(self):
        raw=read_csv(self.test)[FEATURES].to_csv(index=False).encode()
        m=self.models['Random forest']
        self.assertGreaterEqual(monitor(m,raw,.2).alert.sum(),monitor(m,raw,.8).alert.sum())
    def test_reject_same_file(self):
        with self.assertRaisesRegex(ValueError,'different'):evaluate(self.train,self.train,'test')
    def test_overlap(self):
        train=read_csv(self.train);test=read_csv(self.test)
        # CSV round trips can change final float digits; test exact round-tripped inputs.
        tr=train.to_csv(index=False).encode()
        report,_,_=evaluate(tr,pd.concat([test,train.iloc[:5]]).to_csv(index=False).encode(),'test')
        self.assertEqual(report['overlapping_test_rows_removed'],5)
    def test_missing_feature(self):
        with self.assertRaisesRegex(ValueError,'Missing'):
            monitor(self.models['Random forest'],b'proto,label\ntcp,0\n')
    def test_streamlit_demo(self):
        at=AppTest.from_file(str(__import__('pathlib').Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
        self.assertFalse(at.exception)
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric),4)
        self.assertEqual(at.metric[0].label,'Attack recall')
    def test_streamlit_csv_upload(self):
        at=AppTest.from_file(str(__import__('pathlib').Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
        at.sidebar.radio[0].set_value('UNSW-format CSV partitions').run()
        at.sidebar.file_uploader[0].set_value(('train.csv',self.train,'text/csv'))
        at.sidebar.file_uploader[1].set_value(('test.csv',self.test,'text/csv')).run()
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric),4)
        at.tabs[2].file_uploader[0].set_value(('monitor.csv', self.test,'text/csv')).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric),5)

if __name__=='__main__':unittest.main()
