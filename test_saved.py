import unittest
import pandas as pd
from predict import predict
from streamlit.testing.v1 import AppTest
from pathlib import Path

@unittest.skipUnless(Path('results/forest.npz').exists(),'Regenerate local study first')
class Saved(unittest.TestCase):
    def test_scores(self):
        df=pd.read_csv('example_flows.csv')
        a=predict(df)
        self.assertEqual(len(a),3)
        pd.testing.assert_frame_equal(a,predict(df.assign(label=1)))
        if Path('demo_data/testing.csv').exists():
            import numpy as np
            actual=predict(pd.read_csv('demo_data/testing.csv'))
            reference=pd.read_csv('results/scores.csv')
            for k in ('Autoencoder','Forest'):
                np.testing.assert_allclose(actual[k],reference[k],atol=1e-10)
    def test_ui(self):
        at=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=30).run()
        at.sidebar.radio[0].set_value('Saved anomaly models').run()
        at.file_uploader[0].set_value(('example.csv',Path('example_flows.csv').read_bytes(),'text/csv')).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(len(at.dataframe[0].value),3)
