import unittest
import numpy as np
import pandas as pd
from data import simulate,validate
from model import split,choose_threshold,alert_metrics,evaluate

class TestAnomaly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=simulate(3000)

    def test_seed(self):
        pd.testing.assert_frame_equal(self.df,simulate(3000))

    def test_invalid_features(self):
        copy=self.df.copy()
        copy.loc[0,"amount"]=-1
        with self.assertRaises(ValueError):
            validate(copy)

    def test_chronological(self):
        a,b,c=split(self.df)
        self.assertLess(a.timestamp.max(),b.timestamp.min())
        self.assertLess(b.timestamp.max(),c.timestamp.min())

    def test_threshold(self):
        y=np.array([0,0,1,1])
        score=np.array([.1,.2,.8,.9])
        t=choose_threshold(y,score)
        self.assertEqual(alert_metrics(y,score,t)["simulated_cost"],0)

    def test_no_alert(self):
        m=alert_metrics([0,1],[.1,.2],1)
        self.assertEqual(m["fn"],1)
        self.assertEqual(m["precision"],0)

    def test_pipeline(self):
        _,pred,summary=evaluate(self.df)
        self.assertEqual(len(pred),600)
        self.assertEqual(len(summary["models"]),3)
        for m in summary["models"].values():
            self.assertEqual(m["tp"]+m["fp"]+m["tn"]+m["fn"],len(pred))
            self.assertTrue(0<=m["average_precision"]<=1)
