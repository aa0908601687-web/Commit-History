import unittest
import numpy as np
import pandas as pd
from openfepp_v3_compat import OPERATORS, vector, fit_transform

class Tests(unittest.TestCase):
    def setUp(self):
        self.x=pd.DataFrame({"a":[1.,2.,4.,8.,2.,3.,5.,9.],"b":[2.,3.,4.,5.,6.,7.,8.,9.],"c":["x","x","y","y"]*2,"d":["a","b"]*4,"e":["m","n","m","n"]*2})
    def test_all_families(self):
        self.assertEqual(len(set(OPERATORS)),23)
        for op in OPERATORS:
            with self.subTest(op=op):
                v=vector((op,"a","b","c","d"),self.x.iloc[:4],self.x.iloc[4:])
                self.assertEqual(len(v),4)
                self.assertTrue(v.notna().any())
    def test_reference_only(self):
        ref=self.x.iloc[:4]
        q=self.x.iloc[4:].copy()
        spec=("GroupByThenMean","a","b","c","d")
        before=vector(spec,ref,q)
        q.loc[:,"a"]=99999
        pd.testing.assert_series_equal(before,vector(spec,ref,q))
    def test_math(self):
        self.assertEqual(vector(("+","a","b","c","d"),self.x,self.x).iloc[0],3)
        self.assertEqual(vector(("square","a","b","c","d"),self.x,self.x).iloc[2],16)
    def test_pipeline(self):
        a,b,audit=fit_transform(self.x,pd.Series([0,1]*4),self.x.iloc[:2],("c","d","e"),6)
        self.assertEqual(audit["operator_families_in_model"],23)
        self.assertEqual(a.shape[0],8)
        self.assertEqual(b.shape[0],2)

if __name__=="__main__": unittest.main()
