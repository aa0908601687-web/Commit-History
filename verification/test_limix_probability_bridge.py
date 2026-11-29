import unittest
import numpy as np
import pandas as pd
from limix_probability_bridge import add_probabilities

class MockPredictor:
    def __init__(self):
        self.calls = []
    def predict(self, x, y, q, task_type):
        assert task_type == "Classification"
        assert x[:, 0].max() < q[:, 0].min()
        self.calls.append(len(x))
        return np.tile([0.75, 0.25], (len(q), 1))

class TestBridge(unittest.TestCase):
    def test_past_only(self):
        x = pd.DataFrame({"draw": np.repeat(np.arange(8), 4)})
        y = np.tile([0, 1, 0, 0], 8)
        q = pd.DataFrame({"draw": [8]*4})
        p = MockPredictor()
        a, b, c = add_probabilities(x, y, q, 4, p)
        self.assertEqual(p.calls, [20, 24, 28, 32])
        self.assertEqual(len(a), 12)
        self.assertEqual(len(b), 12)
        self.assertTrue((c.limix_probability == .25).all())
    def test_bad_blocks(self):
        with self.assertRaises(ValueError):
            add_probabilities(pd.DataFrame({"x":[1]}), [0], pd.DataFrame({"x":[2]}), 4, MockPredictor())

if __name__ == "__main__":
    unittest.main()
