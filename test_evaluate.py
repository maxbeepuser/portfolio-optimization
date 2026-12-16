import unittest
import numpy as np
import pandas as pd
from evaluate import backtest, summary


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(np.random.default_rng(30).normal(.005, .04, (32, 10)))

    def test_holdout_is_unseen(self):
        _, first = backtest(self.data, window=24)
        self.data.iloc[24:] += .10
        _, second = backtest(self.data, window=24)
        pd.testing.assert_frame_equal(first.head(3), second.head(3))

    def test_costs_and_weight_drift(self):
        history, _ = backtest(self.data, window=24)
        equal = history[history.strategy == "Equal weight"]
        self.assertEqual(equal.turnover.iloc[:3].sum(), 0)
        self.assertGreater(equal.turnover.iloc[3], 0)
        self.assertLess(equal.net.iloc[3], equal.gross.iloc[3])
        growth = (1 + self.data.iloc[24:27]).prod().mean()
        self.assertAlmostEqual((1 + equal.net.iloc[:3]).prod(), growth)

    def test_drawdown_from_start(self):
        history = pd.DataFrame({"strategy": ["a", "a"], "net": [-.2, .2], "turnover": [0, 0]})
        self.assertAlmostEqual(summary(history).max_drawdown.iloc[0], -.2)
