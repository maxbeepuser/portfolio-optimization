import unittest
import numpy as np
from markowitz import CAP, coordinates, estimates, frontier, random_weights, solve


class MarkowitzTest(unittest.TestCase):
    def setUp(self):
        self.mu = np.linspace(.01, .15, 10)
        self.cov = np.diag(np.arange(1., 11.) / 100)

    def test_inverse_variance(self):
        precision = 1 / np.diag(self.cov)
        np.testing.assert_allclose(solve(self.mu, self.cov, cap=1),
                                   precision / precision.sum(), atol=1e-5)

    def test_constraints(self):
        w = frontier(self.mu, self.cov)
        vol, ret = coordinates(w, self.mu, self.cov)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        self.assertTrue((np.diff(vol) >= -1e-7).all() and (np.diff(ret) >= -1e-7).all())
        self.assertLessEqual(w.max(), CAP + 1e-7)
        self.assertGreaterEqual(w.min(), -1e-7)

    def test_infeasible_constraints(self):
        with self.assertRaises(ValueError):
            solve(self.mu, self.cov, cap=.09)
        with self.assertRaises(ValueError):
            solve(self.mu, self.cov, floor=.5)

    def test_random_feasible_portfolios(self):
        sample = random_weights(10, 1000)
        np.testing.assert_allclose(sample.sum(axis=1), 1)
        self.assertLessEqual(sample.max(), CAP)
        self.assertTrue((sample >= 0).all())
        vol, _ = coordinates(sample, self.mu, self.cov)
        self.assertLess(coordinates(solve(self.mu, self.cov), self.mu, self.cov)[0], vol.min())

    def test_annualization(self):
        mu, cov = estimates(np.full((24, 10), .01))
        np.testing.assert_allclose(mu, .12)
        np.testing.assert_allclose(cov, 0, atol=1e-12)
