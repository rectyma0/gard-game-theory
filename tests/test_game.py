"""Tests of the game component: every formula of Part B is checked numerically."""
import unittest

import numpy as np

from gard.game.allocators import ReplicatorAllocator, ProbabilityMatching, AdaptivePursuit
from gard.game.credit import CreditTracker, relative_improvement
from gard.game.dynamics import payoff, replicator_step, equilibrium, eta_max


class TestWorkedExample(unittest.TestCase):
    """The numeric example of Part B (K=3, r=(1,.8,.6), lam=1, eta=.4)."""

    def setUp(self):
        self.r = np.array([1.0, 0.8, 0.6])
        self.x0 = np.full(3, 1.0 / 3.0)

    def test_payoffs(self):
        u = payoff(self.r, self.x0, 1.0)
        np.testing.assert_allclose(u, [0.6667, 0.4667, 0.2667], atol=1e-4)

    def test_one_step(self):
        u = payoff(self.r, self.x0, 1.0)
        x1 = replicator_step(self.x0, u, 0.4, 0.0)
        np.testing.assert_allclose(x1, [0.36, 0.3333, 0.3067], atol=1e-4)

    def test_floor(self):
        u = payoff(self.r, self.x0, 1.0)
        x1 = replicator_step(self.x0, u, 0.4, 0.05)
        np.testing.assert_allclose(x1, [0.356, 0.3333, 0.3107], atol=1e-3)

    def test_equilibrium_formula(self):
        xs = equilibrium(self.r, 1.0)
        np.testing.assert_allclose(xs, [0.5333, 0.3333, 0.1333], atol=1e-4)
        np.testing.assert_allclose(xs, 1 / 3 + (self.r - self.r.mean()) / 1.0, atol=1e-12)
        u = payoff(self.r, xs, 1.0)             # all payoffs equal at a mixed equilibrium
        np.testing.assert_allclose(u, u[0], atol=1e-12)


class TestInvariants(unittest.TestCase):
    def test_simplex_and_floor_preserved(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            K = int(rng.integers(2, 8))
            lam = float(rng.uniform(0, 2))
            eta = float(rng.uniform(0.01, 0.99 * eta_max(lam)))
            p_min = float(rng.uniform(0, 0.9 / K))
            x = rng.dirichlet(np.ones(K))
            x = p_min + (1 - K * p_min) * x
            r = rng.random(K)
            x2 = replicator_step(x, payoff(r, x, lam), eta, p_min)
            self.assertAlmostEqual(x2.sum(), 1.0, places=12)
            self.assertTrue(np.all(x2 >= p_min - 1e-12))

    def test_eta_bound_enforced(self):
        with self.assertRaises(ValueError):
            ReplicatorAllocator(5, eta=0.9, lam=0.5)       # 0.9 > 1/(1.5)

    def test_zero_reward_drifts_to_uniform(self):
        x = np.array([0.7, 0.2, 0.1])
        for _ in range(500):
            x = replicator_step(x, payoff(np.zeros(3), x, 0.5), 0.3, 0.0)
        np.testing.assert_allclose(x, 1 / 3, atol=1e-3)


class TestConvergence(unittest.TestCase):
    def test_converges_to_equilibrium_interior(self):
        r = np.array([1.0, 0.8, 0.6, 0.5, 0.4])
        lam = 1.5
        x = np.full(5, 0.2)
        for _ in range(3000):
            x = replicator_step(x, payoff(r, x, lam), 0.3, 0.0)
        np.testing.assert_allclose(x, equilibrium(r, lam), atol=1e-6)

    def test_converges_to_equilibrium_boundary(self):
        r = np.array([1.0, 0.2, 0.1])                    # weak operators leave the support
        lam = 0.3
        xs = equilibrium(r, lam)
        self.assertAlmostEqual(xs.sum(), 1.0, places=12)
        self.assertTrue((xs == 0).any())
        x = np.full(3, 1 / 3.0)
        for _ in range(5000):
            x = replicator_step(x, payoff(r, x, lam), 0.3, 0.0)
        np.testing.assert_allclose(x, xs, atol=1e-4)

    def test_lambda_zero_is_winner_takes_all(self):
        np.testing.assert_allclose(equilibrium([0.2, 1.0, 0.5], 0.0), [0, 1, 0])


class TestCredit(unittest.TestCase):
    def test_relative_improvement(self):
        self.assertEqual(relative_improvement(5.0, 6.0, 0.0, 10.0), 0.0)     # worse child
        self.assertAlmostEqual(relative_improvement(5.0, 3.0, 0.0, 10.0), 0.2, places=6)
        self.assertEqual(relative_improvement(100.0, 0.0, 0.0, 10.0), 1.0)   # capped at 1

    def test_normalisation_best_is_one(self):
        c = CreditTracker(3, alpha=1.0)
        r = c.update(np.array([0.1, 0.4, 0.2]), np.array([5, 5, 5]))
        self.assertAlmostEqual(r.max(), 1.0)
        np.testing.assert_allclose(r, [0.25, 1.0, 0.5])

    def test_unused_operator_keeps_estimate(self):
        c = CreditTracker(2, alpha=0.5)
        c.update(np.array([0.4, 0.2]), np.array([3, 3]))
        before = c.R_bar.copy()
        c.update(np.array([0.0, 0.8]), np.array([0, 3]))
        self.assertEqual(c.R_bar[0], before[0])


class TestBaselines(unittest.TestCase):
    def test_pm_and_ap_stay_in_bounds(self):
        rng = np.random.default_rng(1)
        for A in (ProbabilityMatching(5, 0.02, 0.3), AdaptivePursuit(5, 0.02, 0.3, 0.2)):
            for _ in range(200):
                A.update(rng.random(5), rng.integers(0, 30, 5))
                x = A.probabilities()
                self.assertAlmostEqual(x.sum(), 1.0, places=9)
                self.assertTrue(np.all(x >= 0.02 - 1e-9))


if __name__ == "__main__":
    unittest.main()
