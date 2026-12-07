"""Tests of operators, problems and the GA engine."""
import os
import tempfile
import unittest

import numpy as np

from gard.core.ga import run_ga
from gard.experiments import config as cfg
from gard.operators.cont_ops import continuous_operator_pool
from gard.operators.tsp_ops import tsp_operator_pool
from gard.problems.continuous import ContinuousProblem
from gard.problems.tsp import circle_tsp, load_tsplib


class TestProblems(unittest.TestCase):
    def test_known_optima_continuous(self):
        z = np.zeros((1, 10))
        self.assertAlmostEqual(ContinuousProblem("rastrigin", 10).evaluate(z)[0], 0.0)
        self.assertAlmostEqual(ContinuousProblem("ackley", 10).evaluate(z)[0], 0.0, places=9)
        self.assertAlmostEqual(ContinuousProblem("rosenbrock", 10).evaluate(z + 1)[0], 0.0)

    def test_circle_tsp_optimum(self):
        p = circle_tsp(20)
        self.assertAlmostEqual(p.evaluate_one(np.arange(20)), p.f_star, places=6)
        rng = np.random.default_rng(0)
        pop = p.random_population(rng, 50)
        self.assertTrue(np.all(p.evaluate(pop) >= p.f_star - 1e-9))
        np.testing.assert_allclose(p.evaluate(pop)[3], p.evaluate_one(pop[3]))

    def test_tsplib_reader(self):
        text = ("NAME : tiny\nTYPE : TSP\nDIMENSION : 4\nEDGE_WEIGHT_TYPE : EUC_2D\n"
                "NODE_COORD_SECTION\n1 0 0\n2 0 3\n3 4 3\n4 4 0\nEOF\n")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny.tsp")
            with open(path, "w") as fh:
                fh.write(text)
            p = load_tsplib(path, f_star=14)
        self.assertEqual(p.n, 4)
        self.assertEqual(p.evaluate_one(np.array([0, 1, 2, 3])), 14.0)   # 3 + 4 + 3 + 4


class TestOperators(unittest.TestCase):
    def test_tsp_operators_return_valid_permutations(self):
        rng = np.random.default_rng(0)
        n = 25
        for op in tsp_operator_pool():
            for _ in range(300):
                p1, p2 = rng.permutation(n), rng.permutation(n)
                p1c, p2c = p1.copy(), p2.copy()
                child = op(rng, p1, p2) if op.arity == 2 else op(rng, p1)
                self.assertEqual(sorted(child.tolist()), list(range(n)), op.name)
                np.testing.assert_array_equal(p1, p1c)           # parents untouched
                np.testing.assert_array_equal(p2, p2c)

    def test_continuous_operators_respect_bounds(self):
        rng = np.random.default_rng(0)
        pr = ContinuousProblem("rastrigin", 10)
        for op in continuous_operator_pool(pr.lo, pr.hi):
            for _ in range(300):
                p1, p2 = pr.random_population(rng, 2)
                child = op(rng, p1, p2) if op.arity == 2 else op(rng, p1)
                self.assertEqual(child.shape, (10,))
                self.assertTrue(np.all(child >= pr.lo) and np.all(child <= pr.hi), op.name)


class TestEngine(unittest.TestCase):
    def _run(self, inst, method, seed_run=0, scale=0.1):
        pr = cfg.get_problem(inst)
        ops = cfg.get_operators(pr)
        al = cfg.build_allocator(method, len(ops), None)
        init = pr.random_population(cfg.init_rng(inst, seed_run), 100)
        return pr, run_ga(pr, ops, al, 100, cfg.fe_budget(pr, scale),
                          cfg.run_rng(inst, seed_run, method), init_pop=init)

    def test_reproducible(self):
        _, a = self._run("rastrigin_10", "rd")
        _, b = self._run("rastrigin_10", "rd")
        self.assertEqual(a["best_f"], b["best_f"])
        np.testing.assert_array_equal(a["x"], b["x"])

    def test_budget_is_exact_and_logs_are_consistent(self):
        pr, res = self._run("circle_30", "rd")
        self.assertEqual(res["fe"][0], 100)
        self.assertTrue(np.all(np.diff(res["fe"]) == 100))
        self.assertLessEqual(res["fe"][-1], cfg.fe_budget(pr, 0.1))
        self.assertTrue(np.all(np.diff(res["best"]) <= 1e-12))        # best-so-far never worsens
        np.testing.assert_allclose(res["x"].sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue(np.all(res["counts"][1:].sum(axis=1) == 100))

    def test_same_initial_population_for_all_methods(self):
        a = cfg.get_problem("rastrigin_10").random_population(cfg.init_rng("rastrigin_10", 3), 100)
        b = cfg.get_problem("rastrigin_10").random_population(cfg.init_rng("rastrigin_10", 3), 100)
        np.testing.assert_array_equal(a, b)

    def test_ga_improves_over_random(self):
        pr, res = self._run("circle_30", "uniform", scale=0.3)
        self.assertLess(res["best"][-1], res["best"][0])


if __name__ == "__main__":
    unittest.main()
