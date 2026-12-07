"""
Continuous benchmark problems (minimisation, known optimum f* = 0).

Interface used by the GA engine (same for the TSP problem):
    random_population(rng, N)  -> array (N, ...)
    evaluate(pop)              -> fitness array (N,)
    evaluate_one(x)            -> float
    diversity(pop, rng)        -> float in [0, 1] (for the analysis plots)
    f_star                     -> optimum value
"""
import numpy as np


def rastrigin(X):
    return 10.0 * X.shape[1] + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def rosenbrock(X):
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1)


def ackley(X):
    d = X.shape[1]
    a = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
    b = -np.exp(np.sum(np.cos(2.0 * np.pi * X), axis=1) / d)
    return a + b + 20.0 + np.e


# name -> (function, lower bound, upper bound)
FUNCTIONS = {
    "rastrigin": (rastrigin, -5.12, 5.12),
    "rosenbrock": (rosenbrock, -5.0, 10.0),
    "ackley": (ackley, -32.768, 32.768),
}


class ContinuousProblem(object):
    family = "continuous"

    def __init__(self, func_name, dim):
        func, lo, hi = FUNCTIONS[func_name]
        self.func = func
        self.dim = dim
        self.name = "%s_%d" % (func_name, dim)
        self.lo = np.full(dim, lo)
        self.hi = np.full(dim, hi)
        self.f_star = 0.0

    def random_population(self, rng, N):
        return rng.uniform(self.lo, self.hi, size=(N, self.dim))

    def evaluate(self, pop):
        return self.func(pop)

    def evaluate_one(self, x):
        return float(self.func(x[None, :])[0])

    def diversity(self, pop, rng=None):
        """Mean standard deviation of the genes, relative to the search range."""
        return float(np.mean(pop.std(axis=0) / (self.hi - self.lo)))

    def error(self, f):
        """Error to the optimum (absolute)."""
        return f - self.f_star
