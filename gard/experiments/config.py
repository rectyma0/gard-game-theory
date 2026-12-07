"""
Experiment configuration (Part E protocol, fixed in advance).

Everything that defines an experiment is here, so the protocol is written in
ONE place: instances, budgets, default parameters, the 10 compared methods,
and the way seeds are built.
"""
import os
import zlib

import numpy as np

from ..game.allocators import (FixedAllocator, UniformAllocator, ProbabilityMatching,
                               AdaptivePursuit, ReplicatorAllocator)
from ..operators.cont_ops import continuous_operator_pool
from ..operators.tsp_ops import tsp_operator_pool
from ..problems.continuous import ContinuousProblem
from ..problems.tsp import TSPProblem, load_tsplib, circle_tsp, KNOWN_OPTIMA

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "problems", "data")
RESULTS_DIR = os.path.join(HERE, "..", "..", "results")

# ---------------- default parameters (to be confirmed by a pilot run) ----------------
DEFAULTS = dict(N=100, tournament_k=3,
                eta=0.3, lam=0.5, p_min=0.02, alpha=0.3,   # GA-RD
                beta=0.2)                                   # Adaptive Pursuit

# Tuned values per method, filled in after running tune.py (empty = use DEFAULTS).
# Example:  METHOD_PARAMS = {"pm": {"alpha": 0.3, "p_min": 0.05},
#                            "ap": {"alpha": 0.1, "beta": 0.3},
#                            "rd": {"eta": 0.1, "lam": 0.5}}
# "rd0" (ablation) automatically inherits the parameters of "rd" (with lam = 0).
# Values chosen by tune.py (5 runs, 3 tuning instances, 6 configurations per method).
METHOD_PARAMS = {"pm": {"alpha": 0.3, "p_min": 0.05},
                 "ap": {"alpha": 0.3, "beta": 0.1},
                 "rd": {"eta": 0.3, "lam": 1.0}}

# ---------------- budgets (evaluations) ----------------
FE_PER_DIM = 5000       # continuous: 5000 * D evaluations
FE_PER_CITY = 1000      # TSP: 1000 * n evaluations

# ---------------- success thresholds (fixed from the pilot runs, then frozen) ----------------
# A threshold is useful only if it separates the methods (not all 0, not all 1).
SUCCESS_CONT = {"rastrigin": 1e-4, "ackley": 1e-4, "rosenbrock": 10.0}   # error f - f*
SUCCESS_TSP_GAP = 5.0                                                     # gap to optimum, %

# ---------------- instances ----------------
CONT_INSTANCES = ["%s_%d" % (f, d) for f in ("rastrigin", "rosenbrock", "ackley")
                  for d in (10, 30)]
TSP_INSTANCES = ["eil51", "berlin52", "st70", "kroA100"]
DEMO_INSTANCES = ["circle_30"]          # built in, no file needed


def available_instances():
    names = list(CONT_INSTANCES) + list(DEMO_INSTANCES)
    for t in TSP_INSTANCES:
        if os.path.exists(os.path.join(DATA_DIR, t + ".tsp")):
            names.append(t)
    return names


def get_problem(name):
    if name.startswith("circle_"):
        return circle_tsp(int(name.split("_")[1]))
    if name.startswith("rand_"):            # random TSP, used only for tuning (no known optimum)
        n = int(name.split("_")[1])
        coords = np.random.RandomState(12345 + n).uniform(0, 1000, size=(n, 2))
        return TSPProblem(name, coords, f_star=None, rounded=True)
    if name in TSP_INSTANCES:
        return load_tsplib(os.path.join(DATA_DIR, name + ".tsp"), KNOWN_OPTIMA[name])
    func, dim = name.rsplit("_", 1)
    return ContinuousProblem(func, int(dim))


def get_operators(problem):
    if problem.family == "tsp":
        return tsp_operator_pool()
    return continuous_operator_pool(problem.lo, problem.hi)


def fe_budget(problem, scale=1.0):
    base = FE_PER_CITY * problem.n if problem.family == "tsp" else FE_PER_DIM * problem.dim
    return max(int(base * scale), 3 * DEFAULTS["N"])


def error_of(problem, f):
    """Error used in the tables: absolute error (continuous) or gap in % (TSP)."""
    if problem.f_star is None:
        return f
    e = problem.error(f)
    if e < -1e-6:        # a result better than the known optimum means a wrong file or distance rule
        raise ValueError("%s: value %.6g is below the known optimum %.6g"
                         % (problem.name, f, problem.f_star))
    return max(0.0, e)   # clip tiny negative values caused by rounding


def success_threshold(problem):
    if problem.family == "tsp":
        return SUCCESS_TSP_GAP
    return SUCCESS_CONT[problem.name.rsplit("_", 1)[0]]


# ---------------- the 10 compared methods ----------------
def method_params(method, overrides=None):
    """Effective parameters of a method: DEFAULTS, then METHOD_PARAMS, then overrides.
    The ablation "rd0" inherits the parameters of "rd"."""
    p = dict(DEFAULTS)
    p.update(METHOD_PARAMS.get("rd" if method == "rd0" else method, {}))
    p.update(overrides or {})
    return p


def build_allocator(method, K, params):
    p = method_params(method, params)
    if method.startswith("fixed_"):
        return FixedAllocator(K, int(method.split("_")[1]))
    if method == "uniform":
        return UniformAllocator(K)
    if method == "pm":
        return ProbabilityMatching(K, p["p_min"], p["alpha"])
    if method == "ap":
        return AdaptivePursuit(K, p["p_min"], p["alpha"], p["beta"])
    if method == "rd0":                      # ablation: no crowding term
        return ReplicatorAllocator(K, p["eta"], 0.0, p["p_min"], p["alpha"])
    if method == "rd":                       # GA-RD
        return ReplicatorAllocator(K, p["eta"], p["lam"], p["p_min"], p["alpha"])
    raise ValueError("unknown method: %s" % method)


METHODS = ["fixed_0", "fixed_1", "fixed_2", "fixed_3", "fixed_4",
           "uniform", "pm", "ap", "rd0", "rd"]


# ---------------- seeds ----------------
def _h(text):
    """Stable integer from a string (Python's hash() changes at every launch)."""
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def init_rng(instance, run_id):
    """Same initial population for ALL methods of a given (instance, run) -> paired tests."""
    return np.random.default_rng(np.random.SeedSequence([_h(instance), run_id, 0]))


def run_rng(instance, run_id, tag):
    return np.random.default_rng(np.random.SeedSequence([_h(instance), run_id, 1 + _h(tag)]))