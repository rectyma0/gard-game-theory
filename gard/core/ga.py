"""
Base genetic algorithm (Part C, "algorithme de base").

The engine is generic: it works with any problem (TSP or continuous), any
operator pool and ANY allocator. It never mentions game theory. The allocator
decides how many offspring each operator makes; everything else (parent
selection, replacement, budget) is identical for all methods.

One generation:
    1. x = allocator.probabilities()
    2. counts ~ Multinomial(N, x)               number of offspring per operator
    3. for each offspring: tournament -> operator -> evaluate -> Delta_c
    4. rewards_i = mean Delta of operator i ; allocator.update(rewards, counts)
    5. (mu + mu) replacement: keep the N best of parents + offspring
    6. log everything needed for the analysis (parts E and F)
"""
import time

import numpy as np

from ..game.credit import relative_improvement


def tournament(rng, fit, k):
    """Index of the best of k randomly drawn individuals (minimisation)."""
    idx = rng.integers(0, len(fit), size=k)
    return int(idx[np.argmin(fit[idx])])


def run_ga(problem, operators, allocator, N, fe_max, rng,
           init_pop=None, tournament_k=3):
    """
    Run one GA with a budget of fe_max evaluations (1 operator application = 1 evaluation).
    Returns a dict with the final result and the per-generation logs.
    """
    K = len(operators)
    if fe_max < 2 * N:
        raise ValueError("fe_max must allow at least one generation")

    pop = problem.random_population(rng, N) if init_pop is None else init_pop.copy()
    fit = problem.evaluate(pop)
    fe = N
    best_f = float(fit.min())
    best_x = pop[int(np.argmin(fit))].copy()

    log = {key: [] for key in ("fe", "best", "mean", "div", "x", "r", "u", "counts", "time")}
    t_start = time.perf_counter()
    t_alloc = 0.0

    def record(x, r, u, counts):
        log["fe"].append(fe)
        log["best"].append(best_f)
        log["mean"].append(float(fit.mean()))
        log["div"].append(problem.diversity(pop, rng))
        log["x"].append(x)
        log["r"].append(r)
        log["u"].append(u)
        log["counts"].append(counts)
        log["time"].append(time.perf_counter() - t_start)

    nan_k = np.full(K, np.nan)
    record(allocator.probabilities(), nan_k, nan_k, np.zeros(K, dtype=int))

    while fe + N <= fe_max:
        f_min, f_max = float(fit.min()), float(fit.max())
        x = allocator.probabilities()
        counts = rng.multinomial(N, x)

        children = np.empty_like(pop)
        child_fit = np.empty(N)
        gains = np.zeros(K)
        j = 0
        for i in range(K):
            op = operators[i]
            for _ in range(counts[i]):
                a = tournament(rng, fit, tournament_k)
                if op.arity == 2:
                    b = tournament(rng, fit, tournament_k)
                    child = op(rng, pop[a], pop[b])
                    f_ref = min(fit[a], fit[b])
                else:
                    child = op(rng, pop[a])
                    f_ref = fit[a]
                f_child = problem.evaluate_one(child)
                children[j] = child
                child_fit[j] = f_child
                gains[i] += relative_improvement(f_ref, f_child, f_min, f_max)
                j += 1
        fe += N

        # --- the allocator (the game) learns from this generation ---
        rewards = gains / np.maximum(counts, 1)
        t0 = time.perf_counter()
        allocator.update(rewards, counts)
        t_alloc += time.perf_counter() - t0
        st = allocator.state()

        # --- (mu + mu) replacement ---
        all_pop = np.concatenate((pop, children))
        all_fit = np.concatenate((fit, child_fit))
        keep = np.argsort(all_fit, kind="stable")[:N]
        pop, fit = all_pop[keep], all_fit[keep]
        if fit[0] < best_f:
            best_f, best_x = float(fit[0]), pop[0].copy()

        # row t holds x(t) (used to make this generation) with r(t), u(t) it produced
        record(x, st["r"], st["u"], counts)

    out = {k: np.array(v) for k, v in log.items()}
    out.update(best_f=best_f, best_x=best_x, t_alloc=t_alloc,
               operator_names=[op.name for op in operators])
    return out
