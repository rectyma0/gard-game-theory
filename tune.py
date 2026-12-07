"""
Fair tuning of the three adaptive methods (PM, AP, GA-RD) before the final campaign.

Why: a comparison is only fair if every method gets the same tuning effort.
Each method gets a grid of 6 configurations on its OWN parameters.

Why separate instances: we tune on instances that are NOT used in the final
experiments (a random TSP and two continuous problems of dimension 20), so the
final results are not tuned on the test instances.

    python tune.py --runs 5 --workers 2          # about 10 minutes
    python tune.py --runs 1 --scale 0.1          # quick check that it runs

At the end it prints, for each method, the best configuration and a line to paste
into METHOD_PARAMS in gard/experiments/config.py.
"""
import argparse
import os

import numpy as np

from gard.experiments import config as cfg
from gard.experiments.run_all import execute

TUNE_INSTANCES = ["rand_60", "rastrigin_20", "ackley_20"]

GRIDS = {
    "rd": [dict(eta=e, lam=l) for e in (0.1, 0.3) for l in (0.25, 0.5, 1.0)],
    "pm": [dict(alpha=a, p_min=p) for a in (0.1, 0.3, 0.5) for p in (0.02, 0.05)],
    "ap": [dict(alpha=a, beta=b) for a in (0.1, 0.3, 0.5) for b in (0.1, 0.3)],
}


def tag_of(method, params):
    return method + "".join("_%s%g" % (k, v) for k, v in params.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(cfg.RESULTS_DIR, "tuning"))
    args = ap.parse_args()

    tasks = []
    for inst in TUNE_INSTANCES:
        for method, grid in GRIDS.items():
            for params in grid:
                for run in range(args.runs):
                    tasks.append(dict(instance=inst, method=method, run=run, scale=args.scale,
                                      outdir=args.out, params=params,
                                      tag=tag_of(method, params), rng_tag=method))
    print("%d runs (%d configs x %d instances x %d runs)" %
          (len(tasks), sum(len(g) for g in GRIDS.values()), len(TUNE_INSTANCES), args.runs))
    execute(tasks, args.workers)

    best = {}
    for method, grid in GRIDS.items():
        # mean final value of each configuration on each tuning instance
        table = np.zeros((len(grid), len(TUNE_INSTANCES)))
        for j, inst in enumerate(TUNE_INSTANCES):
            problem = cfg.get_problem(inst)
            for i, params in enumerate(grid):
                vals = []
                for run in range(args.runs):
                    z = np.load(os.path.join(args.out, "%s__%s__%02d.npz" % (inst, tag_of(method, params), run)))
                    vals.append(cfg.error_of(problem, float(z["final_f"])))
                table[i, j] = np.mean(vals)
        # rank the configurations of this method on each instance (1 = best), then average
        ranks = np.argsort(np.argsort(table, axis=0), axis=0) + 1
        avg_rank = ranks.mean(axis=1)
        order = np.argsort(avg_rank)
        print("\n=== %s (rank 1 = best on an instance; columns: mean final value) ===" % method.upper())
        print("%-28s %8s   %s" % ("configuration", "avg rank", "  ".join("%12s" % n for n in TUNE_INSTANCES)))
        for i in order:
            print("%-28s %8.2f   %s" % (", ".join("%s=%g" % kv for kv in grid[i].items()), avg_rank[i],
                                        "  ".join("%12.4g" % v for v in table[i])))
        best[method] = grid[order[0]]

    print("\nPaste this into gard/experiments/config.py (replace the METHOD_PARAMS line):\n")
    print("METHOD_PARAMS = %r" % best)


if __name__ == "__main__":
    main()