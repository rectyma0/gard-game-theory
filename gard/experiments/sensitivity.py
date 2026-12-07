"""
Sensitivity study of GA-RD (Part E): one parameter at a time, the others kept
at their default value (config.DEFAULTS).

    python -m gard.experiments.sensitivity --instances rastrigin_10 circle_30 --runs 10 --workers 2

Output: results/sensitivity/<...>.npz and results/sensitivity_summary.csv
(mean +- std of the final error for every value of every parameter).
"""
import argparse
import csv
import os

import numpy as np

from . import config as cfg
from .run_all import execute

GRID = {
    "lam": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0],
    "eta": [0.05, 0.1, 0.2, 0.3, 0.45],
    "p_min": [0.005, 0.01, 0.02, 0.05, 0.1],
    "alpha": [0.1, 0.3, 0.5, 0.8],
}


def tag_of(param, value):
    return "rd_%s=%g" % (param, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=["rastrigin_10", "circle_30"])
    ap.add_argument("--params", nargs="*", default=list(GRID))
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(cfg.RESULTS_DIR, "sensitivity"))
    args = ap.parse_args()

    tasks = []
    for inst in args.instances:
        for param in args.params:
            for value in GRID[param]:
                over = {param: value}
                # keep eta admissible when lambda grows: eta < 1/(1+lambda)
                if param == "lam" and cfg.method_params("rd")["eta"] >= 1.0 / (1.0 + value):
                    over["eta"] = 0.9 / (1.0 + value)
                for run in range(args.runs):
                    tasks.append(dict(instance=inst, method="rd", run=run, scale=args.scale,
                                      outdir=args.out, params=over, tag=tag_of(param, value),
                                      rng_tag="rd"))   # same random stream for all values
    print("%d runs" % len(tasks))
    execute(tasks, args.workers)

    rows = []
    for inst in args.instances:
        problem = cfg.get_problem(inst)
        for param in args.params:
            for value in GRID[param]:
                finals = []
                for run in range(args.runs):
                    z = np.load(os.path.join(args.out, "%s__%s__%02d.npz" % (inst, tag_of(param, value), run)))
                    finals.append(cfg.error_of(problem, float(z["final_f"])))
                rows.append(dict(instance=inst, param=param, value=value,
                                 mean=np.mean(finals), std=np.std(finals, ddof=1), median=np.median(finals)))
                print("%-14s %-6s %-6g mean=%-10.4g std=%-10.4g" %
                      (inst, param, value, rows[-1]["mean"], rows[-1]["std"]))
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(cfg.RESULTS_DIR, "sensitivity_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()