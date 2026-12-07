"""
Quick demo: run the main methods on ONE instance and show what the game does.

    python demo.py                              # circle_60 (TSP, no file needed)
    python demo.py --instance rastrigin_10 --runs 5 --scale 0.5
    python demo.py --instance eil51             # needs problems/data/eil51.tsp

It prints the final error of each method and the evolution of the operator
shares x(t) chosen by GA-RD (the quantity studied in Part F).
"""
import argparse

import numpy as np

from gard.core.ga import run_ga
from gard.experiments import config as cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="circle_60")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    problem = cfg.get_problem(args.instance)
    operators = cfg.get_operators(problem)
    names = [op.name for op in operators]
    unit = "gap %" if problem.family == "tsp" else "error"
    fe = cfg.fe_budget(problem, args.scale)
    print("Instance %s | operators: %s | budget %d evaluations | %d runs\n" %
          (args.instance, names, fe, args.runs))

    methods = ["uniform", "pm", "ap", "rd0", "rd"] + ["fixed_%d" % i for i in range(len(operators))]
    last_rd = None
    print("%-9s %12s %12s" % ("method", "mean " + unit, "std"))
    for m in methods:
        errs = []
        for run in range(args.runs):
            al = cfg.build_allocator(m, len(operators), None)
            init = problem.random_population(cfg.init_rng(args.instance, run), cfg.DEFAULTS["N"])
            res = run_ga(problem, operators, al, cfg.DEFAULTS["N"], fe,
                         cfg.run_rng(args.instance, run, m), init_pop=init)
            errs.append(cfg.error_of(problem, res["best_f"]))
            if m == "rd" and run == 0:
                last_rd = res
        print("%-9s %12.4g %12.4g" % (m, np.mean(errs), np.std(errs, ddof=1) if len(errs) > 1 else 0))

    if last_rd is not None:
        print("\nGA-RD, run 0: operator shares x(t) over time")
        print("%8s  " % "evals" + "  ".join("%11s" % n for n in names))
        G = len(last_rd["fe"])
        for g in sorted(set(np.linspace(0, G - 1, 8).astype(int))):
            print("%8d  " % last_rd["fe"][g] + "  ".join("%11.3f" % v for v in last_rd["x"][g]))


if __name__ == "__main__":
    main()
