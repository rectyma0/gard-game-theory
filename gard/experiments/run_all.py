"""
Run the experiments of Part E: every (instance, method, run) is one GA run,
saved to results/raw/<instance>__<tag>__<run>.npz . Existing files are skipped,
so an interrupted campaign can simply be restarted.

Examples
    python -m gard.experiments.run_all --quick                    # 3 runs, small budget
    python -m gard.experiments.run_all --family cont --runs 30
    python -m gard.experiments.run_all --instances circle_30 rastrigin_10 --runs 5 --scale 0.2
    python -m gard.experiments.run_all --runs 30 --workers 4      # full campaign
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from ..core.ga import run_ga
from . import config as cfg


def run_one(task):
    """Run one GA and save its logs. `task` is a dict (picklable for multiprocessing)."""
    inst, method, run_id = task["instance"], task["method"], task["run"]
    tag = task.get("tag") or method
    path = os.path.join(task["outdir"], "%s__%s__%02d.npz" % (inst, tag, run_id))
    if os.path.exists(path) and not task.get("overwrite"):
        return path

    problem = cfg.get_problem(inst)
    operators = cfg.get_operators(problem)
    allocator = cfg.build_allocator(method, len(operators), task.get("params"))
    params = dict(cfg.DEFAULTS)
    params.update(task.get("params") or {})

    init_pop = problem.random_population(cfg.init_rng(inst, run_id), params["N"])
    res = run_ga(problem, operators, allocator, params["N"],
                 cfg.fe_budget(problem, task.get("scale", 1.0)),
                 cfg.run_rng(inst, run_id, task.get("rng_tag") or tag), init_pop=init_pop,
                 tournament_k=params["tournament_k"])

    os.makedirs(task["outdir"], exist_ok=True)
    np.savez_compressed(
        path, instance=inst, method=method, tag=tag, run=run_id,
        final_f=res["best_f"], t_alloc=res["t_alloc"],
        operator_names=np.array(res["operator_names"]),
        fe=res["fe"], best=res["best"], mean=res["mean"], div=res["div"],
        x=res["x"], r=res["r"], u=res["u"], counts=res["counts"], time=res["time"])
    return path


def build_tasks(instances, methods, runs, scale, outdir, params=None):
    return [dict(instance=i, method=m, run=r, scale=scale, outdir=outdir, params=params)
            for i in instances for m in methods for r in range(runs)]


def execute(tasks, workers=1, verbose=True):
    t0 = time.time()
    if workers <= 1:
        for k, task in enumerate(tasks, 1):
            run_one(task)
            if verbose and (k % 10 == 0 or k == len(tasks)):
                print("  %d/%d runs done (%.0f s)" % (k, len(tasks), time.time() - t0))
    else:
        with mp.Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(run_one, tasks), 1):
                if verbose and (k % 10 == 0 or k == len(tasks)):
                    print("  %d/%d runs done (%.0f s)" % (k, len(tasks), time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--family", choices=["cont", "tsp", "all"], default="all")
    ap.add_argument("--instances", nargs="*", help="explicit instance names")
    ap.add_argument("--methods", nargs="*", default=cfg.METHODS)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the evaluation budget")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(cfg.RESULTS_DIR, "raw"))
    ap.add_argument("--quick", action="store_true", help="3 runs, budget x 0.1")
    args = ap.parse_args()

    if args.quick:
        args.runs, args.scale = 3, 0.1
    if args.instances:
        instances = args.instances
    else:
        avail = cfg.available_instances()
        want = {"cont": cfg.CONT_INSTANCES, "tsp": cfg.TSP_INSTANCES + cfg.DEMO_INSTANCES,
                "all": cfg.CONT_INSTANCES + cfg.TSP_INSTANCES + cfg.DEMO_INSTANCES}[args.family]
        instances = [i for i in want if i in avail]
        missing = [i for i in want if i not in avail]
        if missing:
            print("Skipped (file not found in problems/data/):", ", ".join(missing))

    tasks = build_tasks(instances, args.methods, args.runs, args.scale, args.out)
    print("%d runs: %d instances x %d methods x %d runs" %
          (len(tasks), len(instances), len(args.methods), args.runs))
    execute(tasks, args.workers)
    print("Done. Results in", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
