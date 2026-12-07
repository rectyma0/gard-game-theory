"""
Statistics for Part E, computed from the saved runs (no re-execution needed).

For each instance and method (30 runs):
    best, mean, median, std of the final error, success rate,
    mean evaluations-to-target (over successful runs), mean error along the run
    (AUC, a convergence-speed measure), total time and allocator time.
For GA-RD against each other method:
    paired Wilcoxon signed-rank test, Holm correction, Vargha-Delaney A12.

Usage
    python -m gard.experiments.stats                 # all instances found in results/raw
    python -m gard.experiments.stats --instances rastrigin_10 circle_30
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from . import config as cfg


# ---------------------------------------------------------------- loading
def load_runs(raw_dir):
    """Returns {instance: {tag: [run dicts sorted by run id]}}."""
    data = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.npz"))):
        z = np.load(path, allow_pickle=False)
        run = {k: z[k] for k in z.files}
        data[str(z["instance"])][str(z["tag"])].append(run)
    for inst in data:
        for tag in data[inst]:
            data[inst][tag].sort(key=lambda r: int(r["run"]))
    return data


def errors_along(problem, run):
    """Best-so-far error at every logged generation."""
    return np.array([cfg.error_of(problem, f) for f in run["best"]])


# ---------------------------------------------------------------- measures
def summarise(problem, runs):
    thr = cfg.success_threshold(problem)
    final = np.array([cfg.error_of(problem, float(r["final_f"])) for r in runs])
    has_opt = problem.f_star is not None
    success = final <= thr if has_opt else np.full(len(final), np.nan)

    fe_to_target = []
    for r in runs:
        err = errors_along(problem, r)
        hit = np.where(err <= thr)[0]
        if has_opt and len(hit):
            fe_to_target.append(float(r["fe"][hit[0]]))
    auc = [float(np.mean(errors_along(problem, r))) for r in runs]
    return dict(
        runs=len(runs), best=final.min(), mean=final.mean(), median=np.median(final),
        std=final.std(ddof=1) if len(final) > 1 else 0.0,
        success=float(np.mean(success)) if has_opt else float("nan"),
        fe_target=float(np.mean(fe_to_target)) if fe_to_target else float("nan"),
        auc=float(np.mean(auc)),
        time=float(np.mean([r["time"][-1] for r in runs])),
        t_alloc=float(np.mean([float(r["t_alloc"]) for r in runs])),
        final=final)


# ---------------------------------------------------------------- tests
def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def a12(a, b):
    """Vargha-Delaney: P(a < b) + 0.5 P(a == b). Above 0.5 = `a` has the lower error."""
    a, b = np.asarray(a), np.asarray(b)
    lt = (a[:, None] < b[None, :]).sum()
    eq = (a[:, None] == b[None, :]).sum()
    return float((lt + 0.5 * eq) / (len(a) * len(b)))


def paired_wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank test (SciPy). p = 1 if all differences are 0."""
    from scipy.stats import wilcoxon          # SciPy: only used here (justified in README)
    d = np.asarray(a) - np.asarray(b)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox").pvalue)


def compare_to_reference(summaries, ref="rd"):
    """Wilcoxon + Holm of `ref` against every other tag of one instance."""
    others = [t for t in summaries if t != ref]
    pv = [paired_wilcoxon(summaries[ref]["final"], summaries[t]["final"]) for t in others]
    adj = holm(pv)
    rows = []
    for t, p, pa in zip(others, pv, adj):
        diff = np.median(summaries[ref]["final"] - summaries[t]["final"])
        rows.append(dict(vs=t, p=p, p_holm=pa, A12=a12(summaries[ref]["final"], summaries[t]["final"]),
                         median_diff=float(diff),
                         verdict=("better" if (pa < 0.05 and diff < 0) else
                                  "worse" if (pa < 0.05 and diff > 0) else "no sig. diff.")))
    return rows


# ---------------------------------------------------------------- report
def fmt(v, nd=4):
    return "nan" if (isinstance(v, float) and np.isnan(v)) else ("%.*g" % (nd, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(cfg.RESULTS_DIR, "raw"))
    ap.add_argument("--instances", nargs="*")
    ap.add_argument("--ref", default="rd")
    args = ap.parse_args()

    data = load_runs(args.raw)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    sum_rows, test_rows = [], []
    for inst in sorted(data):
        if args.instances and inst not in args.instances:
            continue
        problem = cfg.get_problem(inst)
        unit = "gap %" if problem.family == "tsp" else "error"
        summ = {t: summarise(problem, runs) for t, runs in data[inst].items()}
        print("\n=== %s  (%s, %d runs/method) ===" % (inst, unit, len(next(iter(summ.values()))["final"])))
        print("%-10s %10s %10s %10s %10s %8s %10s %9s %9s" %
              ("method", "best", "mean", "std", "median", "success", "FE->target", "time(s)", "alloc(s)"))
        for t in cfg.METHODS + sorted(set(summ) - set(cfg.METHODS)):
            if t not in summ:
                continue
            s = summ[t]
            print("%-10s %10s %10s %10s %10s %8s %10s %9.2f %9.3f" %
                  (t, fmt(s["best"]), fmt(s["mean"]), fmt(s["std"]), fmt(s["median"]),
                   fmt(s["success"], 2), fmt(s["fe_target"], 5), s["time"], s["t_alloc"]))
            sum_rows.append(dict(instance=inst, method=t, **{k: v for k, v in s.items() if k != "final"}))
        if args.ref in summ and len(summ) > 1:
            print("--- %s vs the others (paired Wilcoxon, Holm; A12 > 0.5 favours %s) ---" % (args.ref, args.ref))
            for row in compare_to_reference(summ, args.ref):
                print("   vs %-9s p=%-9s p_holm=%-9s A12=%.2f  %s" %
                      (row["vs"], fmt(row["p"], 3), fmt(row["p_holm"], 3), row["A12"], row["verdict"]))
                test_rows.append(dict(instance=inst, **row))

    for name, rows in (("summary.csv", sum_rows), ("wilcoxon.csv", test_rows)):
        if rows:
            with open(os.path.join(cfg.RESULTS_DIR, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print("\nCSV written to", os.path.abspath(cfg.RESULTS_DIR))


if __name__ == "__main__":
    main()
