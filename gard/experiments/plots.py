"""
Figures for Part F, computed from the saved runs.

    python -m gard.experiments.plots --instance rastrigin_10
    python -m gard.experiments.plots --instance circle_30 --methods uniform pm ap rd0 rd

Figures written to results/figures/:
    convergence_<instance>.png   mean best-so-far error +- 1 std, one curve per method
    strategies_<method>_<instance>.png   stacked area of the mean shares x_i(t) of a method
    equilibrium_<instance>.png   observed x(t) (mean over runs) against the equilibrium
                                 x*(r(t)) of the frozen game (Proposition 1)
    diversity_<instance>.png     population diversity along the run
"""
import argparse
import os

import numpy as np

from . import config as cfg
from .stats import load_runs, errors_along


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _stack(runs, key):
    return np.array([r[key] for r in runs])


def plot_convergence(data, inst, methods, outdir):
    plt = _plt()
    problem = cfg.get_problem(inst)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        if m not in data[inst]:
            continue
        runs = data[inst][m]
        E = np.array([errors_along(problem, r) for r in runs])
        fe = runs[0]["fe"]
        mean, std = E.mean(axis=0), E.std(axis=0)
        ax.plot(fe, mean, label=m, lw=2.2 if m == "rd" else 1.2)
        ax.fill_between(fe, np.maximum(mean - std, 1e-12), mean + std, alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("gap to optimum (%)" if problem.family == "tsp" else "error f - f*")
    ax.set_title("Convergence on %s (mean +- std over %d runs)" % (inst, len(runs)))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, "convergence_%s.png" % inst)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_strategies(data, inst, method, outdir):
    plt = _plt()
    runs = data[inst][method]
    X = _stack(runs, "x").mean(axis=0)               # (generations, K)
    names = [str(n) for n in runs[0]["operator_names"]]
    fe = runs[0]["fe"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stackplot(fe, X.T, labels=names, alpha=0.85)
    ax.set_xlim(fe[0], fe[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("share x_i(t)")
    ax.set_title("Operator shares of %s on %s (mean over runs)" % (method, inst))
    ax.legend(loc="upper right", fontsize=8)
    path = os.path.join(outdir, "strategies_%s_%s.png" % (method, inst))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_equilibrium(data, inst, outdir, method="rd"):
    """Observed shares x(t) against the instantaneous equilibrium of the frozen game."""
    from ..game.dynamics import equilibrium
    plt = _plt()
    lam = cfg.method_params(method)["lam"] if method == "rd" else 0.0
    runs = data[inst][method]
    names = [str(n) for n in runs[0]["operator_names"]]
    X = _stack(runs, "x").mean(axis=0)
    # equilibrium computed run by run from r(t), then averaged
    Xs = []
    for r in runs:
        R = np.nan_to_num(r["r"])
        Xs.append(np.array([equilibrium(row, lam) for row in R]))
    Xs = np.mean(Xs, axis=0)
    fe = runs[0]["fe"]
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 2.8), sharey=True)
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(fe[1:], X[1:, i], label="observed x(t)")
        ax.plot(fe[1:], Xs[1:, i], "--", label="equilibrium x*(r(t))")
        ax.set_title(names[i], fontsize=9)
        ax.set_xlabel("evaluations", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("share")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("%s on %s: observed shares vs equilibrium (lambda=%.2f)" % (method, inst, lam), fontsize=10)
    path = os.path.join(outdir, "equilibrium_%s.png" % inst)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_diversity(data, inst, methods, outdir):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in methods:
        if m not in data[inst]:
            continue
        runs = data[inst][m]
        D = _stack(runs, "div").mean(axis=0)
        ax.plot(runs[0]["fe"], D, label=m, lw=2.2 if m == "rd" else 1.2)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("population diversity")
    ax.set_title("Diversity on %s" % inst)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, "diversity_%s.png" % inst)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(cfg.RESULTS_DIR, "raw"))
    ap.add_argument("--instance", required=True)
    ap.add_argument("--methods", nargs="*", default=cfg.METHODS)
    ap.add_argument("--out", default=os.path.join(cfg.RESULTS_DIR, "figures"))
    ap.add_argument("--strategy-methods", nargs="*", default=["rd"],
                    help="methods whose operator shares are drawn (e.g. rd ap rd0)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = load_runs(args.raw)
    if args.instance not in data:
        raise SystemExit("no results for %s in %s" % (args.instance, args.raw))
    paths = [plot_convergence(data, args.instance, args.methods, args.out)]
    paths += [plot_strategies(data, args.instance, m, args.out) for m in args.strategy_methods]
    paths += [plot_equilibrium(data, args.instance, args.out),
              plot_diversity(data, args.instance, args.methods, args.out)]
    for path in paths:
        print("written", path)


if __name__ == "__main__":
    main()