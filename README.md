# GA-RD: genetic algorithm with operator selection by replicator dynamics

Project IVM2 2026, "Theory of games in a metaheuristic". This is the code of
Part C; its results feed Parts E and F of the report.

## 1. Idea in four lines

* A genetic algorithm (GA) has K operators (crossovers and mutations).
* In GA-RD the operators are the strategies of an evolutionary game. Their share
  `x_i(t)` of the offspring is updated each generation by replicator dynamics.
* Payoff of operator i: `u_i = r_i - lambda * x_i`
  (`r_i` = normalised recent improvement, `-lambda x_i` = crowding).
* The game changes **one thing only**: how many offspring each operator makes.

## 2. Organisation (what the PDF asks for)

| PDF requirement | Where |
|---|---|
| Base algorithm | `gard/core/ga.py` (generic GA engine, knows nothing about games) |
| "Game theory" component | `gard/game/` : `dynamics.py` (formulas), `credit.py` (reward), `allocators.py` (methods) |
| Problems | `gard/problems/` : `continuous.py` (Rastrigin, Rosenbrock, Ackley), `tsp.py` (TSPLIB reader) |
| Operators | `gard/operators/` : `tsp_ops.py`, `cont_ops.py` |
| Experiments | `gard/experiments/` : `config.py`, `run_all.py`, `stats.py`, `sensitivity.py`, `plots.py` |
| Tests | `tests/` (23 unit tests, standard `unittest`) |

```
gard/
  core/ga.py              engine: tournament, operators, (mu+mu) replacement, logging
  game/dynamics.py        payoff u_i, replicator step, equilibrium x*   (Part B formulas)
  game/credit.py          Delta_c, smoothing, normalisation r_i         (shared by PM, AP, RD)
  game/allocators.py      Fixed, Uniform, ProbabilityMatching, AdaptivePursuit, Replicator
  operators/              5 operators per problem family
  problems/               benchmark functions, TSP, TSPLIB reader, data/ folder
  experiments/            protocol, runner, statistics, sensitivity, figures
example_partieB.py        reproduces the numeric example of Part B
demo.py                   quick comparison of the methods on one instance
```

The engine only calls `allocator.probabilities()` and `allocator.update(rewards, counts)`.
All compared methods differ **only** by the allocator, which makes the comparison fair
and the ablation (`lam = 0`) a one-parameter change.

## 3. Installation

Python >= 3.8 (tested on 3.12).

```
pip install -r requirements.txt
```

Libraries and justification:

* **NumPy** (allowed): vectorised computation.
* **SciPy**: only `scipy.stats.wilcoxon` in `stats.py` (validated implementation of the
  Wilcoxon test; Holm correction and the A12 effect size are coded by hand).
* **Matplotlib**: only in `plots.py`, for the figures of Part F.

The algorithm itself (`core`, `game`, `operators`, `problems`) uses NumPy and the standard library only.

## 4. Run it

```
python -m unittest discover -s tests -v          # 1. check everything (23 tests)
python example_partieB.py                        # 2. the numeric example of the report
python demo.py                                   # 3. quick demo (TSP on a circle, no file needed)
python demo.py --instance rastrigin_10 --runs 5 --scale 0.5
```

### TSPLIB instances

Download `eil51.tsp`, `berlin52.tsp`, `st70.tsp`, `kroA100.tsp` from the TSPLIB page
(University of Heidelberg, "TSPLIB95") and put them in `gard/problems/data/`.
They are picked up automatically. Known optima: 426, 7542, 675, 21282.

### Full campaign (Part E)

```
python -m gard.experiments.run_all --quick                   # smoke test (3 runs, small budget)
python -m gard.experiments.run_all --runs 30 --workers 4     # 30 runs, all methods, all instances
python -m gard.experiments.stats                             # tables + Wilcoxon/Holm -> results/*.csv
python -m gard.experiments.sensitivity --runs 10 --workers 4 # lambda, eta, p_min, alpha
python -m gard.experiments.plots --instance rastrigin_10     # figures of Part F
```

A full-budget run takes about 3 to 4 seconds on a laptop; the whole campaign
(10 methods x 10 instances x 30 runs = 3000 runs) is roughly 2.5 hours on one core,
less with `--workers`. The runner skips files that already exist, so an interrupted
campaign can be restarted.

## 5. Protocol (fixed in `experiments/config.py`)

* 30 runs per method and instance; the seed depends on (instance, run), **not** on the
  method, so all methods start from the same initial population (paired tests).
* Same evaluation budget for all methods: `5000*D` (continuous), `1000*n` (TSP).
  One operator application = one evaluation.
* Success: error <= 1e-2 (continuous), gap <= 2 % (TSP).
* Default parameters: N=100, tournament k=3, eta=0.3, lambda=0.5, p_min=0.02, alpha=0.3,
  AP beta=0.2. **These are to be confirmed by a pilot run** and, for fairness, PM and AP
  must get the same tuning effort as GA-RD (small grid on their own parameters).

## 6. What is saved for Parts E and F

Each run writes `results/raw/<instance>__<method>__<run>.npz` with, for every generation:
`fe`, best-so-far, population mean, diversity, the shares `x`, rewards `r`, payoffs `u`,
operator counts and cumulative time; plus the total time spent in the allocator.
`stats.py` and `plots.py` read these files, so nothing has to be re-run to change a table or a figure.

## 7. Known limits (say them in the report)

* The reward computation is done by the engine for all methods, so the measured
  overhead of GA-RD is the time of `allocator.update` (column `alloc(s)` of `stats.py`);
  the cost of computing the rewards is common to all adaptive methods.
* The crowding term is a modelling hypothesis; the ablation `rd0` tests it.
* The game is non-stationary (r changes every generation): `plot_equilibrium` compares the
  observed shares with the equilibrium of the frozen game, it does not claim convergence to an ESS.
* With few runs a Wilcoxon test cannot reach significance after the Holm correction
  (the smallest p-value with 6 runs is 0.031); use 30 runs for conclusions.
