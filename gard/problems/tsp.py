"""
Travelling salesman problem (symmetric, Euclidean).

* load_tsplib(path)  reads a TSPLIB ".tsp" file (EDGE_WEIGHT_TYPE: EUC_2D).
* circle_tsp(n)      built-in instance with a KNOWN optimum (cities on a circle),
                     used for tests and the quick demo (no download needed).
* KNOWN_OPTIMA       optimal tour lengths of the TSPLIB instances of the project.

Distances follow the TSPLIB rule "nint" (rounded to the nearest integer) for
EUC_2D files.
"""
import os

import numpy as np

KNOWN_OPTIMA = {"eil51": 426, "berlin52": 7542, "st70": 675, "kroA100": 21282}


class TSPProblem(object):
    family = "tsp"

    def __init__(self, name, coords, f_star=None, rounded=True):
        coords = np.asarray(coords, dtype=float)
        self.name = name
        self.n = len(coords)
        diff = coords[:, None, :] - coords[None, :, :]
        D = np.sqrt((diff ** 2).sum(axis=-1))
        if rounded:
            D = np.floor(D + 0.5)
        self.D = D
        self.f_star = f_star

    # ----- interface used by the GA engine -----
    def random_population(self, rng, N):
        return np.array([rng.permutation(self.n) for _ in range(N)])

    def evaluate_one(self, tour):
        return float(self.D[tour, np.roll(tour, -1)].sum())

    def evaluate(self, pop):
        return self.D[pop, np.roll(pop, -1, axis=1)].sum(axis=1)

    def diversity(self, pop, rng, n_pairs=20):
        """Mean fraction of edges NOT shared by two random tours."""
        N, n = pop.shape
        nxt = np.empty_like(pop)
        prv = np.empty_like(pop)
        rows = np.arange(N)[:, None]
        nxt[rows, pop] = np.roll(pop, -1, axis=1)     # nxt[t, city] = successor of city
        prv[rows, pop] = np.roll(pop, 1, axis=1)
        total = 0.0
        for _ in range(n_pairs):
            a, b = rng.integers(0, N, size=2)
            shared = np.sum((nxt[a] == nxt[b]) | (nxt[a] == prv[b]))
            total += 1.0 - shared / float(n)
        return total / n_pairs

    def error(self, f):
        """Gap to the optimum in percent (needs f_star)."""
        return 100.0 * (f - self.f_star) / self.f_star


def load_tsplib(path, f_star=None):
    """Read a TSPLIB file. If f_star is None, the optimum of KNOWN_OPTIMA is used."""
    name, coords, in_coords, ewt = None, [], False, "EUC_2D"
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line == "EOF":
                continue
            if line.startswith("NODE_COORD_SECTION"):
                in_coords = True
                continue
            if in_coords:
                parts = line.split()
                coords.append((float(parts[1]), float(parts[2])))
            elif ":" in line:
                key, value = [s.strip() for s in line.split(":", 1)]
                if key == "NAME":
                    name = value
                elif key == "EDGE_WEIGHT_TYPE":
                    ewt = value
    if ewt != "EUC_2D":
        raise NotImplementedError("only EUC_2D instances are supported, got %s" % ewt)
    name = name or os.path.splitext(os.path.basename(path))[0]
    if f_star is None:
        f_star = KNOWN_OPTIMA.get(name)
    return TSPProblem(name, coords, f_star=f_star, rounded=True)


def circle_tsp(n=30, radius=100.0):
    """n cities on a circle: the optimal tour is the polygon, length n * 2 R sin(pi/n)."""
    angles = 2.0 * np.pi * np.arange(n) / n
    coords = np.stack((radius * np.cos(angles), radius * np.sin(angles)), axis=1)
    f_star = n * 2.0 * radius * np.sin(np.pi / n)
    return TSPProblem("circle_%d" % n, coords, f_star=f_star, rounded=False)
