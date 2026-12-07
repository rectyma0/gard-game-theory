"""
TSP operators (permutation representation, cities numbered 0..n-1).

Every operator returns ONE child and never modifies its parents, so that
one application = one evaluation (exact evaluation budget).
Interface:  op.arity (1 or 2),  op.name,  op(rng, parent_1 [, parent_2])
"""
import numpy as np


class _Op(object):
    arity = 1
    name = "op"

    def __repr__(self):
        return self.name


def _two_cuts(rng, n):
    """Two distinct cut points a < b in [0, n]."""
    a, b = np.sort(rng.choice(n + 1, size=2, replace=False))
    return int(a), int(b)


class OrderCrossover(_Op):
    """OX: keep a segment of parent 1, fill the rest in the order of parent 2."""
    arity = 2
    name = "OX"

    def __call__(self, rng, p1, p2):
        n = len(p1)
        a, b = _two_cuts(rng, n)
        segment = p1[a:b]
        used = np.zeros(n, dtype=bool)
        used[segment] = True
        order = np.concatenate((p2[b:], p2[:b]))      # parent 2 read from the cut
        rest = order[~used[order]]
        child = np.empty_like(p1)
        child[a:b] = segment
        positions = np.concatenate((np.arange(b, n), np.arange(0, a)))
        child[positions] = rest
        return child


class SwapMutation(_Op):
    name = "swap"

    def __call__(self, rng, p):
        i, j = rng.choice(len(p), size=2, replace=False)
        c = p.copy()
        c[i], c[j] = p[j], p[i]
        return c


class InsertionMutation(_Op):
    """Remove one city and re-insert it at another position."""
    name = "insertion"

    def __call__(self, rng, p):
        i, j = rng.choice(len(p), size=2, replace=False)
        c = np.delete(p, i)
        return np.insert(c, j, p[i])


class InversionMutation(_Op):
    """Reverse a segment (this is a 2-opt move)."""
    name = "inversion"

    def __call__(self, rng, p):
        a, b = _two_cuts(rng, len(p))
        c = p.copy()
        c[a:b] = c[a:b][::-1]
        return c


class ScrambleMutation(_Op):
    """Randomly shuffle a segment."""
    name = "scramble"

    def __call__(self, rng, p):
        a, b = _two_cuts(rng, len(p))
        c = p.copy()
        seg = c[a:b].copy()
        rng.shuffle(seg)
        c[a:b] = seg
        return c


def tsp_operator_pool():
    """The K = 5 operators of the TSP family."""
    return [OrderCrossover(), SwapMutation(), InsertionMutation(),
            InversionMutation(), ScrambleMutation()]
