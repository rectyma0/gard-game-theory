"""
Operators for continuous problems (real vectors, box constraints).

One application gives ONE child. All children are clipped to the bounds.
Interface:  op.arity (1 or 2),  op.name,  op(rng, parent_1 [, parent_2])
"""
import numpy as np


class _Op(object):
    arity = 1
    name = "op"

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        self.span = self.hi - self.lo

    def _clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def _gene_mask(self, rng, D):
        """Each gene is mutated with probability 1/D (at least one gene)."""
        mask = rng.random(D) < 1.0 / D
        if not mask.any():
            mask[rng.integers(D)] = True
        return mask

    def __repr__(self):
        return self.name


class SBX(_Op):
    """Simulated binary crossover (Deb & Agrawal), distribution index eta_c."""
    arity = 2
    name = "SBX"

    def __init__(self, lo, hi, eta_c=15.0):
        super(SBX, self).__init__(lo, hi)
        self.eta_c = eta_c

    def __call__(self, rng, p1, p2):
        u = rng.random(len(p1))
        e = 1.0 / (self.eta_c + 1.0)
        beta = np.where(u <= 0.5, (2.0 * u) ** e, (1.0 / (2.0 * (1.0 - u))) ** e)
        if rng.random() < 0.5:
            child = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
        else:
            child = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
        return self._clip(child)


class BLX(_Op):
    """Blend crossover BLX-alpha: uniform in the interval widened by alpha."""
    arity = 2
    name = "BLX"

    def __init__(self, lo, hi, alpha=0.5):
        super(BLX, self).__init__(lo, hi)
        self.alpha = alpha

    def __call__(self, rng, p1, p2):
        low = np.minimum(p1, p2)
        high = np.maximum(p1, p2)
        d = high - low
        child = rng.uniform(low - self.alpha * d, high + self.alpha * d)
        return self._clip(child)


class GaussianMutation(_Op):
    """Gaussian mutation, sigma = frac * range. frac = 0.1 (large) or 0.01 (fine)."""

    def __init__(self, lo, hi, frac, name):
        super(GaussianMutation, self).__init__(lo, hi)
        self.frac = frac
        self.name = name

    def __call__(self, rng, p):
        c = p.copy()
        mask = self._gene_mask(rng, len(p))
        c[mask] += self.frac * self.span[mask] * rng.standard_normal(mask.sum())
        return self._clip(c)


class PolynomialMutation(_Op):
    """Polynomial mutation (Deb), distribution index eta_m."""
    name = "polynomial"

    def __init__(self, lo, hi, eta_m=20.0):
        super(PolynomialMutation, self).__init__(lo, hi)
        self.eta_m = eta_m

    def __call__(self, rng, p):
        c = p.copy()
        mask = self._gene_mask(rng, len(p))
        u = rng.random(mask.sum())
        e = 1.0 / (self.eta_m + 1.0)
        delta = np.where(u < 0.5, (2.0 * u) ** e - 1.0, 1.0 - (2.0 * (1.0 - u)) ** e)
        c[mask] += delta * self.span[mask]
        return self._clip(c)


def continuous_operator_pool(lo, hi):
    """The K = 5 operators of the continuous family."""
    return [SBX(lo, hi), BLX(lo, hi),
            GaussianMutation(lo, hi, 0.1, "gauss_large"),
            GaussianMutation(lo, hi, 0.01, "gauss_fine"),
            PolynomialMutation(lo, hi)]
