"""
Allocators: the ONLY place where the decision "which operator produces the
next offspring" is made. The GA engine knows nothing about game theory: it
asks an allocator for the probability vector x(t), then reports the rewards.

Methods compared in the experiments:
    FixedAllocator        one operator only (K baselines)
    UniformAllocator      x = 1/K forever
    ProbabilityMatching   x proportional to the smoothed reward (no game)
    AdaptivePursuit       Thierens (2005), winner-take-most (no game)
    ReplicatorAllocator   GA-RD: replicator dynamics with crowding (the game);
                          with lam = 0 it is the ablation "GA-RD without crowding"
"""
import numpy as np

from .credit import CreditTracker
from .dynamics import payoff, replicator_step, eta_max


class Allocator(object):
    name = "base"

    def __init__(self, K):
        self.K = K
        self.x = np.full(K, 1.0 / K)
        self.last_r = np.full(K, np.nan)
        self.last_u = np.full(K, np.nan)

    def probabilities(self):
        return self.x / self.x.sum()

    def update(self, rewards, counts):
        """Called once per generation, after the offspring were evaluated."""

    def state(self):
        return {"x": self.x.copy(), "r": self.last_r.copy(), "u": self.last_u.copy()}


class FixedAllocator(Allocator):
    name = "fixed"

    def __init__(self, K, index):
        super(FixedAllocator, self).__init__(K)
        self.x = np.zeros(K)
        self.x[index] = 1.0
        self.index = index


class UniformAllocator(Allocator):
    name = "uniform"


class ProbabilityMatching(Allocator):
    name = "pm"

    def __init__(self, K, p_min=0.02, alpha=0.3):
        super(ProbabilityMatching, self).__init__(K)
        self.p_min = p_min
        self.credit = CreditTracker(K, alpha)

    def update(self, rewards, counts):
        r = self.credit.update(rewards, counts)
        self.last_r = r
        total = r.sum()
        if total > 0:
            self.x = self.p_min + (1.0 - self.K * self.p_min) * r / total
        else:
            self.x = np.full(self.K, 1.0 / self.K)


class AdaptivePursuit(Allocator):
    name = "ap"

    def __init__(self, K, p_min=0.02, alpha=0.3, beta=0.2):
        super(AdaptivePursuit, self).__init__(K)
        self.p_min = p_min
        self.p_max = 1.0 - (K - 1) * p_min
        self.beta = beta
        self.credit = CreditTracker(K, alpha)

    def update(self, rewards, counts):
        r = self.credit.update(rewards, counts)
        self.last_r = r
        if r.sum() <= 0:
            return                      # no information: keep the current x
        best = int(np.argmax(r))
        target = np.full(self.K, self.p_min)
        target[best] = self.p_max
        self.x = self.x + self.beta * (target - self.x)


class ReplicatorAllocator(Allocator):
    """GA-RD. Set lam = 0 for the ablation without crowding."""
    name = "rd"

    def __init__(self, K, eta=0.3, lam=0.5, p_min=0.02, alpha=0.3):
        super(ReplicatorAllocator, self).__init__(K)
        if not (K * p_min < 1.0):
            raise ValueError("need K * p_min < 1")
        if not (0.0 < eta < eta_max(lam)):
            raise ValueError("need 0 < eta < 1/(1+lam) = %.3f, got eta = %s"
                             % (eta_max(lam), eta))
        self.eta, self.lam, self.p_min = eta, lam, p_min
        self.credit = CreditTracker(K, alpha)

    def update(self, rewards, counts):
        r = self.credit.update(rewards, counts)       # steps 1-4 (shared)
        u = payoff(r, self.x, self.lam)               # step 5
        self.x = replicator_step(self.x, u, self.eta, self.p_min)
        self.last_r, self.last_u = r, u
