"""
Credit assignment (Part B, steps 1 to 4).

This module is SHARED by Probability Matching, Adaptive Pursuit and the
replicator game, so that all adaptive methods receive exactly the same
information. Only the allocation rule differs (fair comparison).
"""
import numpy as np

EPS = 1e-12


def relative_improvement(f_ref, f_child, f_min, f_max, eps=EPS):
    """
    Step 1, Eq. (delta):
        Delta_c = min(1, max(0, f(p) - f(c)) / (f_max - f_min + eps))
    Minimisation. f_ref is the reference parent (best parent for a crossover).
    """
    gain = f_ref - f_child
    if gain <= 0.0:
        return 0.0
    return min(1.0, gain / (f_max - f_min + eps))


class CreditTracker(object):
    """
    Steps 3 and 4: exponential smoothing of the raw rewards, then
    normalisation by the best operator, so that r_i is in [0, 1].
    """

    def __init__(self, K, alpha=0.3):
        self.K = K
        self.alpha = alpha
        self.R_bar = np.zeros(K)

    def update(self, rewards, counts):
        """
        rewards[i] = mean Delta of operator i this generation (step 2)
        counts[i]  = number of offspring made by operator i this generation
        Returns the normalised reward vector r.
        """
        used = np.asarray(counts) > 0
        a = self.alpha
        # an operator that made no offspring keeps its previous estimate
        self.R_bar[used] = (1.0 - a) * self.R_bar[used] + a * np.asarray(rewards)[used]
        m = self.R_bar.max()
        if m < EPS:
            return np.zeros(self.K)
        return self.R_bar / m
