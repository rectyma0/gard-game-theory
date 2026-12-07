"""
Game-theory component, pure functions (Part B of the report).

Everything here is a small, stateless function so that each formula of the
report can be tested and explained on its own.

Notation (same as the report):
    K      number of operators
    x      population state, x_i = share of offspring made by operator i
    r      normalised reward of each operator, r_i in [0, 1]
    lam    crowding weight (lambda)
    eta    step of the discrete replicator update
    p_min  minimum probability of any operator
"""
import numpy as np


def payoff(r, x, lam):
    """Eq. (u):  u_i(x) = r_i - lambda * x_i   (crowding term)."""
    return np.asarray(r, dtype=float) - lam * np.asarray(x, dtype=float)


def eta_max(lam):
    """Upper bound on eta that keeps every share positive: eta < 1/(1+lambda)."""
    return 1.0 / (1.0 + lam)


def replicator_step(x, u, eta, p_min):
    """
    One discrete replicator step followed by the probability floor.

        u_bar = sum_j x_j u_j
        x'_i  = x_i * (1 + eta * (u_i - u_bar))
        x_i   = p_min + (1 - K * p_min) * x'_i
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    K = len(x)
    u_bar = float(np.dot(x, u))
    x_prime = x * (1.0 + eta * (u - u_bar))
    return p_min + (1.0 - K * p_min) * x_prime


def equilibrium(r, lam):
    """
    Nash equilibrium of the frozen game u_i = r_i - lam * x_i (Proposition 1).

        x*_i = max(0, (r_i - c) / lam),   c such that sum_i x*_i = 1.

    If every operator is used this reduces to  x*_i = 1/K + (r_i - mean(r)) / lam.
    For lam = 0 the equilibrium is "the best operator takes everything".
    """
    r = np.asarray(r, dtype=float)
    K = len(r)
    if lam <= 0:
        x = np.zeros(K)
        winners = np.isclose(r, r.max())
        x[winners] = 1.0 / winners.sum()
        return x
    rs = np.sort(r)[::-1]              # rewards sorted in decreasing order
    csum = np.cumsum(rs)
    c = rs[0] - lam                    # candidate with one active operator
    for m in range(1, K + 1):          # largest m with r_(m) > c_m is the support size
        c_m = (csum[m - 1] - lam) / m
        if rs[m - 1] > c_m:
            c = c_m
    return np.maximum(0.0, (r - c) / lam)
