"""
Reproduces, step by step, the numeric example of Part B (section "Exemple chiffre")
and then iterates the game to show the convergence to the equilibrium.

    python example_partieB.py

Read the printout next to the report: each line is one formula.
"""
import numpy as np

from gard.game.dynamics import payoff, replicator_step, equilibrium, eta_max

np.set_printoptions(precision=4, suppress=True)

K = 3
r = np.array([1.0, 0.8, 0.6])        # normalised rewards of the 3 operators (frozen)
lam, eta, p_min = 1.0, 0.4, 0.05
x = np.full(K, 1.0 / K)

print("Operators      : o1 (best), o2, o3")
print("Rewards r      :", r)
print("lambda = %.1f, eta = %.1f (bound 1/(1+lambda) = %.2f), p_min = %.2f" %
      (lam, eta, eta_max(lam), p_min))
print("Start x(0)     :", x)

u = payoff(r, x, lam)
print("\n1) payoffs  u_i = r_i - lambda*x_i      :", u)
u_bar = float(np.dot(x, u))
print("2) mean payoff  u_bar = sum x_j u_j     : %.4f" % u_bar)
print("3) gap to the mean  u_i - u_bar         :", u - u_bar)
x_prime = x * (1 + eta * (u - u_bar))
print("4) replicator  x'_i = x_i(1+eta(u_i-u_bar)):", x_prime, " sum =", x_prime.sum())
x_floor = p_min + (1 - K * p_min) * x_prime
print("5) floor  x_i = p_min+(1-K p_min) x'_i  :", x_floor, " sum =", x_floor.sum())

xs = equilibrium(r, lam)
print("\nEquilibrium x*_i = 1/K + (r_i - mean r)/lambda :", xs)
print("Payoffs at x*  (must be all equal)             :", payoff(r, xs, lam))

print("\nIterating the game with r frozen (p_min = 0):")
x = np.full(K, 1.0 / K)
for t in range(0, 61):
    if t in (0, 1, 2, 5, 10, 20, 40, 60):
        print("  generation %2d : x = %s" % (t, x))
    x = replicator_step(x, payoff(r, x, lam), eta, 0.0)
print("  equilibrium    : x = %s" % xs)

print("\nSame game WITHOUT crowding (lambda = 0): the best operator takes everything")
x = np.full(K, 1.0 / K)
for t in range(0, 61):
    if t in (0, 10, 30, 60):
        print("  generation %2d : x = %s" % (t, x))
    x = replicator_step(x, payoff(r, x, 0.0), eta, 0.0)
