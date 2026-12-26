"""Ground-truth model, value iteration and a fair evaluation helper for the Week 3 inventory problem.

Provided to students. The model is only used to CHECK your work; your Q-learning agent never sees it.
"""
import numpy as np
from scipy.stats import poisson
from inventory_config import *


def inventory_model(cap=CAP, lam=LAMBDA):
    """Exact transition tensor P[s, a, s'] and expected reward R[s, a] of the inventory MDP."""
    S = cap + 1
    P = np.zeros((S, S, S))
    R = np.zeros((S, S))
    d = np.arange(0, 200)
    pmf = poisson.pmf(d, lam)
    for s in range(S):
        for a in range(S):
            units = min(a, cap - s)
            stock = s + units
            for dd, p in zip(d, pmf):
                sales = min(stock, dd)
                unmet = dd - sales
                left = stock - sales
                P[s, a, left] += p
                R[s, a] += p * (PRICE * sales - COST * units - HOLD * left - STOCKOUT * unmet)
    P /= P.sum(axis=2, keepdims=True)      # remove the (negligible) truncated tail
    return P, R


def value_iteration(P, R, gamma=GAMMA, tol=1e-10):
    """Optimal values and greedy policy (the Week 2 algorithm)."""
    V = np.zeros(P.shape[0])
    while True:
        Q = R + gamma * P @ V
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = R + gamma * P @ V
    return V, Q.argmax(axis=1)


def evaluate_policy(env, policy, n_episodes=200, seed=1000):
    """Run `policy` (a function state -> action) for `n_episodes` full episodes.

    Episode i is reset with seed `seed + i`, so every policy faces the SAME demand sequences
    (common random numbers). Returns (mean, std, array of undiscounted episode returns).
    """
    returns = np.zeros(n_episodes)
    for i in range(n_episodes):
        s, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            s, r, terminated, truncated, _ = env.step(int(policy(s)))
            returns[i] += r
            done = terminated or truncated
    return returns.mean(), returns.std(), returns
