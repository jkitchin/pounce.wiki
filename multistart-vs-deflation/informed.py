"""Multistart is not broken -- uninformed sampling is.

The sharp basin is essentially {<u0, phi_1> > s_b}.  Uniform box sampling
puts <u0, phi_1> ~ N(0, h/3), whose spread vanishes as the grid refines, so
the hit rate decays exponentially in n.  Sample instead from the K softest
modes,

    u0 = sum_{j=1..K} c_j phi_j,   c_j ~ U(-1, 1),

and <u0, phi_1> = c_1 has spread 1/sqrt(3) *for every n*.  The hit rate then
stops depending on n at all: the sampler is aligned with the direction that
decides the outcome.

Two sweeps:
  1. hit rate vs K at fixed n  -- extra rough modes only slowly erode it
  2. hit rate vs n at fixed K  -- flat, next to uniform sampling's collapse
"""

from __future__ import annotations

import json

import numpy as np
import pounce

from landscape import TwoMinima
from theory import hit_probability, soft_mode_barrier


def modes(P, K):
    """First K sine modes, L2-orthonormal, as columns of an (n, K) array."""
    M = np.stack([np.sqrt(2.0) * np.sin(k * np.pi * P.x)
                  for k in range(1, K + 1)], axis=1)
    return M / np.sqrt(P.h * (M * M).sum(axis=0))


def hit_rate(P, K, n_starts, seed=0):
    rng = np.random.default_rng(seed)
    M = modes(P, K)
    hits = 0
    for _ in range(n_starts):
        u0 = M @ rng.uniform(-1.0, 1.0, K)
        r = pounce.minimize(P.fun, u0, jac=P.jac, hess=P.hess, bounds=P.bounds)
        hits += bool(P.fun(r.x) < -1.0)
    return int(hits)


def main():
    out = {}
    P = TwoMinima(n=200)
    s_b, _ = soft_mode_barrier(P)
    p1 = (1.0 - s_b) / 2.0        # P(c_1 > s_b) for c_1 ~ U(-1, 1)
    print(f"soft-mode barrier s_b = {s_b:.3f};  P(c_1 > s_b) = {p1:.3f}\n")

    print("1. hit rate vs number of sampled modes K   (n = 200)")
    rows = []
    for K, N in ((1, 300), (2, 300), (3, 300), (5, 300), (10, 300), (25, 300)):
        h = hit_rate(P, K, N)
        rows.append({"K": K, "hits": h, "starts": N, "rate": h / N})
        print(f"   K={K:3d}   {h:4d}/{N}  = {h/N:6.3f}")
    out["vs_K"] = rows
    print(f"   (K=1 ceiling is P(c_1 > s_b) = {p1:.3f}; higher K adds rough\n"
          f"    content that occasionally derails the solve)\n")

    print("2. hit rate vs n at fixed K = 3, next to uniform box sampling")
    rows = []
    print(f"   {'n':>6} {'smooth K=3':>12} {'uniform (obs)':>15} {'uniform (theory)':>18}")
    for n in (20, 60, 200, 500, 1000):
        Q = TwoMinima(n=n)
        N = 200 if n <= 200 else 60
        h = hit_rate(Q, 3, N)
        th = hit_probability(Q)
        rng = np.random.default_rng(7)
        uh = int(sum(bool(pounce.minimize(Q.fun, rng.uniform(-1, 1, n),
                                          jac=Q.jac, hess=Q.hess,
                                          bounds=Q.bounds).fun < -1.0)
                     for _ in range(N)))
        rows.append({"n": n, "smooth_hits": h, "uniform_hits": uh,
                     "starts": N, "smooth_rate": h / N,
                     "uniform_p_theory": th["p_clt"]})
        print(f"   {n:6d} {h:7d}/{N:<4d} {uh:10d}/{N:<4d} {th['p_clt']:18.2e}")
    out["vs_n"] = rows

    with open("informed.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote informed.json")


if __name__ == "__main__":
    main()
