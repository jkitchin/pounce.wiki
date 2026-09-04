"""Deflation is not magic: the pole has to be sized in the problem's metric.

Pounce sizes repulsion widths as a fraction of each variable's bounds range,
measured in the Euclidean norm of the coefficient vector.  On a grid problem
that norm is the wrong one: the same physical field has

    ||u||_euclid = ||u||_L2 / sqrt(h),

so a pole of fixed coefficient-space radius shrinks like sqrt(h) in function
space.  Refine the grid and the deflation pole quietly becomes too weak to
push the solver out of the basin.

Escape radius on the soft mode (pole eta/r^2, soft-mode stiffness lambda):

    minimise  lambda s^2 / 2 + eta l^2 / s^2   ->   s* = (2 eta l^2 / lambda)^(1/4)

Deflation finds the sharp minimum exactly when s* clears the barrier s_b.
"""

from __future__ import annotations

import json

import numpy as np
import pounce

from landscape import TwoMinima
from theory import soft_mode_barrier

POLE = 0.2


def escape_radius(ell_l2, eta=1.0, lam=np.pi**2):
    return (2.0 * eta * ell_l2**2 / lam) ** 0.25


def run(P, length, distance):
    r = pounce.find_minima(
        P.fun, P.u_broad, method="deflation", jac=P.jac, hess=P.hess,
        bounds=P.bounds, n_minima=2, max_solves=20, patience=20, dedup=1e-3,
        distance=distance, seed=0,
        strategy_kw={} if length is None else {"length": length})
    return len(r.minima), r.n_solves


def main():
    s_b, _ = soft_mode_barrier(TwoMinima(n=200))
    rows = []
    print(f"barrier on the soft mode: s_b = {s_b:.3f}\n")
    print(f"{'n':>6} | {'default (coefficient) metric':^38} | "
          f"{'L2 metric':^30}")
    print(f"{'':>6} | {'pole l (L2)':>12} {'escape s*':>10} {'minima':>7} "
          f"{'solves':>6} | {'pole l':>7} {'escape s*':>10} {'minima':>7} {'solves':>6}")
    for n in (100, 200, 500, 1000):
        P = TwoMinima(n=n)
        ell_def = 0.1 * 2.0 * np.sqrt(P.h)        # 0.1 * range, converted to L2
        s_def = escape_radius(ell_def)
        m_def, k_def = run(P, None, None)
        s_l2 = escape_radius(POLE)
        m_l2, k_l2 = run(P, POLE / np.sqrt(P.h), lambda a, b: P.l2(a, b))
        rows.append({"n": n, "ell_default_l2": ell_def, "escape_default": s_def,
                     "minima_default": m_def, "solves_default": k_def,
                     "escape_l2": s_l2, "minima_l2": m_l2, "solves_l2": k_l2})
        print(f"{n:6d} | {ell_def:12.4f} {s_def:10.4f} {m_def:7d} {k_def:6d} | "
              f"{POLE:7.2f} {s_l2:10.4f} {m_l2:7d} {k_l2:6d}")
    print(f"\nThe default pole clears the barrier only if s* > {s_b:.3f}; it never does,")
    print("and it gets weaker as the grid is refined.  In the L2 metric s* is")
    print("grid-independent and clears the barrier at every n.")
    with open("metric.json", "w") as fh:
        json.dump({"s_barrier": s_b, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
