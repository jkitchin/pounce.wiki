"""Calibrate the one-parameter model of multistart's hit rate.

The model is  P(hit) = P(s0 > s_eff),  s0 = <u0, phi_1> ~ N(0, h/3).

The *geometric* threshold -- the barrier s_b on the soft-mode slice -- is a
slight over-estimate: a rough start is not confined to that slice, and the
extra directions give the solver room to round the barrier.  So starts with
s0 a little below s_b sometimes still land in the sharp basin.

Here s_eff is fitted by maximum likelihood to directly measured hit counts at
several n, and the fit is then used for extrapolation.  Everything about the
exponential scaling comes from std(s0) = sqrt(h/3); only the prefactor is fit.
"""

from __future__ import annotations

import json

import numpy as np
import pounce
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from landscape import TwoMinima
from theory import soft_mode_barrier

PLAN = ((20, 2000), (35, 3000), (60, 3000), (100, 5000), (150, 6000), (200, 5000))


def measure(n, N, seed=0):
    P = TwoMinima(n=n)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(N):
        r = pounce.minimize(P.fun, rng.uniform(-1.0, 1.0, n), jac=P.jac,
                            hess=P.hess, bounds=P.bounds)
        hits += r.fun < -1.0
    return hits


def nll(s_eff, data):
    """Negative log-likelihood of the counts under threshold s_eff."""
    tot = 0.0
    for n, N, k in data:
        sigma = np.sqrt(1.0 / (3.0 * (n + 1)))
        p = float(np.clip(norm.sf(s_eff / sigma), 1e-300, 1 - 1e-12))
        tot -= k * np.log(p) + (N - k) * np.log1p(-p)
    return tot


def main():
    data = []
    print(f"{'n':>6} {'hits':>6} {'starts':>8} {'rate':>10} "
          f"{'s_eff (this n)':>15}")
    for n, N in PLAN:
        k = measure(n, N)
        sigma = np.sqrt(1.0 / (3.0 * (n + 1)))
        se = sigma * norm.isf(k / N) if k else float("nan")
        data.append((n, N, int(k)))
        print(f"{n:6d} {k:6d} {N:8d} {k/N:10.2e} {se:15.4f}")

    fit_all = minimize_scalar(nll, bounds=(0.05, 0.35), args=(data,),
                              method="bounded").x
    big = [d for d in data if d[0] >= 60]
    fit_big = minimize_scalar(nll, bounds=(0.05, 0.35), args=(big,),
                              method="bounded").x
    s_b, _ = soft_mode_barrier(TwoMinima(n=200))
    print(f"\ngeometric barrier on the slice      s_b     = {s_b:.4f}")
    print(f"MLE effective threshold (all n)     s_eff   = {fit_all:.4f}")
    print(f"MLE effective threshold (n >= 60)   s_eff   = {fit_big:.4f}   <- used")

    print(f"\n{'n':>7} {'p (calibrated)':>17} {'starts needed':>16} "
          f"{'p (geometric)':>16}")
    rows = []
    for n in (100, 200, 500, 1000, 2000, 5000, 10000):
        sigma = np.sqrt(1.0 / (3.0 * (n + 1)))
        p = float(norm.sf(fit_big / sigma))
        pg = float(norm.sf(s_b / sigma))
        rows.append({"n": n, "p_cal": p, "p_geom": pg,
                     "starts": (1 / p) if p else float("inf")})
        print(f"{n:7d} {p:17.2e} {1/p:16.2e} {pg:16.2e}")

    with open("calibration.json", "w") as fh:
        json.dump({"data": data, "s_barrier": s_b, "s_eff_all": fit_all,
                   "s_eff": fit_big, "extrapolation": rows}, fh, indent=1)
    print("\nwrote calibration.json")


if __name__ == "__main__":
    main()
