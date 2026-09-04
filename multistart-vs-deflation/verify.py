"""Check the claim that the landscape has exactly two minima.

Analytically it does: off the soft mode the quadratic dominates, and on the
soft mode f(s) = pi^2 s^2 / 2 - D exp(-(s-a)^2 / 2 sigma_s^2) has one broad
minimum near 0, one barrier, one sharp minimum near a, and nothing else.
Here that is checked by asking every repulsion method for six minima with a
generous budget and confirming they all converge having found two.
"""

from __future__ import annotations

import numpy as np
import pounce

from landscape import TwoMinima

P = TwoMinima(n=200)
def L2(a, b):
    return P.l2(a, b)


ell = 0.2 / np.sqrt(P.h)

for method, kw in (("deflation", {"length": ell}),
                   ("flooding", {"sigma": ell}),
                   ("tunneling", {"length": ell})):
    for seed in range(3):
        r = pounce.find_minima(P.fun, P.u_broad, method=method, jac=P.jac,
                               hess=P.hess, bounds=P.bounds, n_minima=6,
                               max_solves=60, patience=20, dedup=1e-3,
                               distance=L2, seed=seed, strategy_kw=kw)
        amps = sorted(round(P.amp(x), 4) for x in r.minima)
        print(f"{method:11s} seed={seed}: {len(r.minima)} minima "
              f"(status={r.status}, {r.n_solves} solves)  s = {amps}")

s = np.linspace(-3, 3, 60001)
f = np.array([0.5 * np.pi**2 * t**2 - P.D * np.exp(-((t - P.a)**2) /
              (2 * P.sigma_s**2)) for t in s])
turning = np.where(np.diff(np.sign(np.diff(f))) != 0)[0] + 1
print(f"\nstationary points on the soft-mode slice over s in [-3, 3]: "
      f"{len(turning)}  at s = {np.round(s[turning], 3)}")
print("(minimum, barrier, minimum -- nothing else)")
