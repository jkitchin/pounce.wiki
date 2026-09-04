"""Does *sharpness* actually drive multistart's failure here?

Not directly.  The hit probability is P(s0 > s_b), and s0's distribution is
fixed by the sampler.  Sharpness enters only through s_b: a wide well reaches
back toward u = 0 and puts its barrier close to the origin, so a start needs
only a small soft-mode overlap; a narrow well pushes the barrier out.

Sweeping the well width sigma_s at fixed depth and position shows the whole
chain: wider well -> lower barrier -> higher hit rate.  It also shows the
limit: past sigma_s ~ 0.16 the well's tail swallows the broad minimum and
there is only one minimum left.
"""

from __future__ import annotations

import json

import numpy as np

from landscape import TwoMinima
from theory import hit_probability, soft_mode_barrier


def two_minima_survive(P):
    """Do two minima still exist?

    A wide well tilts the origin, so "grad(0) = 0" is the wrong test -- the
    broad minimum merely *moves*.  The right test is that a barrier separates
    them: solve from just inside the broad side and confirm the solve stays
    there rather than sliding into the well.
    """
    import pounce
    s_b, _ = soft_mode_barrier(P)
    r = pounce.minimize(P.fun, 0.5 * s_b * P.phi1, jac=P.jac, hess=P.hess,
                        bounds=P.bounds)
    lam = float(np.linalg.eigvalsh(P.hess(r.x))[0])
    ok = s_b > 1e-6 and r.fun > -1.0 and lam > 0
    return ok, float(P.amp(r.x)), lam


def main():
    rows = []
    print(f"{'sigma_s':>8} {'curv at sharp':>14} {'s_b':>7} "
          f"{'p(n=200)':>11} {'p(n=1000)':>11} {'starts n=1000':>15} {'2 minima?':>10}")
    for sigma_s in (0.04, 0.06, 0.08, 0.10, 0.12, 0.13, 0.135, 0.16, 0.25):
        P = TwoMinima(n=200, sigma_s=sigma_s)
        ok, gnorm, lam = two_minima_survive(P)
        s_b, _ = soft_mode_barrier(P)
        curv = float(np.linalg.eigvalsh(P.hess(P.u_sharp))[0])
        r200 = hit_probability(P)
        r1000 = hit_probability(TwoMinima(n=1000, sigma_s=sigma_s))
        rows.append({"sigma_s": sigma_s, "s_barrier": s_b, "curv_sharp": curv,
                     "p200": r200["p_clt"], "p1000": r1000["p_clt"],
                     "two_minima": ok, "s_broad": gnorm, "lam_broad": lam})
        print(f"{sigma_s:8.2f} {curv:14.3f} {s_b:7.3f} {r200['p_clt']:11.2e} "
              f"{r1000['p_clt']:11.2e} {1/r1000['p_clt']:15.2e} "
              f"{'yes' if ok else 'NO -- one':>10}")
    with open("sharpness.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    print("\nNote: s_b (and so the hit rate) is set by the well's *width*, not")
    print("its depth or its curvature at the bottom.  Sharpness matters because")
    print("a narrow well cannot reach back toward the incumbent solution.")


if __name__ == "__main__":
    main()
