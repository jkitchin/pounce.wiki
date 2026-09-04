"""Why uniform multistart misses the sharp minimum, quantitatively.

The empirical basin map (see basin_map.py) shows that the outcome of a local
solve is decided almost entirely by ONE number: the starting point's overlap
with the soft mode,

    s0 = <u0, phi_1>.

The solver contracts the stiff directions quickly, so roughness in the start
is forgiven (up to ||u0_perp|| ~ 2); what survives is s0.  The sharp basin is
essentially {s0 > s_b}, where s_b is the barrier on the soft-mode slice.

Now sample u0 uniformly from the box [-1, 1]^n.  Then

    s0 = sum_i h phi_1(x_i) u_i,     Var(s0) = h^2 sum_i phi_1^2 / 3 = h/3,

because h sum phi_1^2 = 1 by normalisation.  So std(s0) = sqrt(h/3) -> 0 as
the grid is refined: **a uniform random field is asymptotically orthogonal to
any fixed smooth shape.**  The hit probability is therefore

    p(n) = P(s0 > s_b) ~= Phi(-s_b sqrt(3(n+1)))            (CLT estimate)
    p(n) <= exp(-3 s_b^2 (n+1) / 2)                          (Chernoff bound;
                                                     u_i is sub-Gaussian
                                                     with proxy 1/3)

and multistart needs ~1/p starts.  This decays exponentially in n -- not
because the box is big (nobody covers a box), but because the *measure* of
the target basin under the sampler collapses.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

from landscape import TwoMinima


def soft_mode_barrier(P, hi=None):
    """Location and height of the barrier on the slice u = s * phi_1."""
    hi = P.a if hi is None else hi
    s = np.linspace(0.0, hi, 4001)
    f = np.array([P.fun(t * P.phi1) for t in s])
    i = int(np.argmax(f))
    return float(s[i]), float(f[i])


def calibrated_threshold(default=None):
    """s_eff fitted to measured hit counts by calibrate.py, if available."""
    try:
        with open("calibration.json") as fh:
            return float(json.load(fh)["s_eff"])
    except (OSError, KeyError, ValueError):
        return default


def hit_probability(P, s_threshold=None):
    """Chance one uniform start from the box lands in the sharp basin.

    ``s_threshold`` defaults to the geometric barrier on the soft-mode slice,
    which is a mild over-estimate; pass ``calibrated_threshold()`` for the
    value fitted to measured hit counts.
    """
    s_b, _ = soft_mode_barrier(P)
    if s_threshold is not None:
        s_b = float(s_threshold)
    sigma = np.sqrt(P.h / 3.0)                 # exact std of s0
    z = s_b / sigma
    clt = float(norm.sf(z))
    chernoff = float(np.exp(-0.5 * z * z))     # sub-Gaussian tail bound
    return {"n": P.n, "s_barrier": s_b, "std_s0": float(sigma), "z": float(z),
            "p_clt": clt, "p_bound": chernoff,
            "starts_needed": (1.0 / clt) if clt > 0 else float("inf")}


def check_variance(P, draws=20000, seed=0):
    """Confirm Var(s0) = h/3 by direct sampling."""
    rng = np.random.default_rng(seed)
    s = P.g @ rng.uniform(-1.0, 1.0, (P.n, draws))
    return float(np.std(s)), float(np.sqrt(P.h / 3.0)), float(np.abs(s).max())


if __name__ == "__main__":
    print(f"{'n':>6} {'s_barrier':>10} {'std(s0)':>9} {'z':>7} "
          f"{'p (CLT)':>11} {'p bound':>11} {'starts ~':>12}")
    for n in (2, 3, 5, 8, 12, 20, 35, 60, 100, 200, 500, 1000, 5000):
        r = hit_probability(TwoMinima(n=n))
        print(f"{n:6d} {r['s_barrier']:10.3f} {r['std_s0']:9.4f} {r['z']:7.2f} "
              f"{r['p_clt']:11.2e} {r['p_bound']:11.2e} {r['starts_needed']:12.2e}")
    print()
    for n in (20, 200, 1000):
        emp, exact, mx = check_variance(TwoMinima(n=n))
        print(f"n={n:5d}  std(s0): empirical {emp:.5f} vs sqrt(h/3) {exact:.5f}"
              f"   (max |s0| in 20000 draws: {mx:.4f})")
