"""Is deflation actually the best of pounce's six find_minima strategies here?

The comparison in the main page gave the repulsion methods an L2-scaled pole
or bump but left basinhopping's step and mlsl's gamma at their defaults, which
is not a fair fight.  This script tunes the one relevant scale knob of every
method over a wide range and reports each method's *best* result, plus how
wide the window of working values is -- a method that only works for a narrow
band of a knob you have to guess is worse in practice than one that does not.

Knobs, all expressed in the L2 (function-space) norm where that is meaningful:
    deflation    length   pole radius
    flooding     sigma    bump width
    tunneling    length   pole radius
    basinhopping step     perturbation size (coefficient space -- see below)
    mlsl         gamma    reduced-distance scale
    multistart   sobol    low-discrepancy sampling on/off
"""

from __future__ import annotations

import json
import time

import numpy as np
import pounce

from landscape import TwoMinima
from theory import soft_mode_barrier

SEEDS = (0, 1, 2, 3, 4)
BUDGET = 40


def trial(P, method, strategy_kw, seed, budget=BUDGET):
    t = time.time()
    r = pounce.find_minima(
        P.fun, P.u_broad, method=method, jac=P.jac, hess=P.hess,
        bounds=P.bounds, n_minima=2, max_solves=budget, patience=budget,
        dedup=1e-3, distance=lambda a, b: P.l2(a, b), seed=seed,
        strategy_kw=dict(strategy_kw))
    hit = any(P.l2(x, P.u_sharp) < 2e-2 for x in r.minima)
    return bool(hit), r.n_solves, time.time() - t


def scan(P, method, knob, values, to_kw, label):
    """Sweep one knob; return per-value hit counts and mean solves."""
    print(f"\n{method}  ({label})")
    print(f"  {knob:>10} {'hits/5':>8} {'mean solves':>12} {'mean s':>8}")
    rows = []
    for v in values:
        res = [trial(P, method, to_kw(v), s) for s in SEEDS]
        hits = sum(r[0] for r in res)
        rows.append({"value": float(v), "hits": hits,
                     "solves": float(np.mean([r[1] for r in res])),
                     "seconds": float(np.mean([r[2] for r in res]))})
        print(f"  {v:10.3g} {hits:8d} {np.mean([r[1] for r in res]):12.1f} "
              f"{np.mean([r[2] for r in res]):8.2f}")
    return rows


def mlsl_radius_diagnostic():
    """MLSL's clustering radius vs the typical distance between samples."""
    print("\nMLSL reduced-distance rule, gamma = 2 (default), pool N = 100:")
    print(f"  {'n':>6} {'(logN/N)^(1/n)':>16} {'radius':>10} "
          f"{'typical pair distance':>23} {'ratio':>8}")
    out = []
    for n in (2, 5, 20, 60, 200, 1000):
        Ne = 100
        shrink = (np.log(Ne) / Ne) ** (1.0 / n)
        radius = 2.0 * np.sqrt(n) * shrink
        typical = np.sqrt(n / 6.0)      # E|a-b| for two uniform points, scaled
        out.append({"n": n, "shrink": shrink, "radius": radius,
                    "typical": typical, "ratio": radius / typical})
        print(f"  {n:6d} {shrink:16.4f} {radius:10.2f} {typical:23.2f} "
              f"{radius/typical:8.2f}")
    print("  ratio > 1 means every fresh sample is 'near' a known minimum")
    print("  and is filtered out, so no local solve ever fires.")
    return out


def main():
    P = TwoMinima(n=200)
    s_b, _ = soft_mode_barrier(P)
    inv_h = 1.0 / np.sqrt(P.h)
    print(f"n = {P.n}, barrier s_b = {s_b:.3f}, budget {BUDGET} solves, "
          f"{len(SEEDS)} seeds")

    radii = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]
    out = {}
    out["deflation"] = scan(P, "deflation", "length (L2)", radii,
                            lambda v: {"length": v * inv_h}, "pole radius")
    out["flooding"] = scan(P, "flooding", "sigma (L2)", radii,
                           lambda v: {"sigma": v * inv_h}, "bump width")
    out["tunneling"] = scan(P, "tunneling", "length (L2)", [0.1, 0.2, 0.5],
                            lambda v: {"length": v * inv_h},
                            "pole radius; FD gradients, so slow")
    out["basinhopping"] = scan(
        P, "basinhopping", "step", [0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        lambda v: {"step": v},
        f"coefficient-space step; implied std(s0) = step*sqrt(h) = step*{np.sqrt(P.h):.4f}")
    out["mlsl"] = scan(P, "mlsl", "gamma", [0.02, 0.05, 0.1, 0.25, 0.5, 2.0],
                       lambda v: {"gamma": v}, "reduced-distance scale")
    out["multistart"] = scan(P, "multistart", "sobol", [0, 1],
                             lambda v: {"sobol": bool(v)}, "low-discrepancy on/off")
    out["mlsl_radius"] = mlsl_radius_diagnostic()

    with open("methods.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote methods.json")


if __name__ == "__main__":
    main()
