"""Follow-ups to the method comparison.

1. Flooding's lower threshold.  Flooding raises its bump adaptively when the
   solver returns to a flooded basin (amp_bump, default x3), so it may escape
   with a bump too narrow for a static deflation pole of the same width.
2. Cost of the three working methods at n = 1000: solves *and* wall clock.
   Tunneling differentiates its merit function by finite differences, which
   costs O(n) extra evaluations per iteration -- cheap to ignore at n = 200,
   not at n = 1000.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pounce

from landscape import TwoMinima

SEEDS = (0, 1, 2, 3, 4)


def trial(P, method, kw, seed, budget):
    t = time.time()
    r = pounce.find_minima(
        P.fun, P.u_broad, method=method, jac=P.jac, hess=P.hess,
        bounds=P.bounds, n_minima=2, max_solves=budget, patience=budget,
        dedup=1e-3, distance=lambda a, b: P.l2(a, b), seed=seed,
        strategy_kw=dict(kw))
    return (any(P.l2(x, P.u_sharp) < 2e-2 for x in r.minima),
            r.n_solves, time.time() - t)


def main():
    out = {}
    P = TwoMinima(n=200)
    ih = 1.0 / np.sqrt(P.h)

    print("1. lower threshold: how narrow a pole/bump still escapes? (n=200)")
    print(f"   {'width (L2)':>11} {'deflation':>20} {'flooding':>20}")
    print(f"   {'':>11} {'hits/5':>8} {'solves':>11} {'hits/5':>8} {'solves':>11}")
    rows = []
    for w in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07):
        d = [trial(P, "deflation", {"length": w * ih}, s, 40) for s in SEEDS]
        f = [trial(P, "flooding", {"sigma": w * ih}, s, 40) for s in SEEDS]
        rows.append({"width": w,
                     "deflation_hits": sum(x[0] for x in d),
                     "deflation_solves": float(np.mean([x[1] for x in d])),
                     "flooding_hits": sum(x[0] for x in f),
                     "flooding_solves": float(np.mean([x[1] for x in f]))})
        print(f"   {w:11.3f} {sum(x[0] for x in d):8d} "
              f"{np.mean([x[1] for x in d]):11.1f} {sum(x[0] for x in f):8d} "
              f"{np.mean([x[1] for x in f]):11.1f}")
    out["threshold"] = rows

    print("\n2. cost at n = 1000 (3 seeds; tunneling 1 seed, it is slow)")
    Q = TwoMinima(n=1000)
    ihq = 1.0 / np.sqrt(Q.h)
    print(f"   {'method':>13} {'hits':>6} {'solves':>8} {'seconds':>9} {'s/solve':>9}")
    cost = []
    for method, kw, seeds in (("deflation", {"length": 0.2 * ihq}, SEEDS[:3]),
                              ("flooding", {"sigma": 0.2 * ihq}, SEEDS[:3]),
                              ("tunneling", {"length": 0.2 * ihq}, SEEDS[:1])):
        res = [trial(Q, method, kw, s, 20) for s in seeds]
        hits = sum(x[0] for x in res)
        sol = float(np.mean([x[1] for x in res]))
        sec = float(np.mean([x[2] for x in res]))
        cost.append({"method": method, "hits": hits, "of": len(seeds),
                     "solves": sol, "seconds": sec, "per_solve": sec / sol})
        print(f"   {method:>13} {hits:3d}/{len(seeds)} {sol:8.1f} {sec:9.1f} "
              f"{sec/sol:9.2f}")
    out["cost_n1000"] = cost

    with open("methods2.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote methods2.json")


if __name__ == "__main__":
    main()
