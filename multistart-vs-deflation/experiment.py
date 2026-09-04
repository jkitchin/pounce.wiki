"""Multistart vs deflation on a large NLP with one broad and one sharp minimum.

Runs five experiments and writes results.json:

  A  headline    n = 1000, multistart (200 starts) vs deflation
  B  brute force n = 200, multistart with a 5000-start budget
  C  sweep       n = 2 .. 1000, both methods, several seeds
  D  methods     all six find_minima methods on the same problem
  E  measure     the sharp basin's share of a uniform start, exactly
"""

from __future__ import annotations

import json
import time

import numpy as np
import pounce
from landscape import TwoMinima
from theory import calibrated_threshold, hit_probability

SEEDS = (0, 1, 2, 3, 4)
POLE = 0.2          # deflation pole length, in L2 units


def searcher(P, method, *, budget, seed, n_minima=2, **kw):
    """find_minima on P, with all lengths measured in the L2 norm.

    The default metrics are Euclidean on the coefficient vector, which on a
    grid problem shrinks like sqrt(h): the same physical field looks
    "closer" the finer you discretise.  Passing an L2 distance and an L2
    pole length keeps the search geometry fixed as n grows.
    """
    strategy_kw = dict(kw)
    if method in ("deflation", "tunneling"):
        strategy_kw.setdefault("length", POLE / np.sqrt(P.h))
    if method == "flooding":
        strategy_kw.setdefault("sigma", POLE / np.sqrt(P.h))
    t = time.time()
    r = pounce.find_minima(
        P.fun, P.u_broad, method=method, jac=P.jac, hess=P.hess,
        bounds=P.bounds, n_minima=n_minima, max_solves=budget,
        patience=budget, dedup=1e-3, distance=lambda a, b: P.l2(a, b),
        seed=seed, strategy_kw=strategy_kw,
    )
    found_sharp = any(P.l2(x, P.u_sharp) < 1e-2 for x in r.minima)
    return {
        "method": method, "n": P.n, "seed": seed,
        "n_minima": len(r.minima), "n_solves": r.n_solves,
        "status": r.status, "seconds": round(time.time() - t, 2),
        "found_sharp": bool(found_sharp),
        "values": [round(v, 6) for v in r.values],
        "amplitudes": [round(P.amp(x), 5) for x in r.minima],
    }


def main():
    out = {}

    # ---------------------------------------------------------------- A
    print("=" * 72, "\nA. headline, n = 1000\n", "=" * 72, sep="")
    P = TwoMinima(n=1000)
    out["A"] = [
        searcher(P, "multistart", budget=200, seed=0),
        searcher(P, "deflation", budget=20, seed=0),
    ]
    for r in out["A"]:
        print(f"  {r['method']:11s} {r['n_solves']:5d} solves  "
              f"{r['n_minima']} minima  sharp={r['found_sharp']}  "
              f"{r['seconds']:6.1f}s  values={r['values']}")

    # ---------------------------------------------------------------- B
    print("\n" + "=" * 72, "\nB. brute-force multistart, n = 200, 5000 starts\n",
          "=" * 72, sep="")
    P = TwoMinima(n=200)
    out["B"] = searcher(P, "multistart", budget=5000, seed=0)
    print(f"  {out['B']['n_solves']} solves, {out['B']['n_minima']} minima, "
          f"sharp={out['B']['found_sharp']}, {out['B']['seconds']}s")

    # ---------------------------------------------------------------- C
    print("\n" + "=" * 72, "\nC. dimension sweep\n", "=" * 72, sep="")
    ns = [2, 3, 5, 8, 12, 20, 35, 60, 100, 200, 500, 1000]
    sweep = []
    print(f"  {'n':>5} {'ms hits/5':>10} {'ms solves':>10} "
          f"{'defl hits/5':>12} {'defl solves':>12} {'p(hit)/start':>13}")
    for n in ns:
        P = TwoMinima(n=n)
        ms = [searcher(P, "multistart", budget=200, seed=s) for s in SEEDS]
        df = [searcher(P, "deflation", budget=20, seed=s) for s in SEEDS]
        rec = {
            "n": n,
            "ms_hits": sum(r["found_sharp"] for r in ms),
            "ms_solves": float(np.mean([r["n_solves"] for r in ms])),
            "ms_solves_to_hit": [
                r["n_solves"] for r in ms if r["found_sharp"]],
            "df_hits": sum(r["found_sharp"] for r in df),
            "df_solves": float(np.mean([r["n_solves"] for r in df])),
            "p_hit": hit_probability(P),
            "runs": ms + df,
        }
        sweep.append(rec)
        print(f"  {n:5d} {rec['ms_hits']:10d} {rec['ms_solves']:10.1f} "
              f"{rec['df_hits']:12d} {rec['df_solves']:12.1f} "
              f"{rec['p_hit']['p_clt']:13.2e}")
    out["C"] = sweep

    # ---------------------------------------------------------------- D
    print("\n" + "=" * 72, "\nD. all methods, n = 200\n", "=" * 72, sep="")
    P = TwoMinima(n=200)
    rows = []
    for method in ("deflation", "flooding", "tunneling", "multistart",
                   "mlsl", "basinhopping"):
        hits, solves = 0, []
        for s in SEEDS:
            r = searcher(P, method, budget=40, seed=s)
            hits += r["found_sharp"]
            solves.append(r["n_solves"])
        rows.append({"method": method, "hits": hits,
                     "solves": float(np.mean(solves))})
        print(f"  {method:13s} sharp found in {hits}/5 seeds, "
              f"mean {np.mean(solves):5.1f} solves")
    out["D"] = rows

    # ---------------------------------------------------------------- E
    print("\n" + "=" * 72,
          "\nE. hit probability of one uniform start\n", "=" * 72, sep="")
    s_eff = calibrated_threshold()
    out["E"] = []
    print(f"  calibrated threshold s_eff = {s_eff}  (None -> run calibrate.py)")
    print(f"  {'n':>6} {'std(s0)':>9} {'p geometric':>13} {'p calibrated':>14} "
          f"{'starts needed':>15}")
    for n in ns + [5000, 20000]:
        P = TwoMinima(n=n)
        g = hit_probability(P)
        c = hit_probability(P, s_eff) if s_eff else g
        out["E"].append({"geometric": g, "calibrated": c})
        print(f"  {n:6d} {g['std_s0']:9.4f} {g['p_clt']:13.2e} "
              f"{c['p_clt']:14.2e} {c['starts_needed']:15.2e}")

    with open("results.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
