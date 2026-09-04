"""Map the basins in the two coordinates that matter, and locate the samplers.

Reduced coordinates for a point u:
    s   = <u, phi_1>          amplitude in the soft mode
    rho = ||u - s phi_1||     everything else ("roughness")

A local solve is run from u0 = s * phi_1 + rho * v for a fixed unit rough
direction v, and the basin it lands in is recorded.  Then the two samplers
are projected into the same plane:
    uniform box       u_i ~ U(-1, 1)
    smooth (K modes)  u = sum_{j<=K} c_j phi_j,  c_j ~ U(-1, 1)
"""

from __future__ import annotations

import numpy as np
import pounce

from landscape import TwoMinima
from informed import modes


def rough_direction(P, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(P.n)
    v -= (P.g @ v) * P.phi1
    return v / np.sqrt(P.h * v @ v)


def map_basins(P, ss, rhos, seed=0):
    v = rough_direction(P, seed)
    grid = np.zeros((len(rhos), len(ss)))
    for i, rho in enumerate(rhos):
        for j, s in enumerate(ss):
            r = pounce.minimize(P.fun, s * P.phi1 + rho * v,
                                jac=P.jac, hess=P.hess, bounds=P.bounds)
            grid[i, j] = 1.0 if r.fun < -1.0 else 0.0
    return grid


def sample_cloud(P, kind, n_draws=600, K=3, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        U = rng.uniform(-1.0, 1.0, (P.n, n_draws))
    else:
        U = modes(P, K) @ rng.uniform(-1.0, 1.0, (K, n_draws))
    s = P.g @ U
    rho = np.sqrt(np.maximum(P.h * (U * U).sum(0) - s * s, 0.0))
    return s, rho


def main():
    P = TwoMinima(n=200)
    ss = np.linspace(-0.05, 0.65, 57)
    rhos = np.linspace(0.0, 2.4, 41)
    grid = map_basins(P, ss, rhos)
    su, ru = sample_cloud(P, "uniform")
    sk, rk = sample_cloud(P, "smooth", K=3)
    np.savez("basin_map.npz", ss=ss, rhos=rhos, grid=grid,
             s_uniform=su, rho_uniform=ru, s_smooth=sk, rho_smooth=rk)
    print(f"sharp basin covers {grid.mean():.1%} of the mapped rectangle")
    print(f"uniform  starts: s = {su.mean():+.4f} +/- {su.std():.4f}, "
          f"rho = {ru.mean():.3f} +/- {ru.std():.3f}")
    print(f"smooth   starts: s = {sk.mean():+.4f} +/- {sk.std():.4f}, "
          f"rho = {rk.mean():.3f} +/- {rk.std():.3f}")


if __name__ == "__main__":
    main()
