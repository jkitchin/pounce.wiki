"""A large-scale landscape with exactly two minima: one broad, one sharp.

The variables are the interior nodal values of a field ``u(x)`` on ``[0, 1]``
with ``u(0) = u(1) = 0``, discretised on ``n`` interior points, ``h = 1/(n+1)``.

    f(u) = S(u) + W(u)

``S`` is the Dirichlet (smoothness) energy

    S(u) = 1/2 * integral_0^1 u'(x)^2 dx  ~=  1/2 * u^T A u,
    A = (1/h) * tridiag(-1, 2, -1),

whose eigenvectors are the sine modes ``phi_k = sqrt(2) sin(k pi x)``, with
``S(phi_k) = k^2 pi^2 / 2``.  It is a *broad valley*: the smooth mode ``phi_1``
costs ``pi^2/2`` per unit L2 amplitude, the roughest mode costs ``O(n^2)`` more.
Its minimum is ``u = 0``.

``W`` digs a single narrow, deep well at ``u* = a * phi_1``:

    W(u) = -D exp( -(s - a)^2 / (2 sigma_s^2) - ||u - s phi_1||^2 / (2 sigma_r^2) )
    s = <u, phi_1>,   <v, w> = h sum v_i w_i   (the L2 inner product)

``sigma_s`` is the width along the soft mode, ``sigma_r`` the width in the other
``n-1`` (stiff) directions.  With ``sigma_r << sigma_s`` the well is a slot: to
feel it at all, a point must be a *smooth* field of very nearly the right shape.

Everything is written in the L2 norm, so refining the grid is the same problem
at higher resolution -- the geometry does not drift with ``n``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TwoMinima:
    n: int = 500
    a: float = 0.5          # L2 amplitude of the sharp solution
    D: float = 5.0          # depth of the sharp well
    sigma_s: float = 0.10   # well width along the soft mode phi_1
    sigma_r: float = 0.02   # well width in every other direction
    ub: float = 1.0         # box bound on each nodal value

    # ---------------------------------------------------------------- setup
    @property
    def h(self) -> float:
        return 1.0 / (self.n + 1)

    @property
    def x(self) -> np.ndarray:
        """Interior grid points."""
        return np.arange(1, self.n + 1) * self.h

    @property
    def phi1(self) -> np.ndarray:
        """Softest mode, normalised so that <phi1, phi1> = 1 in L2."""
        v = np.sqrt(2.0) * np.sin(np.pi * self.x)
        return v / np.sqrt(self.h * v @ v)

    @property
    def g(self) -> np.ndarray:
        """Row vector with s = g . u, i.e. g = h * phi1."""
        return self.h * self.phi1

    @property
    def u_broad(self) -> np.ndarray:
        return np.zeros(self.n)

    @property
    def u_sharp(self) -> np.ndarray:
        return self.a * self.phi1

    @property
    def bounds(self):
        return [(-self.ub, self.ub)] * self.n

    def stiffness(self) -> np.ndarray:
        n, h = self.n, self.h
        A = np.zeros((n, n))
        np.fill_diagonal(A, 2.0 / h)
        idx = np.arange(n - 1)
        A[idx, idx + 1] = -1.0 / h
        A[idx + 1, idx] = -1.0 / h
        return A

    # ------------------------------------------------------------ objective
    def _Q(self, u):
        """Well exponent Q(u) >= 0, plus its gradient and Hessian."""
        h, g = self.h, self.g
        s = float(g @ u)
        ss, sr = self.sigma_s**2, self.sigma_r**2
        perp = h * (u @ u) - s * s          # ||u - s phi1||^2 in L2
        Q = (s - self.a) ** 2 / (2 * ss) + perp / (2 * sr)
        dQ = (s - self.a) / ss * g + (h * u - s * g) / sr
        return Q, dQ, s

    def fun(self, u):
        u = np.asarray(u, float)
        A = self._A
        Q, _, _ = self._Q(u)
        return 0.5 * float(u @ (A @ u)) - self.D * np.exp(-Q)

    def jac(self, u):
        u = np.asarray(u, float)
        Q, dQ, _ = self._Q(u)
        return self._A @ u + self.D * np.exp(-Q) * dQ

    def hess(self, u):
        u = np.asarray(u, float)
        h, g = self.h, self.g
        ss, sr = self.sigma_s**2, self.sigma_r**2
        Q, dQ, _ = self._Q(u)
        ggT = np.outer(g, g)
        d2Q = ggT / ss + (h * np.eye(self.n) - ggT) / sr
        w = self.D * np.exp(-Q)
        return self._A + w * (d2Q - np.outer(dQ, dQ))

    # -------------------------------------------------------------- helpers
    def __post_init__(self):
        object.__setattr__(self, "_A", self.stiffness())

    def l2(self, u, v=None) -> float:
        """L2 norm of u (or of u - v)."""
        d = np.asarray(u, float) if v is None else np.asarray(u, float) - np.asarray(v, float)
        return float(np.sqrt(self.h * (d @ d)))

    def amp(self, u) -> float:
        """Amplitude along the soft mode, s = <u, phi1>."""
        return float(self.g @ np.asarray(u, float))

    def roughness(self, u) -> float:
        """L2 norm of the component orthogonal to phi1."""
        u = np.asarray(u, float)
        s = self.amp(u)
        return float(np.sqrt(max(self.h * (u @ u) - s * s, 0.0)))

    def soft_mode_profile(self, s):
        """f restricted to u = s * phi1 -- the 1-D slice through both minima."""
        s = np.asarray(s, float)
        return 0.5 * np.pi**2 * s**2 - self.D * np.exp(-((s - self.a) ** 2) / (2 * self.sigma_s**2))
