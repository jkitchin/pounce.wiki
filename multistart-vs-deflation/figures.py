"""Figures for the multistart-vs-deflation demonstration."""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

from landscape import TwoMinima
from theory import soft_mode_barrier

mpl.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
})
BROAD, SHARP, MS, DF = "#4C72B0", "#C44E52", "#8C8C8C", "#55A868"


def fig_problem(P):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    rng = np.random.default_rng(0)
    u_rand = rng.uniform(-1, 1, P.n)
    ax[0].plot(P.x, u_rand, color=MS, lw=0.6, alpha=0.8,
               label=f"a uniform random start  (s={P.amp(u_rand):+.3f})")
    ax[0].plot(P.x, P.u_broad, color=BROAD, lw=2.2,
               label="broad minimum  $u=0$,  $f=0$")
    ax[0].plot(P.x, P.u_sharp, color=SHARP, lw=2.2,
               label=f"sharp minimum  $u=a\\varphi_1$,  $f={P.fun(P.u_sharp):.2f}$")
    ax[0].set_xlabel("$x$")
    ax[0].set_ylabel("$u(x)$")
    ax[0].set_title(f"(a) the two solutions  ($n={P.n}$ variables)")
    ax[0].legend(loc="upper right")

    s = np.linspace(-0.25, 0.85, 900)
    f = np.array([P.fun(t * P.phi1) for t in s])
    s_b, f_b = soft_mode_barrier(P)
    ax[1].plot(s, f, color="0.2", lw=1.6)
    ax[1].axhline(0, color="0.85", lw=0.6, zorder=0)
    ax[1].plot([0], [P.fun(P.u_broad)], "o", color=BROAD, ms=7, zorder=5)
    i = int(np.argmin(f))
    ax[1].plot([s[i]], [f[i]], "o", color=SHARP, ms=7, zorder=5)
    ax[1].plot([s_b], [f_b], "^", color="0.35", ms=6, zorder=5)
    ax[1].annotate("broad: soft and wide\n$f''=9.87$",
                   (0, 0), (-0.24, -1.5), color=BROAD,
                   arrowprops=dict(arrowstyle="-", color=BROAD, lw=0.7))
    ax[1].annotate("sharp: deep and stiff\n$f''=510$   (52$\\times$)",
                   (s[i], f[i]), (0.40, -2.3), color=SHARP,
                   arrowprops=dict(arrowstyle="-", color=SHARP, lw=0.7))
    ax[1].annotate(f"barrier $s_b={s_b:.3f}$", (s_b, f_b), (0.02, 1.1),
                   color="0.35", arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7))
    ax[1].set_xlabel(r"$s=\langle u,\varphi_1\rangle$   (soft-mode amplitude)")
    ax[1].set_ylabel("$f$")
    ax[1].set_title("(b) $f$ on the soft-mode slice $u=s\\,\\varphi_1$")
    ax[1].set_ylim(-4.4, 2.0)
    fig.savefig("figures/fig1_problem.png")
    plt.close(fig)


def fig_basins(P):
    d = np.load("basin_map.npz")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.contourf(d["ss"], d["rhos"], d["grid"], levels=[-0.5, 0.5, 1.5],
                colors=["#EAEEF5", "#F7DDDD"])
    ax.contour(d["ss"], d["rhos"], d["grid"], levels=[0.5],
               colors=[SHARP], linewidths=1.2)
    ax.scatter(d["s_uniform"], d["rho_uniform"], s=3, color=MS, alpha=0.5,
               label="uniform box starts", zorder=4)
    ax.scatter(d["s_smooth"], d["rho_smooth"], s=3, color=DF, alpha=0.5,
               label="smooth starts (3 modes)", zorder=4)
    ax.plot([0], [0], "o", color=BROAD, ms=7, zorder=6)
    ax.plot([P.a], [0], "o", color=SHARP, ms=7, zorder=6)
    ax.text(0.60, 1.75, "descends to\nthe sharp minimum", color=SHARP, ha="center")
    ax.text(0.02, 1.75, "descends to the broad minimum", color="#3A4A6B")
    ax.set_xlabel(r"$s=\langle u_0,\varphi_1\rangle$")
    ax.set_ylabel(r"$\rho=\|u_0-s\varphi_1\|$   (roughness)")
    ax.set_title(f"Where a local solve ends up  ($n={P.n}$)")
    ax.set_xlim(d["ss"].min(), d["ss"].max())
    ax.set_ylim(0, d["rhos"].max())
    ax.legend(loc="upper left")
    fig.savefig("figures/fig2_basins.png")
    plt.close(fig)


def p_hit(n, s_threshold):
    """Closed form: s0 ~ N(0, h/3) with h = 1/(n+1); the barrier is
    n-independent (0.208 for n >= 8), so no n x n matrix is needed here."""
    return norm.sf(s_threshold * np.sqrt(3.0 * (np.asarray(n, float) + 1.0)))


def fig_scaling(res):
    """(a) measured hit rate vs the calibrated model; (b) cost to find both."""
    cal = json.load(open("calibration.json"))
    s_b = cal["s_barrier"]
    s_eff = cal["s_eff"]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2))

    nn = np.logspace(np.log10(2), np.log10(3000), 400)
    ax[0].loglog(nn, p_hit(nn, s_b), color="0.65", lw=1.2, ls="--",
                 label=rf"geometric barrier  $s_b={s_b:.3f}$")
    ax[0].loglog(nn, p_hit(nn, s_eff), color=MS, lw=1.8,
                 label=rf"calibrated  $s_{{\rm eff}}={s_eff:.3f}$")
    # Poisson (Garwood) 1-sigma interval -- k is small at the largest n
    hit_n, hit_p, lo, hi = [], [], [], []
    for n, N, k in cal["data"]:
        if k == 0:
            continue
        hit_n.append(n)
        hit_p.append(k / N)
        lo.append(k / N - chi2.ppf(0.1587, 2 * k) / 2 / N)
        hi.append(chi2.ppf(0.8413, 2 * k + 2) / 2 / N - k / N)
    ax[0].errorbar(hit_n, hit_p, yerr=[lo, hi], fmt="o", color="0.15", ms=5,
                   lw=0, elinewidth=1.1, capsize=2,
                   label="measured (2000-6000 starts each)")
    for n, N, k in cal["data"]:
        if k == 0:                       # rule of three: 95% upper bound
            ax[0].errorbar([n], [3.0 / N], yerr=[[2.2 / N], [0]], fmt="v",
                           color="0.15", ms=6, lw=0, elinewidth=1.1,
                           label=f"0 hits in {N} starts (95% bound)")
    ax[0].set_xlabel("$n$ (variables)")
    ax[0].set_ylabel("P(one uniform start hits the sharp basin)")
    ax[0].set_title("(a) the hit rate is a measure, and it collapses")
    ax[0].set_ylim(1e-8, 3)
    ax[0].set_xlim(2, 3000)
    ax[0].legend(loc="lower left")

    nn2 = np.logspace(np.log10(2), np.log10(2000), 400)
    ax[1].loglog(nn2, 1.0 / p_hit(nn2, s_eff), color=MS, lw=1.8,
                 label="multistart: starts needed")
    sweep = res["C"]
    ax[1].loglog([r["n"] for r in sweep], [r["df_solves"] for r in sweep],
                 "o-", color=DF, lw=1.8, ms=5,
                 label="deflation: solves actually used")
    ax[1].axhline(1e4, color="0.8", lw=0.8, ls=":")
    ax[1].text(2.4, 1.5e4, "a generous real budget", color="0.55", fontsize=7.5)
    ax[1].annotate("$10^{22}$ starts\nat $n=1000$",
                   (1000, 1.0 / p_hit(1000.0, s_eff)), (150, 1e18),
                   color=MS, fontsize=8,
                   arrowprops=dict(arrowstyle="->", color=MS, lw=0.9))
    ax[1].set_xlabel("$n$ (variables)")
    ax[1].set_ylabel("local solves to find both minima")
    ax[1].set_title("(b) cost of finding the sharp minimum")
    ax[1].set_ylim(1, 1e26)
    ax[1].set_xlim(2, 2000)
    ax[1].legend(loc="upper left")
    fig.savefig("figures/fig3_scaling.png")
    plt.close(fig)


def fig_deflation(P, eta=1.0, ell=0.2):
    """The verified escape: pure mode 1, at radius (2 eta ell^2 / pi^2)^(1/4)."""
    s = np.linspace(-0.85, 0.85, 1400)
    s = s[np.abs(s) > 0.004]
    f = np.array([P.fun(t * P.phi1) for t in s])
    defl = f + eta * ell**2 / s**2
    s_b, _ = soft_mode_barrier(P)
    s_esc = (2 * eta * ell**2 / np.pi**2) ** 0.25

    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for first, m in ((True, s > 0), (False, s < 0)):
        ax.plot(s[m], f[m], color="0.25", lw=1.5,
                label="$f$  (original)" if first else None)
        ax.plot(s[m], defl[m], color=DF, lw=1.8,
                label=r"$f+\eta\ell^2/s^2$  (deflated at $u=0$)" if first else None)
    ax.axvline(s_b, color="0.7", lw=0.9, ls="--")
    ax.axvline(-s_esc, color=DF, lw=0.9, ls=":")
    ax.axvline(s_esc, color=DF, lw=0.9, ls=":")
    ax.axhline(0, color="0.9", lw=0.6, zorder=0)
    ax.plot([0], [0], "o", color=BROAD, ms=7, zorder=6)
    i = int(np.argmin(f))
    ax.plot([s[i]], [f[i]], "o", color=SHARP, ms=7, zorder=6)
    j = int(np.argmin(np.where(s > 0, defl, np.inf)))
    k = int(np.argmin(np.where(s < 0, defl, np.inf)))
    ax.plot([s[j]], [defl[j]], "*", color=DF, ms=13, zorder=6)
    ax.plot([s[k]], [defl[k]], "*", color=DF, ms=13, zorder=6)

    ax.text(s_b - 0.005, -4.55, f"barrier {s_b:.3f}", color="0.45",
            fontsize=7.5, ha="right")
    ax.text(s_esc + 0.015, -4.55, f"bare escape radius {s_esc:.3f}",
            color=DF, fontsize=7.5)
    ax.annotate("escapes right: the deflated minimum\nsits $inside$ the sharp well",
                (s[j] + 0.02, defl[j] + 0.15), (0.14, 3.6), color=DF,
                fontsize=7.5, ha="left",
                arrowprops=dict(arrowstyle="->", color=DF, lw=0.9,
                                connectionstyle="arc3,rad=0.3"))
    ax.annotate("escapes left: polish on $f$\nreturns to $u=0$; rejected, retry",
                (s[k], defl[k]), (-0.84, -3.0), color="0.45", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
    ax.set_xlabel(r"$s=\langle u,\varphi_1\rangle$")
    ax.set_ylabel("objective")
    ax.set_title("Deflation escapes along the softest mode\n"
                 "(verified: every other mode is exactly 0)")
    ax.set_ylim(-5.0, 5.5)
    ax.set_xlim(-0.88, 0.88)
    ax.legend(loc="upper left")
    fig.savefig("figures/fig4_deflation.png")
    plt.close(fig)


if __name__ == "__main__":
    P = TwoMinima(n=200)
    fig_problem(P)
    fig_deflation(P)
    fig_basins(P)
    fig_scaling(json.load(open("results.json")))
    print("wrote figures/")
