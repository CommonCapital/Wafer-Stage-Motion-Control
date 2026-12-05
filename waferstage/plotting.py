"""Matplotlib figures for runs, comparisons, loop shapes, Monte Carlo and the twin."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import lti  # noqa: E402

COLORS = {
    "PD": "#7f7f7f",
    "PID": "#bcbd22",
    "PD+FF": "#1f77b4",
    "PID+FF": "#17becf",
    "LQR+FF": "#d62728",
    "LQI": "#ff7f0e",
    "LQI+FF": "#9467bd",
}


def color(name: str, i: int = 0) -> str:
    return COLORS.get(name, f"C{i % 10}")


def save(fig, path, dpi: int = 130) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _length_unit(x):
    a = np.nanmax(np.abs(x)) if np.size(x) else 0.0
    for s, u in ((1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm")):
        if a >= s:
            return s, u
    return 1e-9, "nm"


def plot_response(res, title: str = "", axis: int = 0):
    """Position, tracking error and force of one simulation."""
    t = res.t * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    s, u = _length_unit(res.r[:, axis])
    ax[0].plot(t, res.r[:, axis] / s, "k--", lw=1.2, label="reference r")
    ax[0].plot(t, res.y[:, axis] / s, color="C0", lw=1.5, label="position y")
    ax[0].set_ylabel(f"position [{u}]")
    ax[0].legend(loc="lower right")
    e = res.e[:, axis]
    s, u = _length_unit(e)
    ax[1].plot(t, e / s, color="C3", lw=1.2)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel(f"error r − y [{u}]")
    ax[2].plot(t, res.u_cmd[:, axis], color="0.6", lw=1, label="commanded")
    ax[2].plot(t, res.u[:, axis], color="C2", lw=1.4, label="applied")
    for sgn in (-1, 1):
        ax[2].axhline(sgn * res.cfg.u_max, color="k", ls=":", lw=1)
    ax[2].set_ylabel("force [N]")
    ax[2].set_xlabel("time [ms]")
    ax[2].legend(loc="upper right")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_compare(results: dict, title: str = "", axis: int = 0):
    """|error| on a log scale and force for several controllers."""
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True)
    for i, (n, r) in enumerate(results.items()):
        c = color(n, i)
        ax[0].semilogy(r.t * 1e3, np.maximum(np.abs(r.e[:, axis]), 1e-13), color=c, lw=1.2, label=n)
        ax[1].plot(r.t * 1e3, r.u[:, axis], color=c, lw=1.2, label=n)
    ax[0].set_ylabel("|r − y| [m]")
    ax[0].set_ylim(1e-12, None)
    ax[0].legend(ncol=4, fontsize=8)
    any_r = next(iter(results.values()))
    for sgn in (-1, 1):
        ax[1].axhline(sgn * any_r.cfg.u_max, color="k", ls=":", lw=1)
    ax[1].set_ylabel("applied force [N]")
    ax[1].set_xlabel("time [ms]")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    ax[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_bode(plant, controllers: dict, Ts: float, delay: int = 0, f=None):
    """Plant frequency response, loop gain |L| and sensitivity |S| = |1/(1+L)|."""
    f = np.geomspace(1, 0.5 / Ts * 0.999, 1500) if f is None else f
    d = plant.discretize(Ts)
    P = lti.plant_ss(d.Ad, d.Bd, d.C, Ts)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    Pf = P.siso(f)
    ax[0].loglog(f, np.abs(Pf), "k")
    ax[0].set_title("plant |P(f)| (sampled)")
    ax[0].set_ylabel("[m/N]")
    for i, (n, c) in enumerate(controllers.items()):
        L = lti.loop_response(P, c.linear_ss(), f, delay)
        ax[1].loglog(f, np.abs(L), color=color(n, i), label=n)
        ax[2].loglog(f, 1 / np.abs(1 + L), color=color(n, i), label=n)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_title("loop gain |L|")
    ax[2].axhline(2, color="k", ls=":", lw=0.8)
    ax[2].text(f[0] * 1.2, 2.2, "|S| = 2 (6 dB)", fontsize=8)
    ax[2].set_title("sensitivity |S| = |1/(1+L)|")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("frequency [Hz]")
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def plot_mc(rows: list[dict], title: str = "", metric: str = "rms_error_move"):
    names = list(dict.fromkeys(r["controller"] for r in rows))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    data = []
    for n in names:
        rs = [r for r in rows if r["controller"] == n and r["stable"]]
        data.append(rs)
    ax[0].boxplot([[r[metric] for r in rs] or [np.nan] for rs in data], showfliers=True)
    ax[0].set_yscale("log")
    ax[0].set_ylabel(f"{metric} [m]")
    ax[1].boxplot([[r["overshoot_pct"] for r in rs] or [np.nan] for rs in data], showfliers=True)
    ax[1].axhline(5, color="r", ls="--", lw=1)
    ax[1].set_ylabel("overshoot [%]")
    ax[2].boxplot([[r["force_peak"] for r in rs] or [np.nan] for rs in data], showfliers=True)
    ax[2].set_ylabel("peak applied force [N]")
    for a in ax:
        a.set_xticks(range(1, len(names) + 1), names, rotation=30)
        a.grid(alpha=0.3, which="both")
    stab = [np.mean([r["stable"] for r in rows if r["controller"] == n]) for n in names]
    ax[0].set_title(title + "  (stable: " + ", ".join(f"{s:.0%}" for s in stab) + ")", fontsize=9)
    fig.tight_layout()
    return fig


def plot_sweeps(rows: list[dict], metric: str = "rms_error_move"):
    params = list(dict.fromkeys(r["param"] for r in rows))
    fig, ax = plt.subplots(1, len(params), figsize=(4.5 * len(params), 3.8), squeeze=False)
    for j, p in enumerate(params):
        a = ax[0, j]
        rs = [r for r in rows if r["param"] == p]
        for i, n in enumerate(dict.fromkeys(r["controller"] for r in rs)):
            sel = [r for r in rs if r["controller"] == n]
            x = [r["value"] for r in sel]
            y = [r[metric] if r["stable"] else np.nan for r in sel]
            a.semilogy(x, y, "o-", color=color(n, i), label=n)
            bad = [r["value"] for r in sel if not r["stable"]]
            if bad:
                a.plot(bad, [a.get_ylim()[1]] * len(bad), "x", color=color(n, i), ms=9)
        a.set_xlabel(p)
        a.set_ylabel(metric + " [m]")
        a.grid(alpha=0.3, which="both")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_scan_errors(traces: dict):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for i, ((n, v), tr) in enumerate(traces.items()):
        tt = (tr.t - tr.t[0]) * 1e3
        lab = f"{n}, {v * 1e3:.0f} mm/s"
        ax[0].plot(tt, tr.dx * 1e9, color=f"C{i % 10}", lw=1, label=lab)
        ax[1].plot(tt, tr.dy * 1e9, color=f"C{i % 10}", lw=1, label=lab)
    ax[0].set_title("scan-axis error during exposure")
    ax[1].set_title("cross-axis error during exposure")
    for a in ax:
        a.set_xlabel("time in exposure window [ms]")
        a.set_ylabel("error [nm]")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_jitter(rows: list[dict]):
    s = np.array([r["sigma_nm"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(s, [r["contrast_ratio"] for r in rows], "o-", label="simulated image contrast")
    ax[0].plot(
        s,
        [r["blur_factor_theory"] for r in rows],
        "k--",
        label=r"first harmonic $e^{-2\pi^2\sigma^2/p^2}$",
    )
    ax[0].set_ylabel("contrast / static contrast")
    ax[0].legend(fontsize=8)
    ax[1].plot(s, [r["cd_error_nm"] for r in rows], "o-", color="C3")
    ax[1].set_ylabel("CD error [nm]")
    for a in ax:
        a.set_xlabel("stage jitter σ (MSD) [nm]")
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig
