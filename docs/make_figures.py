"""README figures -> docs/images/*.png.

python docs/make_figures.py            (after experiments/run_studies.py and the
                                        Monte Carlo configs have written results/)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", module="control")

from waferstage import lti
from waferstage.metrics import summarize
from waferstage.model import make_controller
from waferstage.plants import RigidPlant, TwoAxisPlant, TwoMassPlant
from waferstage.plotting import color, plot_mc, plot_sweeps
from waferstage.runner import litho_available
from waferstage.simulate import SimConfig, simulate
from waferstage.trajectory import Quintic, Septic, Step
from waferstage.twin import scan_trace, time_average_image

IMG = ROOT / "docs" / "images"
RES = ROOT / "results"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 150,
    }
)


def save(fig, name):
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _bode_data(P, cs, Ts=1e-4, delay=0):
    f = np.geomspace(1, 4999, 2500)
    d = P.discretize(Ts)
    Ps = lti.plant_ss(d.Ad, d.Bd, d.C, Ts)
    return f, Ps, {n: lti.loop_response(Ps, c.linear_ss(), f, delay) for n, c in cs.items()}


def hero():
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3)
    # (a) the 10 mm move and the force it takes
    P = RigidPlant()
    q = Quintic(10e-3, 0.1)
    runs = {
        n: simulate(P, make_controller(n, P), q, SimConfig(t_end=0.16))
        for n in ("PD", "PD+FF", "LQI+FF")
    }
    a = fig.add_subplot(gs[0, 0])
    r = runs["PD+FF"]
    a.plot(r.t * 1e3, r.r[:, 0] * 1e3, "k", lw=2, label="reference (quintic)")
    a.plot(
        runs["PD"].t * 1e3,
        runs["PD"].y[:, 0] * 1e3,
        color=color("PD"),
        lw=1.5,
        ls="--",
        label="PD only: lags, then overshoots",
    )
    a.set_xlabel("time [ms]")
    a.set_ylabel("position [mm]")
    a.set_title("(a) 10 mm move in 100 ms, 5 kg stage")
    a.legend(fontsize=8, loc="lower right")
    b = fig.add_subplot(gs[0, 1])
    for n, rr in runs.items():
        b.semilogy(
            rr.t * 1e3, np.maximum(np.abs(rr.e[:, 0]), 1e-12), color=color(n), lw=1.3, label=n
        )
    b.set_ylim(1e-11, 1e-3)
    b.axhspan(1e-11, 1e-9, color="0.92", zorder=0)
    b.text(150, 2e-11, "< 1 nm", ha="right", fontsize=8, color="0.4")
    b.set_xlabel("time [ms]")
    b.set_ylabel("|tracking error| [m]")
    b.set_title("(b) feedforward: 234 µm → 0.8 nm RMS")
    b.legend(fontsize=8)
    # (c) flexible mode: loop gain with and without notch
    Pf = TwoMassPlant()
    cs = {
        "PD, no notch": make_controller("PD", Pf, notch=False),
        "PD + notch": make_controller("PD", Pf, notch=True),
        "LQR + Kalman, LTR": make_controller("LQR+FF", Pf),
    }
    f, Ps, L = _bode_data(Pf, cs)
    c = fig.add_subplot(gs[0, 2])
    for (n, Lf), col in zip(L.items(), ("#d62728", "#1f77b4", "#9467bd"), strict=True):
        c.loglog(f, np.abs(Lf), color=col, lw=1.3, label=n)
    c.axhline(1, color="k", lw=0.6)
    c.axvline(Pf.resonance_hz, color="0.5", ls=":", lw=1)
    c.text(Pf.resonance_hz * 1.08, 30, "178 Hz mode", fontsize=8, color="0.4")
    c.set_xlabel("frequency [Hz]")
    c.set_ylabel("|L(f)|")
    c.set_title("(c) flexible stage: notch keeps |L| < 1 at the mode")
    c.legend(fontsize=8, loc="lower left")
    # (d) Monte Carlo
    d = fig.add_subplot(gs[1, 0])
    mc = pd.read_csv(RES / "montecarlo" / "trials.csv")
    names = list(dict.fromkeys(mc.controller))
    data = [mc[(mc.controller == n) & mc.stable].rms_error_move * 1e6 for n in names]
    bp = d.boxplot(data, patch_artist=True, widths=0.6)
    for patch, n in zip(bp["boxes"], names, strict=True):
        patch.set_facecolor(color(n))
        patch.set_alpha(0.55)
    d.set_xticks(range(1, len(names) + 1), names)
    d.set_yscale("log")
    d.set_ylabel("RMS error during move [µm]")
    d.set_title("(d) 100 trials: mass/damping ±20 %, noise, delay")
    # (e) scan error during exposure
    e = fig.add_subplot(gs[1, 1])
    for n in ("PD+FF", "LQI+FF"):
        tr = scan_trace(0.1, n, noise=0.2e-9, white_force=0.005, seed=1)
        e.plot((tr.t - tr.t[0]) * 1e3, tr.dx * 1e9, color=color(n), lw=1, label=f"{n} (scan axis)")
    e.set_xlabel("time in 20 ms exposure window [ms]")
    e.set_ylabel("stage error [nm]")
    e.set_title("(e) error while one point is exposed")
    e.legend(fontsize=8)
    # (f) litho twin: blur vs jitter
    f_ = fig.add_subplot(gs[1, 2])
    jit = pd.read_csv(RES / "studies" / "twin_jitter.csv")
    f_.plot(jit.sigma_nm, jit.contrast_ratio, "o-", color="#2ca02c", label="simulated aerial image")
    s = np.linspace(0, 50, 200)
    f_.plot(
        s,
        np.exp(-2 * np.pi**2 * (s / 200) ** 2),
        "k--",
        lw=1,
        label=r"theory $e^{-2\pi^2\sigma^2/p^2}$",
    )
    f_.set_xlabel("stage jitter MSD σ [nm]")
    f_.set_ylabel("image contrast / static")
    f_.set_title("(f) 100 nm lines (193 nm, NA 0.85)")
    f_.legend(fontsize=8)
    for ax in fig.axes:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle(
        "Wafer-stage motion control: from force to nanometres to the printed image",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    save(fig, "hero.png")


def benchmark_step():
    P = RigidPlant()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    cases = [
        ("PD", {}, "PD"),
        ("PID", {"anti_windup": "none"}, "PID, no anti-windup"),
        ("PID", {"anti_windup": "conditional"}, "PID, conditional integration"),
        ("LQI", {}, "LQI"),
    ]
    cols = ["#7f7f7f", "#e377c2", "#bcbd22", "#ff7f0e"]
    for (n, o, lab), c in zip(cases, cols, strict=True):
        r = simulate(P, make_controller(n, P, **o), Step(1e-3), SimConfig(t_end=0.25))
        m = summarize(r)
        ax[0].plot(
            r.t * 1e3,
            r.y[:, 0] * 1e3,
            color=c,
            lw=1.5,
            label=f"{lab}: {m['overshoot_pct']:.1f} % OS",
        )
        ax[1].plot(r.t * 1e3, r.u[:, 0], color=c, lw=1.3)
        if n == "PID" and o["anti_windup"] == "none":
            ax[2].plot(r.t * 1e3, r.u_cmd[:, 0], color=c, lw=1.3, label=lab)
        if n == "PD":
            ax[2].plot(r.t * 1e3, r.u_cmd[:, 0], color=c, lw=1.3, label=lab)
    ax[0].axhline(1.05, color="r", ls=":", lw=1)
    ax[0].text(240, 1.06, "+5 %", ha="right", color="r", fontsize=8)
    ax[0].set_ylabel("position [mm]")
    ax[0].set_title("1 mm step (manual benchmark)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].set_ylabel("applied force [N]")
    ax[1].set_title("force saturates at ±50 N")
    ax[2].set_ylabel("commanded force [N]")
    ax[2].set_title("what the controller asks for")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("time [ms]")
        a.set_xlim(0, 250)
        a.grid(alpha=0.3)
    for s in (-1, 1):
        ax[1].axhline(50 * s, color="k", ls=":", lw=1)
    fig.tight_layout()
    save(fig, "benchmark_step.png")


def tracking():
    P = RigidPlant()
    q = Quintic(10e-3, 0.1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for n in ("PD", "PID", "LQI", "PD+FF", "PID+FF", "LQR+FF", "LQI+FF"):
        r = simulate(P, make_controller(n, P), q, SimConfig(t_end=0.16))
        ax[0].semilogy(
            r.t * 1e3, np.maximum(np.abs(r.e[:, 0]), 1e-12), color=color(n), lw=1.2, label=n
        )
        if n in ("PD", "PD+FF"):
            ax[1].plot(r.t * 1e3, r.u[:, 0], color=color(n), lw=1.4, label=n)
    t = np.linspace(0, 0.16, 2000)
    rr, rd, rdd = q(t)
    ax[1].plot(t * 1e3, 5 * rdd + 20 * rd, "k:", lw=1.2, label="m r'' + b r' (ideal)")
    ax[0].set_ylim(1e-11, 1e-3)
    ax[0].set_ylabel("|r − y| [m]")
    ax[0].set_title("tracking error, 10 mm quintic in 100 ms")
    ax[0].legend(ncol=2, fontsize=8)
    ax[1].set_ylabel("force [N]")
    ax[1].set_title("feedforward supplies the force before an error appears")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("time [ms]")
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "tracking.png")


def flexible_bode():
    Pf, Pr = TwoMassPlant(), RigidPlant()
    f = np.geomspace(1, 4999, 2500)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for P, lab, c in ((Pr, "rigid 5 kg", "0.5"), (Pf, "two-mass (wafer table)", "k")):
        d = P.discretize(1e-4)
        H = lti.plant_ss(d.Ad, d.Bd, d.C, 1e-4).siso(f)
        ax[0].loglog(f, np.abs(H), color=c, lw=1.4, label=lab)
    d = Pf.discretize(1e-4)
    Hm = lti.plant_ss(d.Ad, d.Bd, Pf.C_motor, 1e-4).siso(f)
    ax[0].loglog(f, np.abs(Hm), color="#1f77b4", lw=1, ls="--", label="motor side (collocated)")
    ax[0].set_ylabel("|P(f)| [m/N]")
    ax[0].set_title("plant: resonance 178 Hz, antiresonance 159 Hz")
    ax[0].legend(fontsize=8)
    cs = {
        "PD, no notch (unstable)": make_controller("PD", Pf, notch=False),
        "PD + notch": make_controller("PD", Pf, notch=True),
        "LQR + Kalman (no LTR)": make_controller("LQR+FF", Pf, w_input=0.0),
        "LQR + Kalman + LTR": make_controller("LQR+FF", Pf, w_input=1.0),
    }
    cols = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd"]
    f, Ps, L = _bode_data(Pf, cs)
    for (n, Lf), c in zip(L.items(), cols, strict=True):
        ax[1].loglog(f, np.abs(Lf), color=c, lw=1.2, label=n)
        ax[2].loglog(f, 1 / np.abs(1 + Lf), color=c, lw=1.2, label=n)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_title("loop gain |L|")
    ax[1].legend(fontsize=7.5, loc="lower left")
    ax[2].axhline(2, color="k", ls=":", lw=0.8)
    ax[2].set_title("sensitivity |S| = 1/|1+L|  (peak = 1/modulus margin)")
    for a in ax:
        a.set_xlabel("frequency [Hz]")
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "flexible_bode.png")


def flexible_moves():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    T = 0.12
    cases = [
        ("quintic, rigid FF", Quintic(10e-3, T), False, "#7f7f7f"),
        ("quintic, snap FF", Quintic(10e-3, T), True, "#ff7f0e"),
        ("septic, snap FF", Septic(10e-3, T), True, "#2ca02c"),
    ]
    for lab, ref, flex, c in cases:
        P = TwoMassPlant(ff_flexible=flex)
        r = simulate(P, make_controller("PD+FF", P, notch=True), ref, SimConfig(t_end=0.2))
        ax[0].semilogy(r.t * 1e3, np.maximum(np.abs(r.e[:, 0]), 1e-12), color=c, lw=1.2, label=lab)
        ax[1].plot(r.t * 1e3, r.u[:, 0], color=c, lw=1.2, label=lab)
    ax[0].axvline(T * 1e3, color="k", ls=":", lw=1)
    ax[0].set_ylim(1e-11, 1e-5)
    ax[0].set_ylabel("|r − y| (wafer table) [m]")
    ax[0].set_title("flexible stage, PD + notch + feedforward")
    ax[0].legend(fontsize=8)
    ax[1].set_ylabel("motor force [N]")
    ax[1].set_title("quintic: snap FF needs a 14 N one-sample pulse at each end")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("time [ms]")
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "flexible_moves.png")


def robustness():
    for cfg in ("montecarlo", "montecarlo_flexible"):
        rows = pd.read_csv(RES / cfg / "trials.csv").to_dict("records")
        title = "rigid stage" if cfg == "montecarlo" else "flexible stage (notch / LQG)"
        save(plot_mc(rows, title=title), f"{cfg}.png")
    sw = pd.read_csv(RES / "montecarlo" / "sweeps.csv").to_dict("records")
    save(plot_sweeps(sw), "sweeps.png")


def two_axis():
    P = TwoAxisPlant(RigidPlant(), RigidPlant(), ((1, 0.05), (0.05, 1)))
    refs = [Quintic(10e-3, 0.1), Quintic(-5e-3, 0.1)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for lab, n, o, c in (
        ("PD+FF, no decoupling", "PD+FF", {"decouple": False}, "#d62728"),
        ("PD+FF + static decoupling", "PD+FF", {"decouple": True}, "#1f77b4"),
        ("LQI+FF (coupled model)", "LQI+FF", {}, "#9467bd"),
    ):
        r = simulate(P, make_controller(n, P, **o), refs, SimConfig(t_end=0.16))
        for i in range(2):
            ax[i].semilogy(
                r.t * 1e3, np.maximum(np.abs(r.e[:, i]), 1e-12), color=c, lw=1.2, label=lab
            )
    ax[0].set_title("x: 10 mm move")
    ax[1].set_title("y: −5 mm move at the same time (5 % force cross-talk)")
    for a in ax:
        a.set_xlabel("time [ms]")
        a.set_ylabel("|error| [m]")
        a.set_ylim(1e-12, 1e-4)
        a.grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "two_axis.png")


def twin():
    if not litho_available():
        print("lithography model not installed: skipping twin figures")
        return
    from waferstage.twin import litho_setup

    S = litho_setup("line_space")
    g = S.grid
    I = S.imager.aerial(S.target, 0.0)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(400)
    z = (z - z.mean()) / z.std()
    fig = plt.figure(figsize=(14, 4.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5], wspace=0.35)
    x = (np.arange(I.shape[1]) - I.shape[1] / 2) * g.dx * 1e9
    cut = I.shape[0] // 2
    ax3 = fig.add_subplot(gs[3])
    for i, s in enumerate((0, 20, 40)):
        Ie = time_average_image(I, g.dx, s * 1e-9 * z, np.zeros_like(z))
        a = fig.add_subplot(gs[i])
        a.imshow(
            Ie[:, :120],
            cmap="inferno",
            vmin=0,
            vmax=I.max(),
            aspect="equal",
            extent=[x[0], x[119], 0, I.shape[0] * g.dx * 1e9],
        )
        a.set_title(f"σ = {s} nm" if s else "static image")
        a.set_xlabel("x [nm]")
        if i == 0:
            a.set_ylabel("y [nm]")
        ax3.plot(x, Ie[cut], lw=1.4, label=f"σ = {s} nm")
    ax3.set_xlabel("x [nm]")
    ax3.set_ylabel("aerial intensity")
    ax3.set_title("cut line: blur lowers the image slope")
    ax3.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax3.grid(alpha=0.3)
    save(fig, "twin_images.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    tw = pd.read_csv(RES / "studies" / "twin_force_noise.csv")
    for n in ("PD+FF", "LQI+FF"):
        d = tw[tw.controller == n]
        ax[0].plot(d.white_force_N * 1e3, d.msd_x_nm, "o-", color=color(n), label=f"{n} MSD")
        ax[0].plot(
            d.white_force_N * 1e3,
            np.abs(d.ma_x_nm),
            "s--",
            color=color(n),
            alpha=0.6,
            label=f"{n} |MA|",
        )
        ax[1].plot(d.msd_x_nm, d.contrast_eff / d.contrast_static, "o-", color=color(n), label=n)
    s = np.linspace(0, 32, 100)
    ax[1].plot(s, np.exp(-2 * np.pi**2 * (s / 200) ** 2), "k--", lw=1, label="Gaussian-blur theory")
    ax[0].set_xlabel("white force noise RMS [mN]")
    ax[0].set_ylabel("scan-axis error in window [nm]")
    ax[0].set_title("disturbance → MA / MSD (0.1 m/s scan)")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("MSD [nm]")
    ax[1].set_ylabel("contrast / static")
    ax[1].set_title("MSD → image contrast")
    ax[1].legend(fontsize=8)
    jit = pd.read_csv(RES / "studies" / "twin_jitter.csv")
    ax[2].plot(jit.sigma_nm, jit.cd_error_nm, "o-", color="#d62728", label="CD error")
    ax2 = ax[2].twinx()
    ax2.plot(jit.sigma_nm, jit.nils, "s-", color="#1f77b4", label="NILS")
    ax2.set_ylabel("NILS", color="#1f77b4")
    ax[2].set_xlabel("jitter σ [nm]")
    ax[2].set_ylabel("CD error [nm]", color="#d62728")
    ax[2].set_title("100 nm space: CD and NILS vs jitter")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "twin_metrics.png")


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    hero()
    benchmark_step()
    tracking()
    flexible_bode()
    flexible_moves()
    robustness()
    two_axis()
    twin()


if __name__ == "__main__":
    main()
