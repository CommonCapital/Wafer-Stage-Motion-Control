"""Wafer-stage control lab (Streamlit front end).

Run:  streamlit run app/streamlit_app.py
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
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", module="control")

from waferstage import plotting as pl  # noqa: E402
from waferstage.model import CONTROLLERS, make_controller, nominal_and_true  # noqa: E402
from waferstage.runner import (  # noqa: E402
    TARGETS,
    aggregate,
    jitter_study,
    litho_available,
    loop_analysis,
    run_one,
)

st.set_page_config(page_title="Wafer-stage control lab", page_icon="🎯", layout="wide")


def fig_out(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def fmt_len(x: float) -> str:
    a = abs(x)
    if not np.isfinite(a):
        return str(x)
    for s, u in ((1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm")):
        if a >= s:
            return f"{x / s:.3g} {u}"
    return f"{x / 1e-12:.3g} pm"


# ================================================================ sidebar
sb = st.sidebar
sb.title("🎯 Wafer-stage control lab")
sb.caption("Rigid and flexible stages · PID / feedforward / notch / LQG · robustness · litho twin")

sb.subheader("Plant")


def _plant_changed():
    """The non-collocated flexible loop needs the notch: switch it on with that plant."""
    st.session_state["notch"] = st.session_state["plant"] == "two_mass"


st.session_state.setdefault("notch", False)
plant_kind = sb.radio(
    "Stage model",
    ["rigid", "two_mass"],
    horizontal=True,
    key="plant",
    on_change=_plant_changed,
    format_func=lambda k: {"rigid": "rigid mass", "two_mass": "flexible (two-mass)"}[k],
)
if plant_kind == "rigid":
    m = sb.slider("mass m [kg]", 1.0, 20.0, 5.0, 0.5, key="m")
    b = sb.slider("damping b [N·s/m]", 0.0, 100.0, 20.0, 1.0, key="b")
    plant = {"type": "rigid", "m": m, "b": b, "k": 0.0}
else:
    m1 = sb.slider("motor mass m1 [kg]", 1.0, 10.0, 4.0, 0.5, key="m1")
    m2 = sb.slider("wafer-table mass m2 [kg]", 0.2, 5.0, 1.0, 0.1, key="m2")
    kf = sb.select_slider("coupling stiffness kf [N/m]", [2e5, 5e5, 1e6, 2e6, 5e6], 1e6, key="kf")
    bf = sb.slider("coupling damping bf [N·s/m]", 0.0, 200.0, 40.0, 5.0, key="bf")
    ffx = sb.checkbox("flexible (snap) feedforward", True, key="ffx")
    plant = {
        "type": "two_mass",
        "m1": m1,
        "m2": m2,
        "kf": kf,
        "bf": bf,
        "b1": 20.0,
        "b2": 0.0,
        "ff_flexible": float(ffx),
    }

sb.subheader("Controller design")
f_n = sb.slider("PD bandwidth f_n [Hz]", 5.0, 60.0, 20.0, 1.0, key="fn")
zeta = sb.slider("PD damping ζ", 0.3, 1.5, 0.8, 0.05, key="zeta")
f_i = sb.slider("integral zero f_i [Hz]", 0.5, 15.0, 4.0, 0.5, key="fi")
aw = sb.selectbox("anti-windup", ["conditional", "backcalc", "none"], key="aw")
notch = sb.checkbox("notch at the resonance (PID loops)", key="notch")
lq_bw = sb.slider("LQ bandwidth [Hz]", 5.0, 60.0, 20.0, 1.0, key="lqbw")
w_input = sb.select_slider(
    "LQG loop-transfer recovery w_input [N²]", [0.0, 0.01, 0.1, 1.0, 10.0], 1.0, key="ltr"
)

sb.subheader("Reality vs model")
mass_err = sb.slider("true mass / model mass", 0.6, 1.6, 1.0, 0.05, key="merr")
damp_err = sb.slider("true damping / model damping", 0.6, 1.6, 1.0, 0.05, key="derr")
noise_nm = sb.slider("sensor noise RMS [nm]", 0.0, 100.0, 0.0, 1.0, key="noise")
delay = sb.slider("sensor delay [samples]", 0, 5, 0, key="delay")
comp = sb.checkbox("compensate the known delay", False, key="comp")
u_max = sb.slider("actuator limit [N]", 10.0, 200.0, 50.0, 5.0, key="umax")
Ts_us = sb.select_slider("sample time [µs]", [50, 100, 200, 500], 100, key="ts")
Ts = Ts_us * 1e-6

OPTS = {
    "f_n": f_n,
    "zeta": zeta,
    "f_i": f_i,
    "anti_windup": aw,
    "notch": notch,
    "lq_bandwidth": lq_bw,
    "w_input": w_input,
}


def make_cfg(reference, t_end):
    return {
        "plant": plant,
        "plant_error": {"mass": mass_err, "damping": damp_err},
        "controller": dict(OPTS),
        "reference": reference,
        "sim": {
            "Ts": Ts,
            "t_end": t_end,
            "u_max": u_max,
            "noise_rms": noise_nm * 1e-9,
            "delay": delay,
            "delay_compensation": delay if comp else 0,
            "seed": 0,
        },
    }


def metrics_table(rows, base=None):
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"controller": df["controller"]})
    out["RMS error (move)"] = df["rms_error_move"].map(fmt_len)
    out["peak error (move)"] = df["peak_error_move"].map(fmt_len)
    out["residual peak"] = df["peak_error_after"].map(fmt_len)
    out["settling 2 % [ms]"] = (df["settling_time"] * 1e3).round(1)
    out["overshoot [%]"] = df["overshoot_pct"].round(3)
    out["peak force [N]"] = df["force_peak"].round(1)
    out["saturated"] = df["limit_violation"].map({True: "yes", False: "no"})
    out["stable"] = df["stable_linear"].map({True: "yes", False: "NO"})
    if "phase_margin_deg" in df:
        out["PM [°]"] = df["phase_margin_deg"].round(1)
        out["GM [dB]"] = df["gain_margin_db"].round(1)
    if base is not None:
        ref = df.loc[df.controller == base, "rms_error_move"].iloc[0]
        out["RMS improvement vs " + base + " [%]"] = (100 * (1 - df["rms_error_move"] / ref)).round(
            2
        )
    return out


st.title("Wafer-stage motion control")
st.caption(
    "Nanometre positioning of a 5 kg stage at 0.1 ms sampling: design a controller, "
    "break it with model error, noise and delay, and see what it does to the printed image."
)

tabs = st.tabs(
    [
        "Step & saturation",
        "Tracking & feedforward",
        "Flexible mode & loop shape",
        "Robustness",
        "Two axes",
        "Litho twin",
        "Validation",
        "Theory",
    ]
)

# ================================================================ step
with tabs[0]:
    st.subheader("The manual's benchmark: a step with a force limit")
    c1, c2 = st.columns([1, 3])
    L_mm = c1.slider("step size [mm]", 0.05, 5.0, 1.0, 0.05, key="step_L")
    sel = c1.multiselect("controllers", ["PD", "PID", "LQI"], ["PD", "PID", "LQI"], key="step_ctrl")
    cfg = make_cfg({"type": "step", "L": L_mm * 1e-3}, 0.3)
    res_all, rows = {}, []
    for n in sel:
        res, _, mm = run_one(cfg, n)
        res_all[n] = res
        rows.append(mm)
    if rows:
        with c2:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            for i, (n, r) in enumerate(res_all.items()):
                ax[0].plot(r.t * 1e3, r.y[:, 0] * 1e3, color=pl.color(n, i), label=n)
                ax[1].plot(r.t * 1e3, r.u[:, 0], color=pl.color(n, i), label=n)
            ax[0].axhline(L_mm * (1 + TARGETS["overshoot_pct"] / 100), color="r", ls=":", lw=1)
            ax[0].set_ylabel("position [mm]")
            ax[1].set_ylabel("applied force [N]")
            for a in ax:
                a.set_xlabel("time [ms]")
                a.grid(alpha=0.3)
                a.legend(fontsize=8)
            fig.tight_layout()
            fig_out(fig)
        st.dataframe(metrics_table(rows), hide_index=True, width="stretch", key="step_table")
        kp = (2 * np.pi * f_n) ** 2 * (plant.get("m", 0) or plant.get("m1", 0) + plant.get("m2", 0))
        st.info(
            f"Kp = m ωn² ≈ {kp:,.0f} N/m: a {L_mm:g} mm step asks for {kp * L_mm * 1e-3:,.0f} N "
            f"at t = 0 against a ±{u_max:g} N limit. Integral action winds up while saturated; "
            "anti-windup limits the damage."
        )

# ================================================================ tracking
with tabs[1]:
    st.subheader("Point-to-point moves: feedback vs feedback + feedforward")
    c1, c2 = st.columns([1, 3])
    kind = c1.selectbox("reference", ["quintic", "septic", "scan"], key="trk_kind")
    if kind == "scan":
        v = c1.slider("scan velocity [m/s]", 0.02, 0.5, 0.1, 0.01, key="trk_v")
        ta = c1.slider("acceleration time [ms]", 5, 100, 20, 1, key="trk_ta")
        ref = {"type": "scan", "v_scan": v, "T_acc": ta * 1e-3, "T_scan": 0.03}
        t_end = 2 * ta * 1e-3 + 0.06
    else:
        Lm = c1.slider("move length [mm]", 0.1, 50.0, 10.0, 0.1, key="trk_L")
        T = c1.slider("move time [ms]", 20, 400, 100, 5, key="trk_T")
        ref = {"type": kind, "L": Lm * 1e-3, "T": T * 1e-3}
        t_end = T * 1e-3 + 0.08
    ctrls = c1.multiselect(
        "controllers", list(CONTROLLERS), ["PD", "PD+FF", "LQI+FF"], key="trk_ctrl"
    )
    base = c1.selectbox("baseline", ctrls or ["PD"], key="trk_base")
    cfg = make_cfg(ref, t_end)
    results, rows = {}, []
    for n in ctrls:
        r, _, mm = run_one(cfg, n)
        results[n] = r
        rows.append(mm)
    if rows:
        with c2:
            fig_out(pl.plot_compare(results))
        tab = metrics_table(rows, base if base in ctrls else None)
        st.dataframe(tab, hide_index=True, width="stretch", key="trk_table")
        col = [c for c in tab.columns if c.startswith("RMS improvement")]
        if col:
            best = tab.loc[tab[col[0]].idxmax()]
            ok = best[col[0]] >= TARGETS["rms_improvement_pct"]
            st.metric(
                f"best RMS improvement over {base}",
                f"{best[col[0]]:.1f} %",
                f"{best['controller']} · target ≥ 30 % {'met' if ok else 'missed'}",
            )

# ================================================================ flexible / Bode
with tabs[2]:
    st.subheader("Loop shape, margins and the flexible mode")
    nominal, true = nominal_and_true(make_cfg({"type": "step"}, 0.1))
    if plant_kind == "two_mass":
        st.write(
            f"Resonance **{nominal.resonance_hz:.1f} Hz**, collocated antiresonance "
            f"**{nominal.antiresonance_hz:.1f} Hz** (nominal model)."
        )
    bsel = st.multiselect(
        "controllers", ["PD", "PID", "LQR+FF", "LQI+FF"], ["PD", "LQR+FF"], key="bode_ctrl"
    )
    cs = {n: make_controller(n, nominal, Ts, u_max, **OPTS) for n in bsel}
    if cs:
        fig_out(pl.plot_bode(true, cs, Ts, delay))
        mrows = []
        for n, c in cs.items():
            a = loop_analysis(true, c, Ts, delay)
            mrows.append(
                {
                    "controller": n,
                    "closed loop stable": "yes" if a["stable_linear"] else "NO",
                    "spectral radius": round(a["spectral_radius"], 5),
                    "gain margin [dB]": round(a["gain_margin_db"], 2),
                    "gain-reduction margin [dB]": round(a["gain_reduction_margin_db"], 2),
                    "phase margin [°]": round(a["phase_margin_deg"], 1),
                    "crossover [Hz]": round(a["f_gain_cross_hz"], 1),
                    "modulus margin": round(a["modulus_margin"], 3),
                    "delay margin [ms]": round(a["delay_margin_s"] * 1e3, 3),
                }
            )
        st.dataframe(pd.DataFrame(mrows), hide_index=True, width="stretch", key="margin_table")
        if plant_kind == "two_mass" and not notch:
            st.warning(
                "Without the notch the PD loop gain exceeds 1 at the resonance with the wrong "
                "phase: the non-collocated loop is unstable."
            )

# ================================================================ robustness
with tabs[3]:
    st.subheader("Monte Carlo: controllers designed on the nominal model, run on perturbed plants")
    c1, c2 = st.columns([1, 3])
    n_tr = c1.slider("trials", 5, 200, 20, 5, key="mc_n")
    seed = c1.number_input("seed", 0, 10_000, 2024, key="mc_seed")
    mc_ctrl = c1.multiselect(
        "controllers", list(CONTROLLERS), ["PD", "PD+FF", "LQI+FF"], key="mc_ctrl"
    )
    rng_m = c1.slider("mass range ±", 0.0, 0.4, 0.2, 0.05, key="mc_rm")
    max_noise = c1.slider("max sensor noise [nm]", 0, 200, 100, 10, key="mc_noise")
    max_delay = c1.slider("max delay [samples]", 0, 5, 3, key="mc_delay")
    if c1.button("Run Monte Carlo", type="primary", key="mc_run") and mc_ctrl:
        from waferstage.model import make_sim
        from waferstage.montecarlo import Ranges, monte_carlo
        from waferstage.runner import references

        cfg = make_cfg({"type": "quintic", "L": 10e-3, "T": 0.1}, 0.2)
        nominal, _ = nominal_and_true({**cfg, "plant_error": {}})
        sim = make_sim(cfg["sim"])
        fac = {n: (lambda mod, n=n: make_controller(n, mod, Ts, u_max, **OPTS)) for n in mc_ctrl}
        bar = c2.progress(0.0, "running trials")
        rows = monte_carlo(
            nominal,
            fac,
            references(cfg, nominal),
            sim,
            int(n_tr),
            int(seed),
            Ranges(
                (1 - rng_m, 1 + rng_m),
                (1 - rng_m, 1 + rng_m),
                (0, max_noise * 1e-9),
                (0, max_delay),
            ),
            t_move_end=0.1,
            progress=lambda i, n: bar.progress(i / n, f"trial {i}/{n}"),
        )
        bar.empty()
        st.session_state["mc_rows"] = rows
        st.session_state["mc_base"] = mc_ctrl[0]
    if "mc_rows" in st.session_state:
        rows = st.session_state["mc_rows"]
        with c2:
            fig_out(pl.plot_mc(rows))
        agg = pd.DataFrame(aggregate(rows, st.session_state["mc_base"]))
        st.dataframe(agg, hide_index=True, width="stretch", key="mc_table")
        st.caption(
            "pass = stable, overshoot < 5 % and no actuator-limit violation; improvements are "
            "paired (same trial, same noise and delay) against the first controller."
        )
    else:
        c2.info("Press **Run Monte Carlo** (20 trials take a few seconds).")

# ================================================================ two axes
with tabs[4]:
    st.subheader("Two coupled axes")
    c1, c2 = st.columns([1, 3])
    cpl = c1.slider("force cross-talk", 0.0, 0.2, 0.05, 0.01, key="ax_c")
    dec = c1.checkbox("static decoupling (inverse nominal coupling)", True, key="ax_dec")
    ax_ctrl = c1.selectbox("controller", ["PD+FF", "PID+FF", "LQI+FF"], key="ax_ctrl")
    ly = c1.slider("y move [mm]", -10.0, 10.0, -5.0, 0.5, key="ax_ly")
    axis_plant = plant if plant_kind == "rigid" else {**plant}
    cfg2 = {
        "plant": {
            "type": "two_axis",
            "x": axis_plant,
            "y": axis_plant,
            "coupling": [[1, cpl], [cpl, 1]],
        },
        "controller": {**OPTS, "decouple": dec},
        "reference": [
            {"type": "quintic", "L": 10e-3, "T": 0.1},
            {"type": "quintic", "L": ly * 1e-3, "T": 0.1},
        ],
        "sim": {"Ts": Ts, "t_end": 0.18, "u_max": u_max},
    }
    r2, _, m2r = run_one(cfg2, ax_ctrl)
    with c2:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        for i, lab in enumerate(("x", "y")):
            ax[i].semilogy(r2.t * 1e3, np.maximum(np.abs(r2.e[:, i]), 1e-12), color=f"C{i}")
            ax[i].set_title(f"|error| on {lab}")
            ax[i].set_xlabel("time [ms]")
            ax[i].grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig_out(fig)
    cc = st.columns(3)
    cc[0].metric("peak error x", fmt_len(m2r["peak_error_move"]))
    cc[1].metric("peak error y", fmt_len(m2r["peak_error_y"]))
    cc[2].metric("closed loop", "stable" if m2r["stable_linear"] else "UNSTABLE")

# ================================================================ litho twin
with tabs[5]:
    st.subheader("Digital twin: stage error during exposure → aerial image → CD")
    st.caption(
        "Flexible two-axis stage (3 % cross-talk) scanning a 2 mm slit; the error in the "
        "exposure window shifts (MA) and blurs (MSD) the image of 100 nm lines and spaces "
        "(193 nm, NA 0.85) from the Computational Lithography Simulator."
    )
    c1, c2 = st.columns([1, 3])
    tv = c1.slider("scan velocity [m/s]", 0.02, 0.4, 0.1, 0.01, key="tw_v")
    tctrl = c1.selectbox("controller", ["PD+FF", "PID+FF", "LQR+FF", "LQI+FF"], key="tw_ctrl")
    twf = c1.slider("white force noise [mN]", 0.0, 50.0, 5.0, 1.0, key="tw_f")
    tnz = c1.slider("sensor noise [nm]", 0.0, 5.0, 0.2, 0.1, key="tw_n")
    if c1.button("Expose", type="primary", key="tw_run"):
        from waferstage.twin import evaluate_exposure, litho_setup, scan_trace, window_stats

        tr = scan_trace(tv, tctrl, noise=tnz * 1e-9, white_force=twf * 1e-3, seed=1)
        stt = window_stats(np.c_[tr.dx, tr.dy])
        out = {"trace": tr, "stats": stt}
        if litho_available():
            S = st.session_state.get("_litho") or litho_setup("line_space")
            st.session_state["_litho"] = S
            out["twin"] = evaluate_exposure(S, tr.dx, tr.dy)
        st.session_state["tw_out"] = out
    if "tw_out" in st.session_state:
        o = st.session_state["tw_out"]
        tr, stt = o["trace"], o["stats"]
        cc = st.columns(4)
        cc[0].metric("MA x (overlay shift)", f"{stt['ma'][0] * 1e9:.2f} nm")
        cc[1].metric("MSD x (blur)", f"{stt['msd'][0] * 1e9:.2f} nm")
        cc[2].metric("MSD y", f"{stt['msd'][1] * 1e9:.2f} nm")
        cc[3].metric("exposure time", f"{tr.tau * 1e3:.1f} ms")
        with c2:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
            tt = (tr.t - tr.t[0]) * 1e3
            ax[0].plot(tt, tr.dx * 1e9, label="scan axis x")
            ax[0].plot(tt, tr.dy * 1e9, label="cross axis y")
            ax[0].set_xlabel("time in exposure window [ms]")
            ax[0].set_ylabel("error [nm]")
            ax[0].legend(fontsize=8)
            ax[0].grid(alpha=0.3)
            if "twin" in o:
                tw = o["twin"]
                cut = tw.I.shape[0] // 2
                ax[1].plot(tw.I[cut, :120], label="static")
                ax[1].plot(tw.I_eff[cut, :120], label="during scan")
                ax[1].set_title("aerial-image cut line")
                ax[1].legend(fontsize=8)
                ax[1].grid(alpha=0.3)
            fig.tight_layout()
            fig_out(fig)
        if "twin" in o:
            mt = o["twin"].metrics
            cc = st.columns(4)
            cc[0].metric(
                "contrast",
                f"{mt['contrast_eff']:.4f}",
                f"{mt['contrast_eff'] - mt['contrast_static']:+.4f}",
            )
            cc[1].metric(
                "CD", f"{mt['cd_nm']:.2f} nm", f"{mt['cd_error_nm']:+.3f} nm vs 100 nm target"
            )
            cc[2].metric("NILS", f"{mt['nils']:.3f}", f"{mt['nils'] - mt['nils_static']:+.3f}")
            cc[3].metric("IoU", f"{mt['iou']:.4f}")
        else:
            st.warning(
                "Lithography model not installed: `pip install 'wafer-stage-control[twin]'`."
            )
    else:
        c2.info("Press **Expose** to scan and image one exposure slit.")
    if litho_available() and st.button("Contrast vs jitter (theory check)", key="tw_jit"):
        st.session_state["tw_jit_rows"] = jitter_study(
            [0, 5, 10, 20, 30, 40], n_samples=300, S=st.session_state.get("_litho")
        )
    if "tw_jit_rows" in st.session_state:
        jr = pd.DataFrame(st.session_state["tw_jit_rows"])
        st.dataframe(
            jr[["sigma_nm", "contrast_ratio", "blur_factor_theory", "cd_error_nm", "nils"]],
            hide_index=True,
            key="tw_jit_table",
        )

# ================================================================ validation
with tabs[6]:
    st.subheader("Validation against closed forms and python-control")
    if st.button("Run the validation suite", type="primary", key="val_run"):
        from waferstage.validation import run_validation

        st.session_state["val_rows"] = run_validation()
    if "val_rows" in st.session_state:
        vr = pd.DataFrame(st.session_state["val_rows"])
        ok = int(vr["passed"].sum())
        st.metric("checks passed", f"{ok} / {len(vr)}")
        vr["status"] = vr["passed"].map({True: "PASS", False: "FAIL"})
        st.dataframe(
            vr[["status", "check", "measured", "tolerance", "detail"]],
            hide_index=True,
            width="stretch",
            key="val_table",
        )

# ================================================================ theory
with tabs[7]:
    st.subheader("Equations")
    st.markdown("**Rigid stage** (sampled with an exact zero-order hold at Ts):")
    st.latex(
        r"m\ddot{x} + b\dot{x} + kx = u + d,\qquad A_d = e^{A T_s},\; B_d = \int_0^{T_s} e^{A\tau}\,d\tau\,B"
    )
    st.markdown("**PD by pole placement** and PID with the integral zero at $f_i$:")
    st.latex(r"K_p = m\omega_n^2 - k,\quad K_d = 2\zeta m\omega_n - b,\quad K_i = 2\pi f_i K_p")
    st.latex(
        r"u = K_p e + K_i\!\int e\,dt + K_d(\dot r - \dot y)_{\mathrm{LPF}} + u_{\mathrm{ff}},\qquad u_{\mathrm{ff}} = m\ddot r + b\dot r + kr"
    )
    st.markdown("**Rest-to-rest moves** (quintic: minimum jerk; septic: continuous jerk):")
    st.latex(
        r"r_5 = L(10\tau^3 - 15\tau^4 + 6\tau^5),\qquad r_7 = L(35\tau^4 - 84\tau^5 + 70\tau^6 - 20\tau^7),\qquad \tau = t/T"
    )
    st.markdown("**Flexible two-mass stage** and its inverse (snap feedforward):")
    st.latex(
        r"m_1\ddot x_1 = u - k_f(x_1 - x_2) - b_f(\dot x_1 - \dot x_2) - b_1\dot x_1,\qquad m_2\ddot x_2 = k_f(x_1 - x_2) + b_f(\dot x_1 - \dot x_2) - b_2\dot x_2"
    )
    st.latex(
        r"f_{\mathrm{res}} = \frac{1}{2\pi}\sqrt{\frac{k_f(m_1+m_2)}{m_1 m_2}},\quad f_{\mathrm{anti}} = \frac{1}{2\pi}\sqrt{\frac{k_f}{m_2}},\quad u_{\mathrm{ff}} = (m_1+m_2)\ddot r + (b_1+b_2)\dot r + \frac{m_1 m_2}{k_f} r^{(4)} + \dots"
    )
    st.markdown("**Notch** (pre-warped Tustin) and **input shaping** (ZV):")
    st.latex(
        r"N(s) = \frac{s^2 + 2\zeta_z\omega_0 s + \omega_0^2}{s^2 + 2\zeta_p\omega_0 s + \omega_0^2},\qquad A_1 = \frac{1}{1+K},\; A_2 = \frac{K}{1+K},\; K = e^{-\zeta\pi/\sqrt{1-\zeta^2}},\; t_2 = \frac{\pi}{\omega_d}"
    )
    st.markdown("**LQR / LQI with a Kalman filter** (discrete Riccati equations):")
    st.latex(
        r"J = \sum_k x_k^\top Q x_k + u_k^\top R u_k,\qquad K = (R + B^\top P B)^{-1} B^\top P A"
    )
    st.latex(r"P = A^\top P A - A^\top P B (R + B^\top P B)^{-1} B^\top P A + Q")
    st.latex(
        r"\hat x_{k|k} = \hat x_{k|k-1} + L(y_k - C\hat x_{k|k-1}),\qquad W = E\,w_F\,E^\top + w_u B B^\top \;\text{(loop-transfer recovery)}"
    )
    st.markdown("**Margins** from the loop $L = -K z^{-d} P$; modulus margin $\\min|1+L|$.")
    st.markdown("**Litho twin**: dose-weighted average of shifted images (exact Fourier shift):")
    st.latex(
        r"I_{\mathrm{eff}}(x,y) = \sum_t w_t\, I(x - \delta x_t,\, y - \delta y_t),\qquad \hat I_{\mathrm{eff}}(f) = \hat I(f)\sum_t w_t e^{-2\pi i (f_x\delta x_t + f_y\delta y_t)}"
    )
    st.latex(
        r"\mathrm{MA} = \overline{\delta},\qquad \mathrm{MSD} = \sqrt{\overline{(\delta - \mathrm{MA})^2}},\qquad \text{contrast factor} = e^{-2\pi^2\sigma^2/p^2}"
    )
