"""All studies behind the README tables (except Monte Carlo, which runs from configs).

    python experiments/run_studies.py            # -> results/studies/*.csv, summary.json

Every number in the README's results section comes from this script or from
``python -m waferstage montecarlo --config configs/montecarlo*.yaml``.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", module="control")

from waferstage.io import load_config, run_metadata, save_csv, save_json
from waferstage.metrics import summarize
from waferstage.model import make_controller
from waferstage.plants import RigidPlant, TwoAxisPlant, TwoMassPlant
from waferstage.runner import jitter_study, litho_available, loop_analysis, run_comparison
from waferstage.simulate import SimConfig, simulate
from waferstage.trajectory import Quintic, Scan, Septic, Shaped, Shaper, Step
from waferstage.twin import evaluate_exposure, litho_setup, scan_trace, window_stats

OUT = ROOT / "results" / "studies"


def _clean(rows):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def benchmark_step():
    """The manual's 1 mm step with the 50 N limit: PD, PID with three anti-windup
    schemes, LQI; plus an unsaturated 0.1 mm step against the 2nd-order design."""
    P = RigidPlant()
    cfg = SimConfig(t_end=0.3)
    rows = []
    cases = [
        ("PD", {}),
        ("PID", {"anti_windup": "none"}),
        ("PID", {"anti_windup": "conditional"}),
        ("PID", {"anti_windup": "backcalc"}),
        ("LQI", {}),
    ]
    for name, o in cases:
        res = simulate(P, make_controller(name, P, **o), Step(1e-3), cfg)
        m = summarize(res)
        rows.append(
            {
                "controller": name,
                "anti_windup": o.get("anti_windup", ""),
                **{
                    k: m[k]
                    for k in (
                        "settling_time",
                        "overshoot_pct",
                        "force_peak",
                        "saturation_fraction",
                        "limit_violation",
                    )
                },
            }
        )
    small = summarize(simulate(P, make_controller("PD", P), Step(1e-4), cfg))
    zeta = 0.8
    theory = 100 * np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))
    return rows, {
        "small_step_overshoot_pct": small["overshoot_pct"],
        "small_step_settling_s": small["settling_time"],
        "theory_overshoot_pct": theory,
        "small_step_force_peak": small["force_peak"],
    }


def flexible_loops():
    """Stability and margins on the two-mass stage."""
    P = TwoMassPlant()
    Ts = 1e-4
    cases = [
        ("PD (no notch)", "PD", {"notch": False}),
        ("PD + notch", "PD", {"notch": True}),
        ("PID + notch", "PID", {"notch": True}),
        ("LQR + Kalman (w_input = 0)", "LQR+FF", {"w_input": 0.0}),
        ("LQR + Kalman + LTR (w_input = 1 N^2)", "LQR+FF", {"w_input": 1.0}),
        ("LQI + Kalman + LTR", "LQI+FF", {"w_input": 1.0}),
    ]
    rows = []
    for label, name, o in cases:
        a = loop_analysis(P, make_controller(name, P, **o), Ts)
        rows.append({"case": label, **a})
    # notch robustness: true stiffness off by +-20 % (resonance +-9.5 %)
    rob = []
    for kf_fac in (0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5):
        true = TwoMassPlant(kf=1e6 * kf_fac)
        for name, o in (("PD", {"notch": True}), ("LQR+FF", {"w_input": 1.0})):
            a = loop_analysis(true, make_controller(name, P, **o), Ts)
            rob.append(
                {
                    "kf_factor": kf_fac,
                    "resonance_hz": true.resonance_hz,
                    "controller": name,
                    "stable": a["stable_linear"],
                    "gain_margin_db": a["gain_margin_db"],
                    "phase_margin_deg": a["phase_margin_deg"],
                }
            )
    return rows, rob


def flexible_trajectories():
    """Residual vibration of the flexible stage for different moves and feedforward."""
    Pn = TwoMassPlant()
    f, z = Pn.resonance_hz, 0.02
    T = 0.12
    cases = [
        ("quintic, rigid FF", Quintic(10e-3, T), False),
        ("quintic, snap FF", Quintic(10e-3, T), True),
        ("quintic + ZV shaper, rigid FF", Shaped(Quintic(10e-3, T), Shaper.zv(f, z)), False),
        ("quintic + ZVD shaper, rigid FF", Shaped(Quintic(10e-3, T), Shaper.zvd(f, z)), False),
        ("septic, rigid FF", Septic(10e-3, T), False),
        ("septic, snap FF", Septic(10e-3, T), True),
    ]
    rows = []
    for label, ref, flex in cases:
        P = TwoMassPlant(ff_flexible=flex)
        for name in ("PD+FF", "LQI+FF"):
            res = simulate(P, make_controller(name, P, notch=True), ref, SimConfig(t_end=0.25))
            m = summarize(res, t_move_end=ref.end_time)
            rows.append(
                {
                    "case": label,
                    "controller": name,
                    "rms_error_move": m["rms_error_move"],
                    "peak_error_move": m["peak_error_move"],
                    "residual_peak": m["peak_error_after"],
                    "force_peak": m["force_peak"],
                    "move_end_s": ref.end_time,
                }
            )
    # sample-time convergence of the quintic snap feedforward (impulses at the ends)
    conv = []
    for Ts in (1e-4, 5e-5, 2e-5):
        for label, ref in (("quintic", Quintic(10e-3, T)), ("septic", Septic(10e-3, T))):
            P = TwoMassPlant()
            res = simulate(
                P, make_controller("PD+FF", P, Ts=Ts, notch=True), ref, SimConfig(Ts=Ts, t_end=0.2)
            )
            m = summarize(res, t_move_end=T)
            conv.append(
                {
                    "Ts": Ts,
                    "move": label,
                    "peak_error": m["peak_error"],
                    "force_peak": m["force_peak"],
                    "limit_violation": m["limit_violation"],
                }
            )
    return rows, conv


def two_axis():
    P = TwoAxisPlant(RigidPlant(), RigidPlant(), ((1, 0.05), (0.05, 1)))
    refs = [Quintic(10e-3, 0.1), Quintic(-5e-3, 0.1)]
    rows = []
    for label, name, o in (
        ("PD+FF, no decoupling", "PD+FF", {"decouple": False}),
        ("PD+FF, static decoupling", "PD+FF", {"decouple": True}),
        ("LQI+FF (coupling in the model)", "LQI+FF", {}),
    ):
        res = simulate(P, make_controller(name, P, **o), refs, SimConfig(t_end=0.2))
        rows.append(
            {
                "case": label,
                "peak_error_x": float(np.max(np.abs(res.e[:, 0]))),
                "peak_error_y": float(np.max(np.abs(res.e[:, 1]))),
                "rms_error_x": float(np.sqrt(np.mean(res.e[:, 0] ** 2))),
                "rms_error_y": float(np.sqrt(np.mean(res.e[:, 1] ** 2))),
            }
        )
    return rows


def delay_study():
    """Constant-velocity error with a d-sample sensor delay, with and without comparing
    against the delayed reference."""
    P = RigidPlant()
    sc = Scan(0.1, 0.02, 0.05)
    a, b = sc.exposure_window
    rows = []
    for d in (0, 1, 2, 3):
        for comp in (False, True):
            res = simulate(
                P,
                make_controller("PD+FF", P),
                sc,
                SimConfig(t_end=0.1, delay=d, delay_compensation=d if comp else 0),
            )
            sel = (res.t > a + 0.02) & (res.t < b)
            e = res.e[sel, 0]
            rows.append(
                {
                    "delay": d,
                    "compensated": comp,
                    "ma_nm": e.mean() * 1e9,
                    "msd_nm": e.std() * 1e9,
                    "theory_ma_nm": -0.1 * d * 1e-4 * 1e9 * (not comp),
                }
            )
    return rows


def twin_studies():
    rows = []
    S = litho_setup("line_space") if litho_available() else None
    for wf in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05):
        for name in ("PD+FF", "LQI+FF"):
            tr = scan_trace(0.1, name, noise=0.2e-9 if wf else 0.0, white_force=wf, seed=1)
            st = window_stats(np.c_[tr.dx, tr.dy])
            r = {
                "white_force_N": wf,
                "controller": name,
                "ma_x_nm": st["ma"][0] * 1e9,
                "msd_x_nm": st["msd"][0] * 1e9,
                "msd_y_nm": st["msd"][1] * 1e9,
            }
            if S is not None:
                m = evaluate_exposure(S, tr.dx, tr.dy).metrics
                r.update(
                    {
                        k: m[k]
                        for k in (
                            "contrast_static",
                            "contrast_eff",
                            "cd_nm",
                            "cd_error_nm",
                            "nils",
                            "nils_static",
                        )
                    }
                )
            rows.append(r)
    jit = jitter_study([0, 2, 5, 10, 15, 20, 30, 40, 50], S=S) if S is not None else []
    # placement: EPE of a 2D pattern under a pure shift (MA) vs blur (MSD)
    epe = []
    if S is not None:
        S2 = litho_setup("contacts")
        rng = np.random.default_rng(0)
        z = rng.standard_normal(400)
        z = (z - z.mean()) / z.std()
        for label, dx in (
            ("static", np.zeros(1)),
            ("MA 5 nm", np.full(1, 5e-9)),
            ("MA 10 nm", np.full(1, 10e-9)),
            ("MSD 5 nm", 5e-9 * z),
            ("MSD 10 nm", 10e-9 * z),
        ):
            m = evaluate_exposure(S2, dx, np.zeros_like(dx)).metrics
            epe.append(
                {
                    "case": label,
                    "epe_rms_nm": m["epe_rms_nm"],
                    "contrast": m["contrast_eff"],
                    "iou": m["iou"],
                }
            )
    return rows, jit, epe


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary = {}
    step_rows, step_extra = benchmark_step()
    save_csv(OUT / "benchmark_step.csv", step_rows)
    summary["benchmark_step"] = {"rows": step_rows, **step_extra}
    print("benchmark step done", flush=True)

    comp = run_comparison(load_config(ROOT / "configs" / "tracking.yaml"))
    save_csv(OUT / "tracking.csv", _clean(comp["rows"]))
    summary["tracking"] = _clean(comp["rows"])
    compf = run_comparison(load_config(ROOT / "configs" / "flexible.yaml"))
    save_csv(OUT / "flexible_tracking.csv", _clean(compf["rows"]))
    summary["flexible_tracking"] = _clean(compf["rows"])
    print("tracking done", flush=True)

    loops, rob = flexible_loops()
    save_csv(OUT / "flexible_loops.csv", loops)
    save_csv(OUT / "notch_robustness.csv", rob)
    traj, conv = flexible_trajectories()
    save_csv(OUT / "flexible_trajectories.csv", traj)
    save_csv(OUT / "snap_ff_convergence.csv", conv)
    summary.update(
        flexible_loops=loops,
        notch_robustness=rob,
        flexible_trajectories=traj,
        snap_ff_convergence=conv,
    )
    print("flexible done", flush=True)

    summary["two_axis"] = two_axis()
    save_csv(OUT / "two_axis.csv", summary["two_axis"])
    summary["delay"] = delay_study()
    save_csv(OUT / "delay.csv", summary["delay"])
    print("two-axis and delay done", flush=True)

    tw, jit, epe = twin_studies()
    save_csv(OUT / "twin_force_noise.csv", tw)
    if jit:
        save_csv(OUT / "twin_jitter.csv", jit)
        save_csv(OUT / "twin_epe.csv", epe)
    summary.update(twin_force_noise=tw, twin_jitter=jit, twin_epe=epe)
    summary["runtime_s"] = time.perf_counter() - t0
    summary["metadata"] = run_metadata()
    save_json(OUT / "summary.json", summary)
    print(f"all studies done in {summary['runtime_s']:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
