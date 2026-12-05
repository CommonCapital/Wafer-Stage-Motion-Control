"""High-level runs behind the CLI, the experiments and the front end.

* :func:`run_one`: one controller on one plant and reference -> trace, metrics, margins;
* :func:`run_simulation`: the same, written to disk (HDF5 trace, JSON summary, figure);
* :func:`run_comparison`: several controllers on the same plant, with the RMS
  improvement over a baseline and the manual's acceptance targets;
* :func:`run_montecarlo`: seeded Monte Carlo trials and one-at-a-time sweeps;
* :func:`run_twin`: the lithography digital twin (scan error -> image -> CD / EPE).

Config layout (YAML; every section optional)::

    name: benchmark_step
    plant: {type: rigid, m: 5, b: 20, k: 0}       # rigid | friction | two_mass | two_axis
    plant_error: {mass: 1.0, damping: 1.0}        # true plant = nominal scaled
    controller: {name: PD, f_n: 20, zeta: 0.8}    # see waferstage.model
    reference: {type: step, L: 1e-3}             # or a list, one per axis
    sim: {Ts: 1e-4, t_end: 0.2, u_max: 50, noise_rms: 0, delay: 0}
    compare: {controllers: [PD, PD+FF], baseline: PD}
    montecarlo: {n: 100, seed: 0, controllers: [...], sweeps: {delay: [0, 1, 2, 3]}}
    twin: {controllers: [...], v_scan: [0.05, 0.1], noise: 1e-9, jitter_nm: [...]}
    output: {dir: results/benchmark_step}
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import lti
from .metrics import summarize
from .model import CONTROLLERS, make_controller, make_reference, make_sim, nominal_and_true
from .montecarlo import Ranges, linear_stability, monte_carlo, sweep
from .simulate import simulate
from .trajectory import Step

TARGETS = {"overshoot_pct": 5.0, "rms_improvement_pct": 30.0}


# ------------------------------------------------------------------ building blocks
def controller_spec(cfg: dict) -> tuple[str, dict]:
    c = dict(cfg.get("controller", {}) or {})
    name = c.pop("name", "PD")
    return name, c


def references(cfg: dict, plant):
    """One reference per measured axis; a single reference on a two-axis plant moves x
    and holds y."""
    r = cfg.get("reference", {"type": "quintic"})
    if isinstance(r, list):
        return [make_reference(x) for x in r]
    if plant.C.shape[0] == 2:
        return [make_reference(r), Step(0.0)]
    return make_reference(r)


def loop_analysis(true_plant, controller, Ts: float, delay: int = 0) -> dict:
    """Linear closed-loop stability (spectral radius) and, for one axis, margins."""
    stable, rho = linear_stability(true_plant, controller, Ts, delay)
    out = {"stable_linear": stable, "spectral_radius": rho}
    if true_plant.C.shape[0] == 1:
        d = true_plant.discretize(Ts)
        m = lti.margins(lti.plant_ss(d.Ad, d.Bd, d.C, Ts), controller.linear_ss(), delay)
        out.update(asdict(m))
    return out


def run_one(cfg: dict, controller: str | None = None, **overrides):
    """Simulate one controller. ``overrides`` update the controller options.
    Returns ``(SimResult, controller, metrics)``."""
    nominal, true = nominal_and_true(cfg)
    name, opts = controller_spec(cfg)
    name = controller or name
    opts.update(overrides)
    sim = make_sim(cfg.get("sim", {}) or {})
    c = make_controller(name, nominal, sim.Ts, sim.u_max, **opts)
    refs = references(cfg, nominal)
    t0 = time.perf_counter()
    res = simulate(true, c, refs, sim)
    m = {"controller": name, **summarize(res)}
    if res.y.shape[1] == 2:
        e = res.e[:, 1]
        m["rms_error_y"] = float(np.sqrt(np.mean(e**2)))
        m["peak_error_y"] = float(np.max(np.abs(e)))
    m["runtime_s"] = time.perf_counter() - t0
    m.update(loop_analysis(true, c, sim.Ts, sim.delay))
    m["meets_overshoot"] = m["overshoot_pct"] < TARGETS["overshoot_pct"]
    m["no_limit_violation"] = not m["limit_violation"]
    return res, c, m


def _save_trace(path: Path, res, attrs: dict) -> None:
    from .io import save_h5

    save_h5(
        path,
        {
            "t": res.t,
            "r": res.r,
            "rd": res.rd,
            "y": res.y,
            "y_meas": res.y_meas,
            "u_cmd": res.u_cmd,
            "u": res.u,
            "d": res.d,
            "z": res.z,
        },
        attrs,
    )


def _out(out) -> Path:
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ simulate
def run_simulation(cfg: dict, out, plots: bool = True) -> dict:
    from .io import run_metadata, save_json

    out = _out(out)
    res, _, m = run_one(cfg)
    _save_trace(out / "trace.h5", res, {"controller": m["controller"]})
    summary = {"metrics": m, "metadata": run_metadata(cfg, cfg.get("sim", {}).get("seed", 0))}
    save_json(out / "summary.json", summary)
    if plots:
        from .plotting import plot_response, save

        save(
            plot_response(res, title=f"{cfg.get('name', 'run')}: {m['controller']}"),
            out / "response.png",
        )
    return m


# ------------------------------------------------------------------ compare
def run_comparison(cfg: dict, out=None, plots: bool = True) -> dict:
    """All controllers in ``compare.controllers`` on the same plant and reference."""
    comp = cfg.get("compare", {}) or {}
    names = list(comp.get("controllers", CONTROLLERS))
    base = comp.get("baseline", names[0])
    metric = comp.get("metric", "rms_error_move")
    results, rows = {}, []
    for n in names:
        res, _, m = run_one(cfg, n)
        results[n] = res
        rows.append(m)
    ref_val = next(r[metric] for r in rows if r["controller"] == base)
    for r in rows:
        r["rms_improvement_pct"] = 100 * (1 - r[metric] / ref_val) if ref_val else 0.0
        r["meets_improvement"] = r["controller"] == base or (
            r["rms_improvement_pct"] >= TARGETS["rms_improvement_pct"]
        )
    summary = {"baseline": base, "metric": metric, "rows": rows, "_results": results}
    if out is not None:
        from .io import run_metadata, save_csv, save_json

        out = _out(out)
        save_csv(out / "comparison.csv", rows)
        save_json(
            out / "summary.json",
            {"baseline": base, "metric": metric, "rows": rows, "metadata": run_metadata(cfg)},
        )
        if plots:
            from .plotting import plot_bode, plot_compare, save

            save(plot_compare(results, title=cfg.get("name", "")), out / "comparison.png")
            nominal, true = nominal_and_true(cfg)
            if true.C.shape[0] == 1:
                sim = make_sim(cfg.get("sim", {}) or {})
                _, opts = controller_spec(cfg)
                cs = {n: make_controller(n, nominal, sim.Ts, sim.u_max, **opts) for n in names}
                save(plot_bode(true, cs, sim.Ts, sim.delay), out / "loops.png")
    return summary


# ------------------------------------------------------------------ Monte Carlo
def _factories(names, Ts, u_max, opts):
    return {n: (lambda model, n=n: make_controller(n, model, Ts, u_max, **opts)) for n in names}


def _p95(x) -> float:
    """95th percentile; ``inf`` if more than 5 % of the values are infinite (never settled)."""
    x = np.asarray(x, dtype=float)
    return float(np.percentile(x, 95, method="higher")) if len(x) else np.nan


def aggregate(
    rows: list[dict], baseline: str | None = None, metric: str = "rms_error_move"
) -> list[dict]:
    """Per-controller statistics of Monte Carlo rows, with paired improvements over the
    baseline (same trial, same noise and delay)."""
    names = list(dict.fromkeys(r["controller"] for r in rows))
    by = {n: [r for r in rows if r["controller"] == n] for n in names}
    base = by.get(baseline) if baseline else None
    out = []
    for n, rs in by.items():
        st = np.array([r["stable"] for r in rs])
        ov = np.array([r["overshoot_pct"] for r in rs])
        lim = np.array([r["limit_violation"] for r in rs])
        val = np.array([r[metric] for r in rs])
        ok = st & (ov < TARGETS["overshoot_pct"]) & ~lim
        a = {
            "controller": n,
            "trials": len(rs),
            "stable_fraction": float(st.mean()),
            "overshoot_mean_pct": float(np.mean(ov[st])) if st.any() else np.nan,
            "overshoot_worst_pct": float(np.max(ov[st])) if st.any() else np.nan,
            "limit_violations": int(lim.sum()),
            f"{metric}_median": float(np.median(val[st])) if st.any() else np.nan,
            f"{metric}_p95": float(np.percentile(val[st], 95)) if st.any() else np.nan,
            f"{metric}_worst": float(np.max(val[st])) if st.any() else np.nan,
            "settling_p95": _p95([r["settling_time"] for r, s in zip(rs, st, strict=True) if s]),
            "pass_fraction": float(ok.mean()),
        }
        if base is not None and n != baseline:
            b = np.array([r[metric] for r in base])
            both = st & np.array([r["stable"] for r in base])
            imp = 100 * (1 - val[both] / b[both])
            a["improvement_median_pct"] = float(np.median(imp)) if both.any() else np.nan
            a["improvement_worst_pct"] = float(np.min(imp)) if both.any() else np.nan
            a["improvement_ge_30_fraction"] = (
                float(np.mean(imp >= TARGETS["rms_improvement_pct"])) if both.any() else 0.0
            )
        out.append(a)
    return out


def run_montecarlo(cfg: dict, out=None, plots: bool = True, progress=None) -> dict:
    mc = cfg.get("montecarlo", {}) or {}
    names = list(mc.get("controllers", ["PD", "PD+FF", "LQI+FF"]))
    base = mc.get("baseline", names[0])
    n = int(mc.get("n", 100))
    seed = int(mc.get("seed", 0))
    rg = mc.get("ranges", {}) or {}
    ranges = Ranges(**{k: tuple(v) for k, v in rg.items()})
    nominal, _ = nominal_and_true(cfg)
    sim = make_sim(cfg.get("sim", {}) or {})
    _, opts = controller_spec(cfg)
    fac = _factories(names, sim.Ts, sim.u_max, opts)
    ref = references(cfg, nominal)
    t_move_end = mc.get("t_move_end")
    rows = monte_carlo(nominal, fac, ref, sim, n, seed, ranges, t_move_end, progress)
    agg = aggregate(rows, base)
    sweeps = []
    for param, values in (mc.get("sweeps", {}) or {}).items():
        sweeps += sweep(nominal, fac, ref, replace(sim, seed=seed), param, values, t_move_end)
    summary = {"baseline": base, "aggregate": agg, "trials": rows, "sweeps": sweeps}
    if out is not None:
        from .io import run_metadata, save_csv, save_json

        out = _out(out)
        save_csv(out / "trials.csv", rows)
        save_csv(out / "aggregate.csv", agg)
        if sweeps:
            save_csv(out / "sweeps.csv", sweeps)
        save_json(
            out / "summary.json",
            {"baseline": base, "aggregate": agg, "metadata": run_metadata(cfg, seed)},
        )
        if plots:
            from .plotting import plot_mc, plot_sweeps, save

            save(plot_mc(rows, title=cfg.get("name", "")), out / "montecarlo.png")
            if sweeps:
                save(plot_sweeps(sweeps), out / "sweeps.png")
    return summary


# ------------------------------------------------------------------ lithography twin
def litho_available() -> bool:
    try:
        import lithography  # noqa: F401
    except ImportError:
        return False
    return True


def jitter_study(
    sigmas_nm, kind: str = "line_space", n_samples: int = 400, seed: int = 0, S=None
) -> list[dict]:
    """CD / contrast under synthetic Gaussian jitter along x (std ``sigma``), compared
    with the analytic contrast factor of the first harmonic."""
    from .twin import evaluate_exposure, litho_setup, sinusoid_blur_factor

    S = S or litho_setup(kind)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_samples)
    z = (z - z.mean()) / z.std()
    pitch = 200e-9
    rows = []
    for s in sigmas_nm:
        r = evaluate_exposure(S, s * 1e-9 * z, np.zeros(n_samples)).metrics
        r["sigma_nm"] = float(s)
        r["blur_factor_theory"] = sinusoid_blur_factor(s * 1e-9, pitch)
        rows.append(r)
    c0 = rows[0]["contrast_static"]
    for r in rows:
        r["contrast_ratio"] = r["contrast_eff"] / c0
    return rows


def run_twin(cfg: dict, out=None, plots: bool = True, progress=None) -> dict:
    """Scan the flexible two-axis stage, then expose the lithography pattern with the
    exposure-window error."""
    from .twin import evaluate_exposure, litho_setup, scan_trace, window_stats

    tw = cfg.get("twin", {}) or {}
    names = list(tw.get("controllers", ["PD+FF", "LQI+FF"]))
    speeds = [float(v) for v in tw.get("v_scan", [0.1])]
    keys = (
        "noise",
        "delay",
        "white_force",
        "slit",
        "settle",
        "u_max",
        "Ts",
        "notch",
        "seed",
        "delay_compensation",
    )
    kw = {k: tw[k] for k in keys if k in tw}
    have_litho = litho_available()
    S = litho_setup(tw.get("pattern", "line_space")) if have_litho else None
    rows, traces = [], {}
    total = len(names) * len(speeds)
    for n in names:
        for v in speeds:
            tr = scan_trace(v, n, **kw)
            st = window_stats(np.c_[tr.dx, tr.dy])
            row = {
                "controller": n,
                "v_scan": v,
                "T_acc": tr.T_acc,
                "tau": tr.tau,
                "ma_x_nm": st["ma"][0] * 1e9,
                "msd_x_nm": st["msd"][0] * 1e9,
                "ma_y_nm": st["ma"][1] * 1e9,
                "msd_y_nm": st["msd"][1] * 1e9,
                "force_peak": float(np.max(np.abs(tr.sim.u))),
            }
            if have_litho:
                row.update(evaluate_exposure(S, tr.dx, tr.dy).metrics)
            rows.append(row)
            traces[(n, v)] = tr
            if progress:
                progress(len(rows), total)
    jitter = []
    if have_litho and tw.get("jitter_nm"):
        jitter = jitter_study(tw["jitter_nm"], S=S)
    summary = {"rows": rows, "jitter": jitter, "litho": have_litho, "_traces": traces}
    if out is not None:
        from .io import run_metadata, save_csv, save_json

        out = _out(out)
        save_csv(out / "scan.csv", rows)
        if jitter:
            save_csv(out / "jitter.csv", jitter)
        save_json(
            out / "summary.json",
            {"rows": rows, "jitter": jitter, "litho": have_litho, "metadata": run_metadata(cfg)},
        )
        if plots:
            from .plotting import plot_jitter, plot_scan_errors, save

            save(plot_scan_errors(traces), out / "scan_errors.png")
            if jitter:
                save(plot_jitter(jitter), out / "jitter.png")
    return summary
