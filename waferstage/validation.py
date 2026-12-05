"""Analytic and independent-method validation suite.

Each check returns ``(measured, tolerance, description)`` and passes when
``measured <= tolerance``. Run with ``python -m waferstage validate``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import cont2discrete

from . import lti
from .controllers import LQG, PID, Notch, design_pd, dlqr, kalman_gain
from .plants import (
    FrictionPlant,
    RigidPlant,
    TwoAxisPlant,
    TwoMassPlant,
    free_response_rigid,
    step_response_2nd_order,
    step_response_msd,
    zoh,
)
from .simulate import Disturbance, SimConfig, simulate
from .trajectory import QUINTIC_AMAX, QUINTIC_VMAX, Quintic, Scan, Shaper, Step

TS = 1e-4
RIGID = RigidPlant()


class _Open:
    """Open-loop "controller" that applies a fixed force (for plant checks)."""

    n_axes = 1

    def __init__(self, F=0.0, n=1):
        self.F = np.full(n, F, dtype=float)

    def reset(self):
        pass

    def compute(self, ref, y, ref_ff=None):
        return self.F

    def commit(self, u):
        pass


def check_zoh_exact():
    """Van Loan ZOH vs scipy.signal.cont2discrete for the two-mass plant."""
    P = TwoMassPlant()
    Ad, Bd = zoh(P.A, P.B, TS)
    Ad2, Bd2, *_ = cont2discrete((P.A, P.B, P.C, np.zeros((1, 1))), TS, method="zoh")
    err = max(np.abs(Ad - Ad2).max(), np.abs(Bd - Bd2).max() / np.abs(Bd2).max())
    return (
        float(err),
        1e-12,
        "exact ZOH (matrix exponential) vs scipy cont2discrete, two-mass plant",
    )


def check_free_response():
    """Sampled free response of m x'' + b x' = 0 vs x0 + v0 m/b (1 - e^{-bt/m})."""
    t_end = 1.0
    res = simulate(RIGID, _Open(), Step(0.0), SimConfig(t_end=t_end, u_max=np.inf), z0=[1e-3, 0.05])
    ref = free_response_rigid(RIGID.m, RIGID.b, 1e-3, 0.05, res.t)
    return (
        float(np.abs(res.y[:, 0] - ref).max() / np.abs(ref).max()),
        1e-12,
        ("rigid free response (x0 = 1 mm, v0 = 50 mm/s) vs closed form"),
    )


def check_forced_msd():
    """Step force on a spring-mass-damper vs the analytic underdamped response."""
    P = RigidPlant(m=5.0, b=20.0, k=2e4)
    res = simulate(P, _Open(10.0), Step(0.0), SimConfig(t_end=0.5, u_max=np.inf))
    ref = step_response_msd(P.m, P.b, P.k, 10.0, res.t)
    return (
        float(np.abs(res.y[:, 0] - ref).max() / np.abs(ref).max()),
        1e-11,
        ("spring-mass-damper step force (zeta = 0.032) vs closed form"),
    )


def check_ivp_vs_zoh():
    """Closed loop integrated with solve_ivp (control held per sample) vs exact ZOH."""
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    cfg = dict(t_end=0.05, u_max=50.0)
    a = simulate(RIGID, PID(Kp, 0, Kd), Quintic(1e-3, 0.03), SimConfig(**cfg))
    b = simulate(RIGID, PID(Kp, 0, Kd), Quintic(1e-3, 0.03), SimConfig(method="ivp", **cfg))
    return (
        float(np.abs(a.y - b.y).max() / 1e-3),
        1e-9,
        ("closed loop: solve_ivp (DOP853, rtol 1e-10) vs exact ZOH update, 1 mm quintic"),
    )


def check_pd_poles():
    """Continuous PD design poles s = -zeta wn +- j wn sqrt(1-zeta^2) mapped by z = e^{sTs}
    vs the discrete closed-loop poles (unfiltered, backward-difference derivative).

    The backward difference makes the discrete design first-order accurate in
    ``wn Ts``: the check requires the error to shrink ~10x when Ts shrinks 10x."""
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    wn, z = 2 * np.pi * 20, 0.8
    s = -z * wn + 1j * wn * np.sqrt(1 - z**2)
    errs = []
    for Ts in (TS, TS / 10):
        d = RIGID.discretize(Ts)
        Ps = lti.plant_ss(d.Ad, d.Bd, d.C, Ts)
        p = lti.closed_loop_poles(Ps, PID(Kp, 0, Kd, Ts=Ts, deriv_cutoff_hz=None).linear_ss())
        zt = np.exp(s * Ts)
        errs.append(np.min(np.abs(p - zt)) / abs(zt - 1))
    order = np.log10(errs[0] / errs[1])
    return (
        float(abs(order - 1)),
        5e-2,
        (
            f"PD poles vs design: relative error {errs[0]:.1e} at Ts = 0.1 ms, {errs[1]:.1e} at "
            "0.01 ms; measured = |convergence order - 1|"
        ),
    )


def check_pd_step():
    """Small (unsaturated) step with PD on the measurement = second-order system
    Kp / (m s^2 + (b + Kd) s + Kp); peak relative error of the response."""
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    L = 1e-6
    res = simulate(RIGID, PID(Kp, 0, Kd, deriv_cutoff_hz=None), Step(L), SimConfig(t_end=0.25))
    ref = step_response_2nd_order(2 * np.pi * 20, 0.8, L, res.t)
    return (
        float(np.abs(res.y[:, 0] - ref).max() / L),
        2e-2,
        ("1 um step, PD (20 Hz, zeta 0.8, no derivative filter) vs analytic 2nd order"),
    )


def check_integral_rejection():
    """Final-value theorem: PID rejects a constant force disturbance completely."""
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    c = PID(Kp, Kp * 2 * np.pi * 4, Kd)
    res = simulate(
        RIGID, c, Step(0.0), SimConfig(t_end=1.5, disturbance=Disturbance(step=5.0, t0=0.01))
    )
    peak = np.abs(res.y).max()
    return (
        float(np.abs(res.y[-1, 0]) / peak),
        1e-6,
        "PID: residual / peak deflection under a 5 N step disturbance",
    )


def check_quintic():
    """Quintic boundary conditions and analytic peak velocity/acceleration."""
    q = Quintic(2e-3, 0.04)
    t = np.linspace(0, 0.04, 400001)
    r, rd, rdd = q(t)
    bc = max(
        abs(r[0]), abs(r[-1] - 2e-3) / 2e-3, abs(rd[0]), abs(rd[-1]), abs(rdd[0]), abs(rdd[-1])
    )
    vm = abs(rd.max() / (QUINTIC_VMAX * 2e-3 / 0.04) - 1)
    am = abs(rdd.max() / (QUINTIC_AMAX * 2e-3 / 0.04**2) - 1)
    fd = np.gradient(r, t)
    der = np.abs(fd[1:-1] - rd[1:-1]).max() / rd.max()
    return (
        float(max(bc, vm, am, der)),
        1e-8,
        ("quintic: boundary conditions, peak v = 15L/8T, peak a = 10L/(sqrt3 T^2), r' vs FD"),
    )


def check_scan_profile():
    """Scan trajectory: velocity is the derivative of position, constant in the window."""
    s = Scan(0.1, 0.02, 0.02)
    t = np.linspace(0, s.end_time, 200001)
    x, v, a = s(t)
    fd = np.gradient(x, t)
    t0, t1 = s.exposure_window
    win = (t > t0 + 1e-9) & (t < t1 - 1e-9)
    err = max(
        np.abs(fd[1:-1] - v[1:-1]).max() / 0.1,
        np.abs(v[win] - 0.1).max() / 0.1,
        np.abs(np.gradient(v, t)[1:-1] - a[1:-1]).max() / s.a_max,
    )
    return (
        float(err),
        1e-5,
        "scan: x' = v, v' = a (finite differences), v = v_scan in the exposure window",
    )


def check_resonance():
    """Two-mass resonance sqrt(kf (m1+m2)/(m1 m2)) vs the eigenvalues of A (bf=b=0)."""
    P = TwoMassPlant(bf=0.0, b1=0.0, b2=0.0)
    w = np.abs(np.linalg.eigvals(P.A).imag).max() / (2 * np.pi)
    return (
        float(abs(w / P.resonance_hz - 1)),
        1e-12,
        "two-mass free-free mode frequency vs closed form",
    )


def check_notch():
    """Pre-warped Tustin notch: exact depth zz/zp at the centre, unity at DC and Nyquist,
    and the direct-form filter equals its state-space form."""
    n = Notch(178.0, 0.02, 0.5, TS)
    g0, gc, gn = np.abs(n.response([0.0, 178.0, 0.5 / TS - 1e-9]))
    ss = n.ss().siso([50.0, 178.0, 900.0])
    err = max(
        abs(g0 - 1),
        abs(gc - 0.04),
        abs(gn - 1),
        np.abs(ss - n.response([50.0, 178.0, 900.0])).max(),
    )
    return (
        float(err),
        1e-9,
        "notch: |N| = 1 at DC/Nyquist, = zz/zp at the centre; DF-II = state space",
    )


def check_shaper():
    """ZV and ZVD shapers leave zero residual vibration at the design mode."""
    v = max(
        Shaper.zv(178.0, 0.02).residual_vibration(178.0, 0.02),
        Shaper.zvd(178.0, 0.02).residual_vibration(178.0, 0.02),
    )
    return float(v), 1e-12, "ZV/ZVD input shapers: residual vibration at the design mode"


def check_dare():
    """LQR: DARE residual and agreement with python-control's dlqr (if installed)."""
    d = TwoMassPlant().discretize(TS)
    Q = np.diag([0, 0, 1e12, 0])
    R = np.eye(1)
    K, P = dlqr(d.Ad, d.Bd, Q, R)
    A, B = d.Ad, d.Bd
    res = A.T @ P @ A - P - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A) + Q
    err = np.abs(res).max() / np.abs(P).max()
    try:
        import control

        Kc, *_ = control.dlqr(A, B, Q, R)
        err = max(err, np.abs(K - Kc).max() / np.abs(K).max())
    except ImportError:  # pragma: no cover
        pass
    return float(err), 1e-6, "discrete LQR: Riccati residual and gain vs python-control dlqr"


def check_kalman_covariance():
    """Steady-state Kalman: Monte-Carlo estimation error variance vs the filtered
    covariance (I - LC) P from the DARE."""
    d = RIGID.discretize(TS)
    W = d.Ed @ d.Ed.T * 0.5**2
    V = np.array([[(10e-9) ** 2]])
    L, P = kalman_gain(d.Ad, d.C, W + 1e-30 * np.eye(2), V)
    Pf = (np.eye(2) - L @ d.C) @ P
    rng = np.random.default_rng(1)
    N = 200000
    x = np.zeros(2)
    xp = np.zeros(2)
    errs = np.empty(N)
    for k in range(N):
        y = d.C @ x + 10e-9 * rng.standard_normal(1)
        xf = xp + L @ (y - d.C @ xp)
        errs[k] = x[0] - xf[0]
        w = 0.5 * rng.standard_normal(1)
        x = d.Ad @ x + d.Ed @ w
        xp = d.Ad @ xf
    var = np.var(errs[1000:])
    return (
        float(abs(var / Pf[0, 0] - 1)),
        3e-2,
        "Kalman: simulated position-error variance vs DARE covariance",
    )


def check_margins_vs_control():
    """Our margin computation vs python-control on the same discrete PID loop."""
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    d = RIGID.discretize(TS)
    Ps = lti.plant_ss(d.Ad, d.Bd, d.C, TS)
    K = PID(Kp, 0, Kd).linear_ss()
    m = lti.margins(Ps, K)
    try:
        import control
    except ImportError:  # pragma: no cover
        return None, 1e-3, "python-control not installed"
    import warnings

    Lsys = control.series(
        control.ss(K.A, K.B, -K.C, -K.D, TS), control.ss(Ps.A, Ps.B, Ps.C, Ps.D, TS)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm, pm, wg, wp = control.margin(Lsys)
    err = max(
        abs(pm - m.phase_margin_deg) / pm,
        abs(20 * np.log10(gm) - m.gain_margin_db) / m.gain_margin_db,
        abs(wp / (2 * np.pi) - m.f_gain_cross_hz) / m.f_gain_cross_hz,
    )
    return float(err), 1e-3, "phase/gain margin and crossover vs python-control margin()"


def check_linear_ss_matches_sim():
    """The PID's linear state-space reproduces the nonlinear implementation's output
    (no saturation, r = 0) sample by sample."""
    rng = np.random.default_rng(3)
    c = PID(5e4, 2e5, 900.0, notches=[Notch(178.0)])
    K = c.linear_ss()
    y = 1e-6 * rng.standard_normal(500)
    x = np.zeros(K.n)
    u_ss = np.empty(500)
    for k in range(500):
        u_ss[k] = (K.C @ x + K.D @ [y[k]])[0]
        x = K.A @ x + K.B[:, 0] * y[k]
    c.reset()
    c.y_prev = 0.0
    u = np.empty(500)
    for k in range(500):
        u[k] = c.compute((0.0, 0.0, 0.0), y[k])[0]
        c.commit(u[k])
    return (
        float(np.abs(u - u_ss).max() / np.abs(u).max()),
        1e-12,
        ("PID + notch: implementation vs its linear state-space (margins/poles use the latter)"),
    )


def check_lqg_linear_ss():
    """Same for the LQI + Kalman controller."""
    rng = np.random.default_rng(4)
    c = LQG.for_bandwidth(RIGID, 25, TS, use_feedforward=False)
    K = c.linear_ss()
    y = 1e-6 * rng.standard_normal(400)
    x = np.zeros(K.n)
    u_ss = np.empty(400)
    for k in range(400):
        u_ss[k] = (K.C @ x + K.D @ [y[k]])[0]
        x = K.A @ x + K.B[:, 0] * y[k]
    c.reset()
    c._x_ref0 = True  # start from a zero estimate like the state-space form
    u = np.empty(400)
    for k in range(400):
        u[k] = c.compute((np.zeros(1), np.zeros(1), np.zeros(1)), y[k])[0]
        c.commit(u[k])
    return (
        float(np.abs(u - u_ss).max() / np.abs(u).max()),
        1e-10,
        "LQI + Kalman: implementation vs linear state-space",
    )


def check_decoupling():
    """Two axes with force cross-talk: exact static decoupling removes the cross-axis
    response to a feedforward-driven move."""
    from .controllers import MultiAxisPID

    Kc = ((1.0, 0.08), (-0.05, 1.0))
    P = TwoAxisPlant(coupling=Kc)
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    q = Quintic(1e-3, 0.05)

    def run(dec):
        c = MultiAxisPID(
            [PID(Kp, 0, Kd, feedforward=RIGID), PID(Kp, 0, Kd, feedforward=RIGID)], decoupler=dec
        )
        return simulate(P, c, [q, Step(0.0)], SimConfig(t_end=0.1, u_max=np.inf))

    coupled = np.abs(run(None).y[:, 1]).max()
    dec = np.abs(run(P.decoupler()).y[:, 1]).max()
    return (
        float(dec / coupled),
        1e-12,
        "y-axis excursion with / without static decoupling (x moves 1 mm)",
    )


def check_friction_ivp():
    """Nonlinear friction plant with Fc -> 0 reduces to the linear ZOH result."""
    P = FrictionPlant(Fc=0.0)
    Kp, Kd = design_pd(5, 20, 0, 20, 0.8)
    a = simulate(RIGID, PID(Kp, 0, Kd), Quintic(1e-3, 0.03), SimConfig(t_end=0.04))
    b = simulate(P, PID(Kp, 0, Kd), Quintic(1e-3, 0.03), SimConfig(t_end=0.04))
    return (
        float(np.abs(a.y - b.y).max() / 1e-3),
        1e-9,
        "Coulomb-friction plant (Fc = 0) via solve_ivp vs linear ZOH",
    )


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    fn: object


CHECKS = [
    Check("zoh", "Exact ZOH discretisation", check_zoh_exact),
    Check("free", "Rigid free response", check_free_response),
    Check("msd", "Spring-mass-damper step", check_forced_msd),
    Check("ivp", "solve_ivp vs ZOH (closed loop)", check_ivp_vs_zoh),
    Check("friction", "Nonlinear plant (Fc = 0) vs linear", check_friction_ivp),
    Check("pd_poles", "PD closed-loop poles", check_pd_poles),
    Check("pd_step", "PD step vs 2nd-order closed form", check_pd_step),
    Check("integral", "Integral action rejects a constant force", check_integral_rejection),
    Check("quintic", "Quintic trajectory", check_quintic),
    Check("scan", "Scan trajectory", check_scan_profile),
    Check("resonance", "Two-mass resonance", check_resonance),
    Check("notch", "Notch filter", check_notch),
    Check("shaper", "Input shapers", check_shaper),
    Check("dare", "Discrete LQR (DARE)", check_dare),
    Check("kalman", "Kalman covariance", check_kalman_covariance),
    Check("margins", "Stability margins vs python-control", check_margins_vs_control),
    Check("pid_ss", "PID linear model = implementation", check_linear_ss_matches_sim),
    Check("lqg_ss", "LQI linear model = implementation", check_lqg_linear_ss),
    Check("decouple", "Two-axis static decoupling", check_decoupling),
]


def run_validation(progress=None) -> list[dict]:
    rows = []
    for i, c in enumerate(CHECKS):
        if progress:
            progress(i, len(CHECKS), c.title)
        t0 = time.perf_counter()
        val, tol, detail = c.fn()
        rows.append(
            {
                "key": c.key,
                "check": c.title,
                "measured": val,
                "tolerance": tol,
                "passed": None if val is None else bool(val <= tol),
                "detail": detail,
                "seconds": time.perf_counter() - t0,
            }
        )
    if progress:
        progress(len(CHECKS), len(CHECKS), "done")
    return rows
