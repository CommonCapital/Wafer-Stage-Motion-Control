"""Controller design and implementation: PD/PID, notch, LQR/LQI with Kalman filter."""

import numpy as np
import pytest

from waferstage import lti
from waferstage.controllers import LQG, Notch, design_pd, dlqr, kalman_gain
from waferstage.model import make_controller
from waferstage.plants import RigidPlant, TwoMassPlant
from waferstage.runner import loop_analysis
from waferstage.simulate import Disturbance, SimConfig, simulate
from waferstage.trajectory import Step


def test_design_pd_manual_values():
    Kp, Kd = design_pd(5.0, 20.0, 0.0, 20.0, 0.8)
    assert Kp == pytest.approx(78956.835, rel=1e-6)
    assert Kd == pytest.approx(985.30, rel=1e-4)


def test_notch_response():
    n = Notch(178.0, zeta_zero=0.02, zeta_pole=0.5, Ts=1e-4)
    H = n.response(np.array([1.0, 178.0, 4000.0]))
    assert abs(H[0]) == pytest.approx(1.0, abs=1e-3)
    assert abs(H[1]) == pytest.approx(0.04, rel=1e-6)  # depth zeta_zero / zeta_pole
    # time-domain implementation equals its state-space model
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    n.reset()
    y = np.array([n.step(v) for v in x])
    ss = n.ss()
    s = np.zeros(ss.n)
    y2 = []
    for v in x:
        y2.append((ss.C @ s + ss.D[:, 0] * v)[0])
        s = ss.A @ s + ss.B[:, 0] * v
    assert np.allclose(y, y2, atol=1e-12)


def test_dlqr_matches_python_control():
    control = pytest.importorskip("control")
    P = RigidPlant()
    d = P.discretize(1e-4)
    Q, R = np.diag([1e9, 0.0]), np.eye(1)
    K, _ = dlqr(d.Ad, d.Bd, Q, R)
    K2, *_ = control.dlqr(d.Ad, d.Bd, Q, R)
    assert np.allclose(K, K2, rtol=1e-9)


def test_kalman_gain_is_stabilising():
    P = TwoMassPlant()
    d = P.discretize(1e-4)
    L, _ = kalman_gain(d.Ad, d.C, d.Ed @ d.Ed.T, 1e-18 * np.eye(1))
    est = d.Ad @ (np.eye(4) - L @ d.C)
    assert np.max(np.abs(np.linalg.eigvals(est))) < 1


def test_lq_bandwidth_rule_places_poles():
    """For m x'' = u, Q = diag(m^2 wn^4, 0), R = 1 gives a Butterworth pair at wn."""
    P = RigidPlant(b=0.0)
    c = LQG.for_bandwidth(P, 20.0, 1e-4, integral=False)
    d = P.discretize(1e-4)
    p = np.log(np.linalg.eigvals(d.Ad - d.Bd @ c.Kx)) / 1e-4
    assert np.allclose(np.abs(p), 2 * np.pi * 20, rtol=5e-3)
    assert np.allclose(np.abs(np.cos(np.angle(-p))), np.sqrt(0.5), rtol=5e-3)


def test_pd_margins_rigid():
    m = loop_analysis(RigidPlant(), make_controller("PD", RigidPlant()), 1e-4)
    assert m["stable_linear"]
    assert 60 < m["phase_margin_deg"] < 75
    assert 35 < m["gain_margin_db"] < 45


def test_flexible_pid_needs_notch():
    P = TwoMassPlant()
    without = loop_analysis(P, make_controller("PD", P, notch=False), 1e-4)
    with_n = loop_analysis(P, make_controller("PD", P, notch=True), 1e-4)
    assert not without["stable_linear"]
    assert with_n["stable_linear"] and with_n["gain_margin_db"] > 6


def test_loop_transfer_recovery_restores_lqg_margin():
    """A plain Kalman filter erases the LQR margins on the flexible stage; LTR restores them."""
    P = TwoMassPlant()
    plain = loop_analysis(P, make_controller("LQR+FF", P, w_input=0.0), 1e-4)
    ltr = loop_analysis(P, make_controller("LQR+FF", P, w_input=1.0), 1e-4)
    assert plain["gain_margin_db"] < 2
    assert ltr["gain_margin_db"] > 15 and ltr["phase_margin_deg"] > 45


@pytest.mark.parametrize("name", ["PID", "LQI"])
def test_integral_rejects_constant_force(name):
    P = RigidPlant()
    c = make_controller(name, P)
    res = simulate(P, c, Step(0.0), SimConfig(t_end=1.5, disturbance=Disturbance(step=5.0)))
    assert abs(res.e[-1, 0]) < 1e-9
    pd = simulate(
        P,
        make_controller("PD", P),
        Step(0.0),
        SimConfig(t_end=1.5, disturbance=Disturbance(step=5.0)),
    )
    assert abs(pd.e[-1, 0]) == pytest.approx(5.0 / c.Kp if name == "PID" else 5 / 78956.8, rel=0.05)


def test_anti_windup_reduces_overshoot():
    P = RigidPlant()
    ov = {}
    for aw in ("none", "conditional", "backcalc"):
        c = make_controller("PID", P, anti_windup=aw)
        res = simulate(P, c, Step(1e-3), SimConfig(t_end=0.4))
        ov[aw] = (res.y[:, 0].max() - 1e-3) / 1e-3
        assert np.max(np.abs(res.u)) <= 50 + 1e-12
    assert ov["conditional"] < ov["none"] and ov["backcalc"] < ov["none"]


def test_linear_models_match_implementations():
    """The y -> u state-space models used for margins equal the time-domain code."""
    rng = np.random.default_rng(0)
    y = 1e-6 * rng.standard_normal(300)
    y[0] = 0.0  # the PID starts its velocity estimate from the first sample
    for name, P in (("PID", RigidPlant()), ("PD", TwoMassPlant()), ("LQI", TwoMassPlant())):
        c = make_controller(name, P, notch=True)
        c.reset()
        u = []
        for v in y:
            u.append(c.compute((np.zeros(1),) * 3, np.array([v]))[0])
            c.commit(np.array([u[-1]]))
        ss = c.linear_ss()
        s = np.zeros(ss.n)
        u2 = []
        for v in y:
            u2.append((ss.C @ s + ss.D[:, 0] * v)[0])
            s = ss.A @ s + ss.B[:, 0] * v
        assert np.allclose(u, u2, rtol=1e-9, atol=1e-9 * np.max(np.abs(u))), name


def test_margins_vs_python_control():
    control = pytest.importorskip("control")
    P = RigidPlant()
    c = make_controller("PD", P)
    d = P.discretize(1e-4)
    Ps = lti.plant_ss(d.Ad, d.Bd, d.C, 1e-4)
    K = c.linear_ss()
    m = lti.margins(Ps, K)
    sysP = control.ss(d.Ad, d.Bd, d.C, 0, 1e-4)
    sysK = control.ss(K.A, K.B, -K.C, -K.D, 1e-4)
    gm, pm, *_ = control.margin(sysK * sysP)
    assert m.phase_margin_deg == pytest.approx(pm, abs=1e-3)
    assert m.gain_margin_db == pytest.approx(20 * np.log10(gm), abs=1e-3)
