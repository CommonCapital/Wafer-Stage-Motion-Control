"""Closed-loop behaviour: the manual's benchmark, feedforward, flexible modes, two axes,
delay, saturation and the validation suite."""

import numpy as np
import pytest

from waferstage.metrics import overshoot_pct, settling_time, summarize
from waferstage.model import make_controller
from waferstage.plants import (
    FrictionPlant,
    RigidPlant,
    TwoAxisPlant,
    TwoMassPlant,
    step_response_2nd_order,
)
from waferstage.simulate import SimConfig, simulate
from waferstage.trajectory import Quintic, Scan, Septic, Step
from waferstage.validation import run_validation


def test_validation_suite_passes():
    rows = run_validation()
    failed = [r["check"] for r in rows if r["passed"] is False]
    assert not failed, failed
    assert len(rows) >= 19


def test_pd_small_step_matches_second_order():
    """Without saturation and derivative filtering, the PD loop is the designed 2nd-order
    system (wn = 2 pi 20, zeta = 0.8): overshoot exp(-pi zeta / sqrt(1 - zeta^2)) = 1.52 %."""
    P = RigidPlant()
    c = make_controller("PD", P, deriv_cutoff_hz=None)
    res = simulate(P, c, Step(1e-4), SimConfig(t_end=0.3))
    ref = step_response_2nd_order(2 * np.pi * 20, 0.8, 1e-4, res.t)
    assert np.max(np.abs(res.y[:, 0] - ref)) / 1e-4 < 0.01
    # sampling (Ts = 0.1 ms) and the 1-sample derivative lag shave ~0.1 % off
    assert overshoot_pct(res.y[:, 0], 1e-4, 1e-4) == pytest.approx(1.52, abs=0.15)


def test_benchmark_step_saturates_and_meets_overshoot():
    P = RigidPlant()
    res = simulate(P, make_controller("PD", P), Step(1e-3), SimConfig(t_end=0.3))
    m = summarize(res)
    assert m["limit_violation"]  # Kp * 1 mm = 79 N > 50 N: the command saturates
    assert np.max(np.abs(res.u)) <= 50.0
    assert m["overshoot_pct"] < 5
    assert 0.02 < m["settling_time"] < 0.05


def test_feedforward_improves_rms_by_more_than_30_percent():
    P = RigidPlant()
    q = Quintic(10e-3, 0.1)
    cfg = SimConfig(t_end=0.2)
    pd = summarize(simulate(P, make_controller("PD", P), q, cfg))
    ff = summarize(simulate(P, make_controller("PD+FF", P), q, cfg))
    assert 1 - ff["rms_error_move"] / pd["rms_error_move"] > 0.3
    assert ff["rms_error_move"] < 5e-9  # exact model: nm-level tracking
    assert not ff["limit_violation"]


def test_feedforward_with_mass_error_still_helps():
    P = RigidPlant()
    true = P.scaled(mass=1.2, damping=0.8)
    q = Quintic(10e-3, 0.1)
    pd = summarize(simulate(true, make_controller("PD", P), q, SimConfig(t_end=0.2)))
    ff = summarize(simulate(true, make_controller("PD+FF", P), q, SimConfig(t_end=0.2)))
    assert 1 - ff["rms_error_move"] / pd["rms_error_move"] > 0.7


@pytest.mark.parametrize("name", ["PD+FF", "LQR+FF", "LQI+FF"])
def test_flexible_stage_septic_snap_feedforward(name):
    P = TwoMassPlant()
    res = simulate(
        P, make_controller(name, P, notch=True), Septic(10e-3, 0.12), SimConfig(t_end=0.2)
    )
    m = summarize(res)
    assert m["rms_error_move"] < 5e-9 and m["peak_error_after"] < 1e-8
    # rigid-body feedforward alone leaves ~1 um of flexible error
    rigid = TwoMassPlant(ff_flexible=False)
    m2 = summarize(
        simulate(
            rigid,
            make_controller(name, rigid, notch=True),
            Septic(10e-3, 0.12),
            SimConfig(t_end=0.2),
        )
    )
    assert m2["rms_error_move"] > 50 * m["rms_error_move"]


def test_ivp_and_zoh_agree():
    P = TwoMassPlant()
    c = make_controller("PD+FF", P, notch=True)
    q = Septic(1e-3, 0.03)
    a = simulate(P, c, q, SimConfig(t_end=0.04))
    b = simulate(P, c, q, SimConfig(t_end=0.04, method="ivp"))
    assert np.max(np.abs(a.y - b.y)) < 1e-12


def test_friction_plant_runs_and_integral_removes_friction_error():
    P = FrictionPlant(Fc=2.0)
    q = Quintic(1e-3, 0.05)
    cfg = SimConfig(t_end=0.3, method="ivp", rtol=1e-8, atol=1e-12)
    pd = summarize(simulate(P, make_controller("PD+FF", P), q, cfg))
    pid = summarize(simulate(P, make_controller("PID+FF", P), q, cfg))
    assert pid["final_error"] < 0.2 * pd["final_error"]


def test_two_axis_decoupling():
    P = TwoAxisPlant(RigidPlant(), RigidPlant(), ((1, 0.05), (0.05, 1)))
    refs = [Quintic(10e-3, 0.1), Step(0.0)]
    dec = simulate(P, make_controller("PD+FF", P, decouple=True), refs, SimConfig(t_end=0.15))
    raw = simulate(P, make_controller("PD+FF", P, decouple=False), refs, SimConfig(t_end=0.15))
    assert np.max(np.abs(raw.e[:, 1])) > 1e-6  # x forces leak into y
    assert np.max(np.abs(dec.e[:, 1])) < 1e-9


def test_lqg_handles_coupling_inherently():
    P = TwoAxisPlant(RigidPlant(), RigidPlant(), ((1, 0.05), (0.05, 1)))
    res = simulate(
        P,
        make_controller("LQI+FF", P),
        [Quintic(10e-3, 0.1), Quintic(-5e-3, 0.1)],
        SimConfig(t_end=0.15),
    )
    assert np.max(np.abs(res.e)) < 1e-8


def test_delay_compensation_removes_velocity_lag():
    """An uncompensated d-sample sensor delay makes the stage run v d Ts ahead at
    constant velocity; comparing with the delayed reference removes that bias."""
    P = RigidPlant()
    sc = Scan(0.1, 0.02, 0.05)
    a, b = sc.exposure_window
    out = {}
    for comp in (0, 2):
        res = simulate(
            P,
            make_controller("PD+FF", P),
            sc,
            SimConfig(t_end=0.1, delay=2, delay_compensation=comp),
        )
        sel = (res.t > a + 0.03) & (res.t < b)
        out[comp] = res.e[sel, 0].mean()
    assert out[0] == pytest.approx(-0.1 * 2e-4, rel=0.05)
    assert abs(out[2]) < 1e-8


def test_noise_is_reproducible():
    P = RigidPlant()
    c = make_controller("PD", P)
    cfg = SimConfig(t_end=0.05, noise_rms=50e-9, seed=7)
    a = simulate(P, c, Step(1e-4), cfg)
    b = simulate(P, c, Step(1e-4), cfg)
    assert np.array_equal(a.y, b.y)
    assert np.std(a.y_meas[:, 0] - a.y[:, 0]) == pytest.approx(50e-9, rel=0.1)


def test_settling_time_definition():
    t = np.linspace(0, 1, 1001)
    y = 1 - np.exp(-t / 0.1)
    assert settling_time(t, y, 1.0, 1.0) == pytest.approx(0.1 * np.log(50), abs=2e-3)
