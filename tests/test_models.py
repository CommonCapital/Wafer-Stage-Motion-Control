"""Plant models, discretisation and reference trajectories."""

import numpy as np
import pytest
from scipy.signal import cont2discrete

from waferstage.plants import (
    RigidPlant,
    TwoAxisPlant,
    TwoMassPlant,
    free_response_rigid,
    step_response_msd,
    zoh,
)
from waferstage.simulate import SimConfig, simulate
from waferstage.trajectory import (
    QUINTIC_AMAX,
    QUINTIC_VMAX,
    Quintic,
    Scan,
    Septic,
    Shaped,
    Shaper,
    Sinusoid,
    Step,
)


class _Zero:
    n_axes = 1

    def reset(self):
        pass

    def compute(self, ref, y, ref_ff=None):
        return np.zeros(1)

    def commit(self, u):
        pass


def test_zoh_matches_scipy():
    P = TwoMassPlant()
    Ad, Bd = zoh(P.A, P.B, 1e-4)
    A2, B2, *_ = cont2discrete((P.A, P.B, P.C, np.zeros((1, 1))), 1e-4, "zoh")
    assert np.allclose(Ad, A2, atol=1e-13) and np.allclose(Bd, B2, atol=1e-17)


def test_rigid_free_response_analytic():
    P = RigidPlant()
    res = simulate(P, _Zero(), Step(0.0), SimConfig(t_end=0.2), z0=[1e-3, 0.05])
    ref = free_response_rigid(P.m, P.b, 1e-3, 0.05, res.t)
    assert np.max(np.abs(res.y[:, 0] - ref)) < 1e-12


@pytest.mark.parametrize("b", [5.0, 2 * np.sqrt(5 * 1e4), 1500.0])
def test_spring_mass_damper_all_regimes(b):
    """Under-, critically and over-damped step responses of m x'' + b x' + k x = F."""
    P = RigidPlant(m=5.0, b=b, k=1e4)

    class Const(_Zero):
        def compute(self, ref, y, ref_ff=None):
            return np.array([2.0])

    res = simulate(P, Const(), Step(0.0), SimConfig(t_end=0.3))
    ref = step_response_msd(P.m, P.b, P.k, 2.0, res.t)
    assert np.max(np.abs(res.y[:, 0] - ref)) < 1e-12


def test_two_mass_modes():
    P = TwoMassPlant()
    assert P.resonance_hz == pytest.approx(177.94, abs=0.01)
    assert P.antiresonance_hz == pytest.approx(159.15, abs=0.01)
    w = 2 * np.pi * P.resonance_hz
    poles = P.poles()
    assert np.min(np.abs(np.abs(poles) - w)) / w < 1e-3  # lightly damped pair at the mode
    assert np.sum(np.abs(poles) < 1e-9) == 1  # one rigid-body integrator


def test_scaling_preserves_structure():
    P = TwoMassPlant().scaled(mass=1.2, damping=0.8)
    assert P.total_mass == pytest.approx(6.0)
    assert P.bf == pytest.approx(32.0)
    T = TwoAxisPlant(RigidPlant(), RigidPlant(), ((1, 0.05), (0.05, 1))).scaled(mass=0.8)
    assert T.x.m == pytest.approx(4.0) and T.Kc[0, 1] == 0.05


@pytest.mark.parametrize("cls", [Quintic, Septic])
def test_rest_to_rest_boundary_conditions(cls):
    q = cls(L=2e-3, T=0.05, t0=0.01)
    t = np.array([0.0, 0.01, 0.06, 0.1])
    r, rd, rdd = q(t)
    assert np.allclose(r, [0, 0, 2e-3, 2e-3]) and np.allclose(rd, 0) and np.allclose(rdd, 0)
    # derivatives are consistent (central differences inside the move)
    tt = np.linspace(0.012, 0.058, 50)
    h = 1e-7
    for k, (lo, hi) in enumerate([(0, 1), (1, 2)]):
        num = (q(tt + h)[lo] - q(tt - h)[lo]) / (2 * h)
        assert np.allclose(num, q(tt)[hi], rtol=1e-6, atol=1e-9 * 10**k)
    j, s = q.high(tt)
    assert np.allclose((q(tt + h)[2] - q(tt - h)[2]) / (2 * h), j, rtol=1e-5)
    assert np.allclose((q.high(tt + h)[0] - q.high(tt - h)[0]) / (2 * h), s, rtol=1e-5)


def test_quintic_peaks():
    q = Quintic(L=1e-2, T=0.1)
    t = np.linspace(0, 0.1, 200001)
    r, rd, rdd = q(t)
    assert rd.max() == pytest.approx(QUINTIC_VMAX * 1e-2 / 0.1, rel=1e-8)
    assert np.abs(rdd).max() == pytest.approx(QUINTIC_AMAX * 1e-2 / 0.01, rel=1e-6)


def test_septic_jerk_continuous_quintic_not():
    q, s = Quintic(1e-2, 0.1), Septic(1e-2, 0.1)
    eps = 1e-9
    assert abs(q.high(np.array([eps]))[0][0]) > 100  # jerk jumps to 60 L / T^3
    assert abs(s.high(np.array([eps]))[0][0]) < 1e-3  # jerk starts at zero
    assert s.v_max == pytest.approx(35 / 16 * 0.1, rel=1e-12)


def test_min_time_respects_force_limit():
    T = Quintic.min_time(10e-3, 5.0, 20.0, 50.0, margin=0.8)
    assert Quintic(10e-3, T).peak_force(5.0, 20.0) == pytest.approx(40.0, rel=1e-6)


def test_scan_profile():
    sc = Scan(v_scan=0.1, T_acc=0.02, T_scan=0.03)
    t = np.linspace(0, sc.end_time, 70001)
    r, rd, rdd = sc(t)
    a, b = sc.exposure_window
    inside = (t > a) & (t < b)
    assert np.allclose(rd[inside], 0.1)
    assert np.allclose(rdd[inside], 0.0)
    # position is the exact integral of velocity
    integral = np.concatenate([[0], np.cumsum((rd[1:] + rd[:-1]) / 2 * np.diff(t))])
    assert np.max(np.abs(integral - r)) < 1e-10
    assert np.abs(rdd).max() == pytest.approx(sc.a_max, rel=1e-6)


@pytest.mark.parametrize("kind", ["zv", "zvd"])
def test_input_shapers_cancel_mode(kind):
    f, z = 178.0, 0.02
    sh = getattr(Shaper, kind)(f, z)
    assert sum(sh.amplitudes) == pytest.approx(1.0)
    assert sh.residual_vibration(f, z) < 1e-12
    if kind == "zvd":  # robust: 5 % frequency error leaves < 1 % vibration
        assert sh.residual_vibration(1.05 * f, z) < 0.01
    sd = Shaped(Quintic(1e-3, 0.05), sh)
    assert sd.end_time == pytest.approx(0.05 + sh.duration)
    assert sd.final == pytest.approx(1e-3)


def test_sinusoid_derivatives():
    s = Sinusoid(1e-6, 50.0)
    t = np.linspace(0, 0.05, 101)
    r, rd, rdd = s(t)
    assert np.allclose(rdd, -((2 * np.pi * 50) ** 2) * r)
