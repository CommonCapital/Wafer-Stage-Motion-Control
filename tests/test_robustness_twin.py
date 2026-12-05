"""Monte Carlo, sweeps and the lithography digital twin."""

import numpy as np
import pytest

from waferstage.model import make_controller
from waferstage.montecarlo import Ranges, draw_trials, linear_stability, monte_carlo, sweep
from waferstage.plants import RigidPlant, TwoMassPlant
from waferstage.runner import aggregate, litho_available
from waferstage.simulate import SimConfig
from waferstage.trajectory import Quintic
from waferstage.twin import (
    exposure_kernel,
    scan_trace,
    sinusoid_blur_factor,
    time_average_image,
    window_stats,
)


def _fac(names):
    return {n: (lambda m, n=n: make_controller(n, m, notch=True)) for n in names}


def test_trials_are_seeded_and_in_range():
    a, b = draw_trials(50, seed=3), draw_trials(50, seed=3)
    assert a == b
    assert draw_trials(50, seed=4) != a
    r = Ranges()
    for t in a:
        assert r.mass[0] <= t["mass"] <= r.mass[1]
        assert r.noise[0] <= t["noise"] <= r.noise[1]
        assert t["delay"] in (0, 1, 2, 3)


def test_monte_carlo_is_paired_and_aggregates():
    rows = monte_carlo(
        RigidPlant(),
        _fac(["PD", "PD+FF"]),
        Quintic(5e-3, 0.08),
        SimConfig(t_end=0.12),
        n=4,
        seed=1,
        t_move_end=0.08,
    )
    assert len(rows) == 8
    pd = [r for r in rows if r["controller"] == "PD"]
    ff = [r for r in rows if r["controller"] == "PD+FF"]
    assert [r["seed"] for r in pd] == [r["seed"] for r in ff]  # common random numbers
    agg = {a["controller"]: a for a in aggregate(rows, "PD")}
    assert agg["PD"]["stable_fraction"] == 1.0
    assert agg["PD+FF"]["improvement_median_pct"] > 30
    assert 0 <= agg["PD+FF"]["pass_fraction"] <= 1


def test_sweep_detects_delay_instability():
    # PD crossover ~34 Hz with ~57 deg of phase margin: 10 ms of delay (100 samples) costs
    # ~120 deg there
    rows = sweep(
        TwoMassPlant(), _fac(["PD"]), Quintic(1e-3, 0.05), SimConfig(t_end=0.06), "delay", [0, 100]
    )
    assert rows[0]["stable"] and not rows[1]["stable"]


def test_linear_stability_without_notch():
    P = TwoMassPlant()
    stable, rho = linear_stability(P, make_controller("PD", P), 1e-4, 0)
    assert not stable and rho > 1


def test_exposure_kernel_integer_shift_is_a_roll():
    rng = np.random.default_rng(0)
    I = rng.random((32, 48))
    out = time_average_image(I, 1.0, [3.0], [-2.0])
    assert np.allclose(out, np.roll(np.roll(I, 3, axis=1), -2, axis=0), atol=1e-12)
    assert np.allclose(time_average_image(I, 1.0, [0.0, 0.0], [0.0, 0.0]), I)


def test_gaussian_jitter_blurs_a_sinusoid_as_predicted():
    n, pixel, period = 256, 1.0, 32.0
    x = np.arange(n) * pixel
    I = np.tile(1 + np.cos(2 * np.pi * x / period), (4, 1))
    rng = np.random.default_rng(1)
    s = 3.0
    dx = s * rng.standard_normal(20000)
    out = time_average_image(I, pixel, dx, np.zeros_like(dx))
    mod = (out.max() - out.min()) / 2
    assert mod == pytest.approx(sinusoid_blur_factor(s, period), rel=0.02)
    K = exposure_kernel(np.array([1 / period]), np.array([0.0]), dx, np.zeros_like(dx))
    assert abs(K[0]) == pytest.approx(sinusoid_blur_factor(s, period), rel=0.02)


def test_window_stats():
    d = np.c_[np.full(100, 2.0), np.linspace(-1, 1, 100)]
    st = window_stats(d)
    assert np.allclose(st["ma"], [2.0, 0.0]) and st["msd"][0] == 0.0
    assert st["rms"][1] == pytest.approx(np.sqrt(np.mean(np.linspace(-1, 1, 100) ** 2)))


def test_scan_trace_nominal_is_nm_level():
    tr = scan_trace(0.1, "PD+FF")
    assert tr.tau == pytest.approx(0.02)
    assert len(tr.t) == pytest.approx(201, abs=1)
    st = window_stats(np.c_[tr.dx, tr.dy])
    assert np.all(np.abs(st["ma"]) < 5e-9) and np.all(st["msd"] < 5e-9)
    assert np.max(np.abs(tr.sim.u)) <= 50


@pytest.mark.litho
@pytest.mark.skipif(not litho_available(), reason="lithography model not installed")
def test_twin_image_and_cd():
    from waferstage.runner import jitter_study

    rows = jitter_study([0, 10, 30], n_samples=200)
    assert rows[0]["cd_error_nm"] == pytest.approx(0.0, abs=1e-6)
    c = [r["contrast_ratio"] for r in rows]
    assert c[0] == pytest.approx(1.0) and c[0] > c[1] > c[2]
    # the aerial image of 100 nm L/S is (nearly) a single harmonic: theory applies
    for r in rows:
        assert r["contrast_ratio"] == pytest.approx(r["blur_factor_theory"], abs=0.03)
