"""Robustness: one-at-a-time parameter sweeps and seeded Monte Carlo trials.

Declared distributions (the manual's ranges), drawn independently per trial:

* mass factor ``U(0.8, 1.2)`` applied to every mass of the *true* plant;
* damping factor ``U(0.8, 1.2)`` applied to every damper;
* sensor noise RMS ``U(0, 100 nm)``;
* sensor delay ``{0, 1, 2, 3}`` samples, uniform.

Controllers are always designed on the *nominal* model; every controller sees the
same trials (common random numbers), so differences between controllers are paired.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import lti
from .metrics import summarize
from .simulate import SimConfig, simulate


@dataclass(frozen=True)
class Ranges:
    mass: tuple = (0.8, 1.2)
    damping: tuple = (0.8, 1.2)
    noise: tuple = (0.0, 100e-9)
    delay: tuple = (0, 3)  # inclusive


def draw_trials(n: int, seed: int = 0, ranges: Ranges = Ranges()) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        {
            "trial": i,
            "mass": float(rng.uniform(*ranges.mass)),
            "damping": float(rng.uniform(*ranges.damping)),
            "noise": float(rng.uniform(*ranges.noise)),
            "delay": int(rng.integers(ranges.delay[0], ranges.delay[1] + 1)),
            "seed": int(rng.integers(0, 2**31 - 1)),
        }
        for i in range(n)
    ]


def linear_stability(true_plant, controller, Ts: float, delay: int) -> tuple[bool, float]:
    """Closed-loop stability of the linear loop (true plant, controller's linear part,
    sensor delay) and the spectral radius."""
    d = true_plant.discretize(Ts)
    Ps = lti.plant_ss(d.Ad, d.Bd, d.C, Ts)
    p = lti.closed_loop_poles(Ps, controller.linear_ss(), delay)
    rho = float(np.max(np.abs(p)))
    return rho < 1 - 1e-9, rho


def run_trial(
    true_plant, controller, reference, base_cfg: SimConfig, trial: dict, t_move_end=None
) -> dict:
    cfg = replace(base_cfg, noise_rms=trial["noise"], delay=trial["delay"], seed=trial["seed"])
    stable, rho = linear_stability(true_plant, controller, cfg.Ts, trial["delay"])
    res = simulate(true_plant, controller, reference, cfg)
    m = summarize(res, t_move_end=t_move_end)
    blown = not np.all(np.isfinite(res.y)) or m["peak_error"] > 1.0
    return {**trial, **m, "stable": stable and not blown, "spectral_radius": rho}


def monte_carlo(
    nominal,
    controllers: dict,
    reference,
    base_cfg: SimConfig,
    n: int = 100,
    seed: int = 0,
    ranges: Ranges = Ranges(),
    t_move_end=None,
    progress=None,
) -> list[dict]:
    """``controllers`` maps a name to a factory ``f(nominal_model) -> controller``."""
    trials = draw_trials(n, seed, ranges)
    built = {name: f(nominal) for name, f in controllers.items()}
    rows = []
    for i, tr in enumerate(trials):
        P = nominal.scaled(mass=tr["mass"], damping=tr["damping"])
        for name, c in built.items():
            rows.append(
                {"controller": name, **run_trial(P, c, reference, base_cfg, tr, t_move_end)}
            )
        if progress:
            progress(i + 1, n)
    return rows


def sweep(
    nominal, controllers: dict, reference, base_cfg: SimConfig, param: str, values, t_move_end=None
) -> list[dict]:
    """One-at-a-time sweep of ``param`` in {mass, damping, noise, delay}; the others
    stay nominal (noise 0, delay 0, factors 1)."""
    built = {name: f(nominal) for name, f in controllers.items()}
    rows = []
    for v in values:
        tr = {"trial": 0, "mass": 1.0, "damping": 1.0, "noise": 0.0, "delay": 0, "seed": 0}
        tr[param] = v
        P = nominal.scaled(mass=tr["mass"], damping=tr["damping"])
        for name, c in built.items():
            rows.append(
                {
                    "controller": name,
                    "param": param,
                    "value": v,
                    **run_trial(P, c, reference, base_cfg, tr, t_move_end),
                }
            )
    return rows
