"""Build plants, controllers, references and simulation settings from plain dictionaries
(the YAML configs, the CLI and the front end all go through here).

Controller names (``make_controller``)::

    PD          pole-placement PD (manual tuning: f_n, zeta)
    PID         PD + integral (zero at f_i), conditional anti-windup
    PD+FF       PD + rigid-body acceleration feedforward m r'' + b r' + k r
    PID+FF      PID + feedforward
    LQR+FF      discrete LQR state feedback + Kalman estimator + feedforward
    LQI         LQR with integral augmentation (no feedforward)
    LQI+FF      LQI + feedforward

Options (dict keys): ``f_n`` [Hz], ``zeta``, ``f_i`` [Hz], ``deriv_cutoff_hz``,
``anti_windup``, ``notch`` (bool or Hz), ``lq_bandwidth`` [Hz], ``w_force``, ``v_sensor``,
``w_input`` (LQG loop-transfer-recovery noise [N^2], 0 = plain Kalman filter),
``decouple`` (two-axis PID: apply the inverse nominal coupling, default true).
"""

from __future__ import annotations

import numpy as np

from .controllers import LQG, PID, MultiAxisPID, Notch, design_pd
from .plants import FrictionPlant, RigidPlant, TwoAxisPlant, TwoMassPlant
from .simulate import Disturbance, SimConfig
from .trajectory import Quintic, Scan, Septic, Shaped, Shaper, Sinusoid, Step

CONTROLLERS = ("PD", "PID", "PD+FF", "PID+FF", "LQR+FF", "LQI", "LQI+FF")
DEFAULTS = {
    "f_n": 20.0,
    "zeta": 0.8,
    "f_i": 4.0,
    "deriv_cutoff_hz": 1000.0,
    "anti_windup": "conditional",
    "notch": False,
    "lq_bandwidth": 20.0,
    "w_force": 0.1**2,
    "v_sensor": (1e-9) ** 2,
    "w_input": 1.0,
    "decouple": True,
}


def make_plant(cfg: dict):
    kind = cfg.get("type", "rigid")
    p = {k: float(v) for k, v in cfg.items() if k not in ("type", "x", "y", "coupling")}
    if kind == "rigid":
        return RigidPlant(**p)
    if kind == "friction":
        return FrictionPlant(**p)
    if kind == "two_mass":
        return TwoMassPlant(**p)
    if kind == "two_axis":
        return TwoAxisPlant(
            make_plant(cfg.get("x", {})),
            make_plant(cfg.get("y", {})),
            tuple(tuple(map(float, r)) for r in cfg.get("coupling", ((1, 0), (0, 1)))),
        )
    raise ValueError(f"unknown plant type '{kind}'")


def _axis_models(plant):
    return [plant.x, plant.y] if isinstance(plant, TwoAxisPlant) else [plant]


def _pid_for(axis, name, o, Ts, u_max):
    Kp, Kd = design_pd(axis.m, axis.b, getattr(axis, "k", 0.0), o["f_n"], o["zeta"])
    Ki = Kp * 2 * np.pi * o["f_i"] if name.startswith("PID") else 0.0
    notches = []
    if o["notch"] and isinstance(axis, TwoMassPlant):
        f = axis.resonance_hz if o["notch"] is True else float(o["notch"])
        notches = [Notch(f, Ts=Ts)]
    return PID(
        Kp,
        Ki,
        Kd,
        Ts=Ts,
        deriv_cutoff_hz=o["deriv_cutoff_hz"],
        anti_windup=o["anti_windup"],
        u_max=u_max,
        feedforward=axis if name.endswith("+FF") else None,
        notches=notches,
    )


def make_controller(name: str, model, Ts: float = 1e-4, u_max: float = 50.0, **opts):
    """Controller ``name`` designed on the (nominal) ``model``."""
    if name not in CONTROLLERS:
        raise ValueError(f"unknown controller '{name}' (choose from {', '.join(CONTROLLERS)})")
    o = {**DEFAULTS, **opts}
    if name.startswith("PD") or name.startswith("PID"):
        axes = _axis_models(model)
        pids = [_pid_for(a, name, o, Ts, u_max) for a in axes]
        if len(pids) == 1:
            return pids[0]
        M = model.decoupler() if o["decouple"] else np.eye(len(pids))
        return MultiAxisPID(pids, decoupler=M)
    integral = name.startswith("LQI")
    ff = name.endswith("+FF")
    return lq_for_bandwidth(
        model,
        o["lq_bandwidth"],
        Ts,
        integral=integral,
        use_feedforward=ff,
        w_force=o["w_force"],
        v_sensor=o["v_sensor"],
        w_input=o["w_input"],
        u_max=u_max,
    )


def lq_for_bandwidth(model, f_bw, Ts, integral=True, **kw) -> LQG:
    """LQ weights from the rigid-body Butterworth rule (see :meth:`LQG.for_bandwidth`),
    applied to every measured axis."""
    if not isinstance(model, TwoAxisPlant):
        return LQG.for_bandwidth(model, f_bw, Ts, integral=integral, **kw)
    wn = 2 * np.pi * f_bw
    qs = []
    q_axis = []
    for ax in _axis_models(model):
        q = ax.total_mass**2 * wn**4
        s = [0.0] * ax.n_states
        s[int(np.nonzero(ax.C[0])[0][0])] = q
        qs += s
        q_axis.append(q)
    q_int = min(q_axis) * (wn / 4) ** 2 if integral else 0.0
    return LQG(model, Ts, tuple(qs), q_int, 1.0, **kw)


def make_reference(cfg: dict):
    kind = cfg.get("type", "quintic")
    if kind == "step":
        return Step(float(cfg.get("L", 1e-3)), float(cfg.get("t0", 0.0)))
    if kind in ("quintic", "septic"):
        cls = Quintic if kind == "quintic" else Septic
        ref = cls(float(cfg.get("L", 1e-3)), float(cfg.get("T", 0.05)), float(cfg.get("t0", 0.0)))
    elif kind == "scan":
        ref = Scan(
            float(cfg.get("v_scan", 0.1)),
            float(cfg.get("T_acc", 0.02)),
            float(cfg.get("T_scan", 0.02)),
            float(cfg.get("t0", 0.0)),
        )
    elif kind == "sine":
        return Sinusoid(float(cfg.get("amplitude", 1e-6)), float(cfg.get("freq_hz", 50.0)))
    else:
        raise ValueError(f"unknown reference type '{kind}'")
    sh = cfg.get("shaper")
    if sh:
        f, z = float(sh.get("f_hz")), float(sh.get("zeta", 0.02))
        ref = Shaped(ref, Shaper.zvd(f, z) if sh.get("type", "zv") == "zvd" else Shaper.zv(f, z))
    return ref


def make_sim(cfg: dict) -> SimConfig:
    d = cfg.get("disturbance", {}) or {}
    dist = Disturbance(**{k: float(v) for k, v in d.items()})
    keys = ("Ts", "t_end", "u_max", "noise_rms", "quantization", "method")
    s = {k: cfg[k] for k in keys if k in cfg}
    for k in ("Ts", "t_end", "u_max", "noise_rms", "quantization"):
        if k in s:
            s[k] = float(s[k])
    for k in ("delay", "delay_compensation", "seed"):
        if k in cfg:
            s[k] = int(cfg[k])
    return SimConfig(disturbance=dist, **s)


def nominal_and_true(cfg: dict):
    """Nominal plant (for design) and the true plant (``plant_error`` scales it)."""
    P = make_plant(cfg.get("plant", {}))
    err = cfg.get("plant_error", {}) or {}
    true = (
        P.scaled(mass=float(err.get("mass", 1.0)), damping=float(err.get("damping", 1.0)))
        if err
        else P
    )
    return P, true
