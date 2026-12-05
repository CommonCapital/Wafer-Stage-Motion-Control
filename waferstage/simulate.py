"""Sampled-data closed-loop simulation.

At every sample ``k`` (time ``t_k = k Ts``), in this order (the manual's loop):

1. evaluate the reference and its derivatives ``r, r^(1) ... r^(4)`` at ``t_k`` (for the error
   and the reference state) and, for feedforward, their *averages over the interval*
   ``[t_k, t_k+1)``: ``r`` at the midpoint and ``avg r^(n) = (r^(n-1)(t_k+1) -
   r^(n-1)(t_k)) / Ts``. A force held over the interval should equal the average of the
   ideal continuous force: evaluating it at ``t_k`` makes the stage lag by about
   ``v Ts / 2``, and point samples would miss the impulses in the snap ``r^(4)`` at the ends of a
   quintic move (where its jerk jumps);
2. sample the sensor: ``y_meas = Q(y_true + n)``, Gaussian noise ``n`` and quantiser
   ``Q``; the controller receives ``y_meas`` from ``delay`` samples earlier. A *known*
   delay can be compensated by comparing the measurement with the reference delayed by
   ``delay_compensation`` samples (feedforward stays on time); otherwise the stage runs
   ``v delay Ts`` ahead of the reference at constant velocity;
3. run the controller -> ``u_cmd``;
4. saturate: ``u = clip(u_cmd, -u_max, u_max)``; tell the controller (anti-windup);
5. advance the plant over ``[t_k, t_k+1)`` with ``u`` and the disturbance held constant:
   exactly with the ZOH matrices (linear plants) or with ``solve_ivp`` (nonlinear
   plants, or as a cross-check);
6. log everything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .trajectory import Reference


# ------------------------------------------------------------------ disturbances
@dataclass(frozen=True)
class Disturbance:
    """Force disturbance on the wafer mass, ``d(t)`` per axis [N].

    ``step``: constant ``F`` from ``t0``; ``sine``: ``A sin(2 pi f t)``;
    ``white``: zero-mean Gaussian with standard deviation ``rms`` per sample
    (held over the sample: band-limited to Nyquist)."""

    step: float = 0.0
    t0: float = 0.0
    sine_amp: float = 0.0
    sine_hz: float = 0.0
    white_rms: float = 0.0

    def sample(self, t: np.ndarray, n_axes: int, rng: np.random.Generator) -> np.ndarray:
        d = np.zeros((len(t), n_axes))
        d += self.step * (t >= self.t0)[:, None]
        if self.sine_amp:
            d += self.sine_amp * np.sin(2 * np.pi * self.sine_hz * t)[:, None]
        if self.white_rms:
            d += self.white_rms * rng.standard_normal((len(t), n_axes))
        return d


@dataclass
class SimConfig:
    Ts: float = 1e-4  # sample time [s]
    t_end: float = 0.2  # [s]
    u_max: float = 50.0  # actuator limit [N] (per axis)
    noise_rms: float = 0.0  # sensor noise [m]
    quantization: float = 0.0  # sensor resolution [m] (0 = none)
    delay: int = 0  # sensor delay [samples]
    delay_compensation: int = 0  # known delay [samples]: the feedback reference is delayed
    seed: int = 0
    disturbance: Disturbance = field(default_factory=Disturbance)
    method: str = "zoh"  # "zoh" (exact for linear plants) | "ivp"
    rtol: float = 1e-10
    atol: float = 1e-16


@dataclass
class SimResult:
    t: np.ndarray  # (N,)
    r: np.ndarray  # (N, n_axes) reference
    rd: np.ndarray
    rdd: np.ndarray
    y: np.ndarray  # true measured-point position (N, n_axes)
    y_meas: np.ndarray  # what the sensor reported (before delay)
    u_cmd: np.ndarray  # controller output (N, n_inputs)
    u: np.ndarray  # applied (saturated) force
    d: np.ndarray  # disturbance force
    z: np.ndarray  # plant states (N, n)
    cfg: SimConfig

    @property
    def e(self) -> np.ndarray:
        """True tracking error ``r - y`` (not the noisy measurement)."""
        return self.r - self.y

    @property
    def saturated(self) -> np.ndarray:
        return np.abs(self.u_cmd - self.u) > 1e-12


def _as_refs(reference, n_axes):
    if isinstance(reference, Reference):
        refs = [reference]
    else:
        refs = list(reference)
    if len(refs) != n_axes:
        raise ValueError(f"need {n_axes} reference(s), got {len(refs)}")
    return refs


def simulate(plant, controller, reference, cfg: SimConfig | None = None, z0=None) -> SimResult:
    """Run the closed loop. ``plant`` is the *true* plant; the controller carries its own
    (possibly mismatched) model. ``reference`` is one :class:`Reference` per axis."""
    cfg = cfg or SimConfig()
    Ts = cfg.Ts
    N = int(round(cfg.t_end / Ts)) + 1
    t = np.arange(N) * Ts
    p = plant.C.shape[0]
    refs = _as_refs(reference, p)

    def stack(tt):  # r and its first four derivatives at times tt, (N, p) each
        R = [(*ref(tt), *ref.high(tt)) for ref in refs]
        return [np.stack([x[i] for x in R], axis=1) for i in range(5)]

    now = stack(t)
    r, rd, rdd = now[:3]
    # feedforward: interval averages over [t_k, t_k+1) (exact differences of r^(n-1))
    nxt = stack(t + Ts)
    r_mid = np.stack([ref(t + Ts / 2)[0] for ref in refs], axis=1)
    ref_ff = (r_mid, *((nxt[i] - now[i]) / Ts for i in range(5)))
    # feedback: the reference, delayed by the known measurement delay (if compensated),
    # plus the average reference velocity over the last interval (Simpson's rule on r')
    tf = t - cfg.delay_compensation * Ts
    fb = stack(tf) if cfg.delay_compensation else now
    v_mid = np.stack([ref(tf - Ts / 2)[1] for ref in refs], axis=1)
    v_prev = np.stack([ref(tf - Ts)[1] for ref in refs], axis=1)
    v_avg = (v_prev + 4 * v_mid + fb[1]) / 6

    rng = np.random.default_rng(cfg.seed)
    d = cfg.disturbance.sample(t, plant.E.shape[1], rng)
    noise = cfg.noise_rms * rng.standard_normal((N, p)) if cfg.noise_rms else np.zeros((N, p))

    n, m = plant.A.shape[0], plant.B.shape[1]
    z = np.zeros(n) if z0 is None else np.asarray(z0, dtype=float).copy()
    if cfg.method == "zoh":
        disc = plant.discretize(Ts)
        Ad, Bd, Ed = disc.Ad, disc.Bd, disc.Ed
    elif cfg.method != "ivp":
        raise ValueError("method must be 'zoh' or 'ivp'")
    rhs = getattr(plant, "rhs", None)
    if rhs is None:
        A, B, E = plant.A, plant.B, plant.E

        def rhs(_t, zz, uu, dd):
            return A @ zz + B @ uu + E @ dd

    C = plant.C
    Z = np.empty((N, n))
    Y = np.empty((N, p))
    Ym = np.empty((N, p))
    Uc = np.empty((N, m))
    U = np.empty((N, m))
    buf = []
    controller.reset()
    for k in range(N):
        Z[k] = z
        y = C @ z
        ym = y + noise[k]
        if cfg.quantization:
            ym = cfg.quantization * np.round(ym / cfg.quantization)
        buf.append(ym)
        y_ctrl = buf[max(0, k - cfg.delay)]
        ref_k = (*(x[k] for x in fb), v_avg[k])
        u_cmd = np.atleast_1d(controller.compute(ref_k, y_ctrl, tuple(x[k] for x in ref_ff)))
        u = np.clip(u_cmd, -cfg.u_max, cfg.u_max)
        controller.commit(u)
        Y[k], Ym[k], Uc[k], U[k] = y, ym, u_cmd, u
        if k == N - 1:
            break
        if cfg.method == "zoh" and getattr(plant, "rhs", None) is None:
            z = Ad @ z + Bd @ u + Ed @ d[k]
        else:
            sol = solve_ivp(
                rhs,
                (t[k], t[k] + Ts),
                z,
                args=(u, d[k]),
                method="DOP853",
                rtol=cfg.rtol,
                atol=cfg.atol,
            )
            z = sol.y[:, -1]
    return SimResult(t, r, rd, rdd, Y, Ym, Uc, U, d, Z, cfg)
