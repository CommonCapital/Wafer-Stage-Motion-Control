"""Discrete controllers: PID (+ feedforward, notch filters, anti-windup) and LQR/LQI with
a steady-state Kalman estimator. All run at the sample time ``Ts`` of the simulator.

Interface used by :func:`waferstage.simulate.simulate`::

    c.reset()
    u_cmd = c.compute(ref, y, ref_ff)   # ref = (r, r^(1) ... r^(4)[, v_avg]) per axis
                                        # at t_k (feedback; v_avg = mean r' over the last
                                        # interval); y = measured outputs; ref_ff = r and
                                        # its derivatives averaged over the coming
                                        # interval, for feedforward (defaults to ref)
    c.commit(u_applied)         # after actuator saturation (anti-windup, estimator update)
    c.linear_ss()               # linear part y -> u (r = 0) for margins and poles

PID (per axis), with ``e = r - y``::

    u = Kp e + I + D (+ notch filtering of the feedback part) + u_ff
    I[k+1] = I[k] + Ki Ts e[k]                       (anti-windup: see ``commit``)
    D[k]   = a D[k-1] + Kd (1 - a) (r'[k] - (y[k] - y[k-1]) / Ts),  a = exp(-2 pi f_d Ts)

The derivative acts on the *measured* velocity, low-pass filtered with cut-off ``f_d``,
against the *analytic* reference velocity ``r'``. A step has ``r' = 0`` so there is no
set-point kick; on a smooth trajectory the term is ``Kd (r' - y')`` and does not fight
the motion (derivative on the measurement alone would brake the stage with
``Kd v``, a following error of ``Kd v / Kp``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_are

from .lti import SS, gain, series
from .plants import zoh


# ------------------------------------------------------------------ notch filter
@dataclass
class Notch:
    """Second-order notch ``(s^2 + 2 zz w s + w^2) / (s^2 + 2 zp w s + w^2)``,
    discretised by the Tustin transform pre-warped at ``f_hz`` so the notch centre is
    exact. Depth at the centre is ``zz / zp``."""

    f_hz: float
    zeta_zero: float = 0.02
    zeta_pole: float = 0.5
    Ts: float = 1e-4

    def __post_init__(self):
        w = 2 * np.pi * self.f_hz
        c = w / np.tan(w * self.Ts / 2)  # pre-warped bilinear constant
        zz, zp = self.zeta_zero, self.zeta_pole
        b = np.array(
            [c**2 + 2 * zz * w * c + w**2, 2 * (w**2 - c**2), c**2 - 2 * zz * w * c + w**2]
        )
        a = np.array(
            [c**2 + 2 * zp * w * c + w**2, 2 * (w**2 - c**2), c**2 - 2 * zp * w * c + w**2]
        )
        self.b, self.a = b / a[0], a / a[0]
        self.reset()

    def reset(self):
        self.s = np.zeros(2)  # direct form II transposed

    def step(self, x: float) -> float:
        b, a, s = self.b, self.a, self.s
        y = b[0] * x + s[0]
        s[0] = b[1] * x - a[1] * y + s[1]
        s[1] = b[2] * x - a[2] * y
        return y

    def ss(self) -> SS:
        """Same filter as a state-space (DF-II transposed)."""
        b, a = self.b, self.a
        A = np.array([[-a[1], 1.0], [-a[2], 0.0]])
        B = np.array([[b[1] - a[1] * b[0]], [b[2] - a[2] * b[0]]])
        C = np.array([[1.0, 0.0]])
        D = np.array([[b[0]]])
        return SS(A, B, C, D, self.Ts)

    def response(self, f_hz) -> np.ndarray:
        z = np.exp(2j * np.pi * np.asarray(f_hz, dtype=float) * self.Ts)
        return np.polyval(self.b[::-1], 1 / z) / np.polyval(self.a[::-1], 1 / z)


def design_pd(m: float, b: float, k: float, f_n: float, zeta: float) -> tuple[float, float]:
    """The manual's pole-placement PD: ``Kp = m wn^2 - k``, ``Kd = 2 zeta m wn - b``, so
    ``m s^2 + (b + Kd) s + (k + Kp)`` has natural frequency ``wn`` and damping ``zeta``."""
    wn = 2 * np.pi * f_n
    return m * wn**2 - k, 2 * zeta * m * wn - b


# -------------------------------------------------------------------------- PID
@dataclass
class PID:
    """Single-axis discrete PID (see module docstring)."""

    Kp: float
    Ki: float = 0.0
    Kd: float = 0.0
    Ts: float = 1e-4
    deriv_cutoff_hz: float | None = 1000.0
    anti_windup: str = "conditional"  # "none" | "conditional" | "backcalc"
    reference_velocity: bool = True  # D term uses Kd (r' - y'); False: -Kd y' only
    tracking_time: float | None = None  # back-calculation time constant Tt
    u_max: float = np.inf
    feedforward: object | None = None  # plant model with .feedforward(r, rd, rdd)
    notches: list = field(default_factory=list)
    n_axes = 1

    def __post_init__(self):
        if self.anti_windup not in ("none", "conditional", "backcalc"):
            raise ValueError(f"unknown anti-windup '{self.anti_windup}'")
        self.reset()

    @property
    def _a(self) -> float:
        return (
            0.0
            if self.deriv_cutoff_hz is None
            else float(np.exp(-2 * np.pi * self.deriv_cutoff_hz * self.Ts))
        )

    def reset(self):
        self.I = 0.0
        self.D = 0.0
        self.y_prev = None
        self._e = 0.0
        self._u = 0.0
        for n in self.notches:
            n.reset()

    def compute(self, ref, y, ref_ff=None):
        r, rd, rdd = (float(np.ravel(v)[0]) for v in ref[:3])
        y = float(np.ravel(y)[0])
        if self.y_prev is None:
            self.y_prev = y
        e = r - y
        a = self._a
        # the backward difference (y[k]-y[k-1])/Ts is the average velocity over the last
        # interval, so the reference velocity is the same average when the simulator
        # provides it (ref[5]); r'(t_k) would differ from it by about r'' Ts / 2
        if not self.reference_velocity:
            vref = 0.0
        elif len(ref) > 5:
            vref = float(np.ravel(ref[5])[0])
        else:
            vref = rd
        self.D = a * self.D + self.Kd * (1 - a) * (vref - (y - self.y_prev) / self.Ts)
        self.y_prev = y
        u_fb = self.Kp * e + self.I + self.D
        for n in self.notches:
            u_fb = n.step(u_fb)
        if self.feedforward is None:
            u_ff = 0.0
        else:
            rr = (r, rd, rdd) if ref_ff is None else tuple(float(np.ravel(v)[0]) for v in ref_ff)
            u_ff = float(self.feedforward.feedforward(*rr))
        self._e, self._u = e, u_fb + u_ff
        return np.array([self._u])

    def commit(self, u_applied):
        u_applied = float(np.ravel(u_applied)[0])
        e, u = self._e, self._u
        if self.anti_windup == "none":
            self.I += self.Ki * self.Ts * e
        elif self.anti_windup == "conditional":
            # freeze the integrator while saturated and the error pushes further out
            saturated = abs(u_applied - u) > 1e-12
            if not (saturated and np.sign(e) == np.sign(u)):
                self.I += self.Ki * self.Ts * e
        else:  # back-calculation
            Tt = self.tracking_time or (np.sqrt(self.Kd / self.Ki) if self.Ki and self.Kd else 0.01)
            self.I += self.Ki * self.Ts * e + self.Ts / Tt * (u_applied - u)

    def linear_ss(self) -> SS:
        """Linear part ``y -> u`` with ``r = 0`` (states: [I,] D[k-1], y[k-1]); the
        integrator state is omitted when ``Ki = 0``."""
        a, Ts = self._a, self.Ts
        c = self.Kd * (1 - a) / Ts
        A = np.array([[1.0, 0.0, 0.0], [0.0, a, c], [0.0, 0.0, 0.0]])
        B = np.array([[-self.Ki * Ts], [-c], [1.0]])
        C = np.array([[1.0, a, c]])
        D = np.array([[-self.Kp - c]])
        if self.Ki == 0:
            A, B, C = A[1:, 1:], B[1:], C[:, 1:]
        K = SS(A, B, C, D, Ts)
        for n in self.notches:
            K = series(K, n.ss())
        return K


@dataclass
class MultiAxisPID:
    """Independent PIDs per axis followed by a static decoupling matrix:
    ``u_cmd = decoupler @ [u_x, u_y]`` (identity = no decoupling)."""

    axes: list
    decoupler: np.ndarray | None = None

    @property
    def n_axes(self):
        return len(self.axes)

    @property
    def M(self):
        return np.eye(self.n_axes) if self.decoupler is None else np.asarray(self.decoupler)

    def reset(self):
        for a in self.axes:
            a.reset()

    def compute(self, ref, y, ref_ff=None):
        rr = ref if ref_ff is None else ref_ff
        f = np.array(
            [
                a.compute(tuple(v[i] for v in ref), y[i], tuple(v[i] for v in rr))[0]
                for i, a in enumerate(self.axes)
            ]
        )
        self._f = f
        return self.M @ f

    def commit(self, u_applied):
        # map the applied command back to per-axis forces for anti-windup
        f_applied = np.linalg.solve(self.M, np.asarray(u_applied, dtype=float))
        for i, a in enumerate(self.axes):
            a.commit(f_applied[i])

    def linear_ss(self) -> SS:
        parts = [a.linear_ss() for a in self.axes]
        n = sum(p.n for p in parts)
        A = np.zeros((n, n))
        B = np.zeros((n, len(parts)))
        C = np.zeros((len(parts), n))
        D = np.zeros((len(parts), len(parts)))
        o = 0
        for i, p in enumerate(parts):
            A[o : o + p.n, o : o + p.n] = p.A
            B[o : o + p.n, i : i + 1] = p.B
            C[i : i + 1, o : o + p.n] = p.C
            D[i, i] = p.D[0, 0]
            o += p.n
        return series(SS(A, B, C, D, parts[0].Ts), gain(self.M, parts[0].Ts))


# ------------------------------------------------------------------- LQR / LQI
def dlqr(A, B, Q, R) -> tuple[np.ndarray, np.ndarray]:
    """Discrete LQR: ``K = (R + B'PB)^-1 B'PA`` with ``P`` from the DARE."""
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def kalman_gain(A, C, W, V) -> tuple[np.ndarray, np.ndarray]:
    """Steady-state Kalman filter (current-estimator form): prediction covariance
    ``P`` from the dual DARE and measurement-update gain ``L = P C' (C P C' + V)^-1``."""
    # covariances in m^2 are ~1e-18: normalise by the sensor variance (the gain is
    # unchanged, P scales linearly) so the Riccati solver stays well conditioned
    c = float(np.trace(V)) / V.shape[0]
    P = c * solve_discrete_are(A.T, C.T, W / c, V / c)
    L = P @ C.T @ np.linalg.inv(C @ P @ C.T + V)
    return L, P


@dataclass
class LQG:
    """LQR or LQI state feedback on a ZOH model of ``model`` with a Kalman estimator.

    ``u = -Kx (x_hat - x_ref) - Ki xi + u_ff``, ``xi[k+1] = xi[k] + Ts (r - y)``.
    The estimator is driven by the *applied* (saturated) force, which also prevents
    observer windup; integration is frozen while saturated (conditional anti-windup).

    Weights: ``Q = diag(q_states...)`` on the plant states, ``q_int`` on each integral
    state, ``R = r_u I``. Noise: disturbance-force variance ``w_force`` on the
    disturbance channel ``E``, sensor variance ``v_sensor`` and, for loop-transfer
    recovery, a fictitious actuator-noise variance ``w_input`` on the input channel ``B``.
    A Kalman estimator can erase the guaranteed margins of LQR state feedback (on the
    non-collocated flexible stage the gain margin drops below 1 dB with ``w_input = 0``);
    noise on ``B`` makes the estimator trust the measurement in the directions the
    controller acts in and recovers them.
    """

    model: object
    Ts: float = 1e-4
    q_states: tuple = (1.0, 0.0)
    q_int: float = 0.0
    r_u: float = 1.0
    w_force: float = 1.0  # process-noise force variance [N^2]
    v_sensor: float = (1e-9) ** 2  # sensor variance [m^2]
    w_input: float = 0.0  # loop-transfer-recovery noise on the input channel [N^2]
    use_feedforward: bool = True
    u_max: float = np.inf

    def __post_init__(self):
        A, B, C = self.model.A, self.model.B, self.model.C
        Ad, Bd = zoh(A, B, self.Ts)
        Ed = zoh(A, self.model.E, self.Ts)[1]
        self.Ad, self.Bd, self.C = Ad, Bd, C
        n, m, p = Ad.shape[0], Bd.shape[1], C.shape[0]
        self.integral = self.q_int > 0
        if self.integral:
            Aa = np.block([[Ad, np.zeros((n, p))], [-self.Ts * C, np.eye(p)]])
            Ba = np.vstack([Bd, np.zeros((p, m))])
            Q = np.diag(list(self.q_states) + [self.q_int] * p)
        else:
            Aa, Ba, Q = Ad, Bd, np.diag(self.q_states)
        if Q.shape[0] != Aa.shape[0]:
            raise ValueError(f"q_states needs {n} entries for this model")
        self.K, self.P = dlqr(Aa, Ba, Q, self.r_u * np.eye(m))
        self.Kx, self.Ki = self.K[:, :n], self.K[:, n:]
        Wd = Ed @ (self.w_force * np.eye(Ed.shape[1])) @ Ed.T + 1e-30 * np.eye(n)
        Wd = Wd + self.w_input * Bd @ Bd.T
        self.L, self.Pk = kalman_gain(Ad, C, Wd, self.v_sensor * np.eye(p))
        self.n_axes = p
        self.reset()

    def reset(self):
        n, p = self.Ad.shape[0], self.C.shape[0]
        self.xp = np.zeros(n)
        self.xi = np.zeros(p)
        self._x_ref0 = None

    def compute(self, ref, y, ref_ff=None):
        ref = tuple(np.atleast_1d(np.asarray(v, dtype=float)) for v in ref[:5])
        r = ref[0]
        rr = (
            ref
            if ref_ff is None
            else tuple(np.atleast_1d(np.asarray(v, dtype=float)) for v in ref_ff)
        )
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if self._x_ref0 is None:  # start the estimate at the initial measured position
            self.xp = self._init_state(y)
            self._x_ref0 = True
        self.xf = self.xp + self.L @ (y - self.C @ self.xp)
        xr = self._ref_state(*ref)
        u = -self.Kx @ (self.xf - xr)
        if self.integral:
            u = u - self.Ki @ self.xi
        if self.use_feedforward:
            u = u + np.atleast_1d(self._ff(*rr))
        self._e = r - y
        self._u = u
        return u

    def _init_state(self, y):
        x = np.zeros(self.Ad.shape[0])
        # least-squares state consistent with the measurement
        x += np.linalg.pinv(self.C) @ y
        return x

    def _ref_state(self, *ref):
        if self.n_axes == 1:
            return self.model.reference_state(*(v[0] for v in ref))
        return self.model.reference_state(*ref)

    def _ff(self, *rr):
        if self.n_axes == 1:
            return self.model.feedforward(*(v[0] for v in rr))
        return self.model.feedforward(*rr)

    def commit(self, u_applied):
        u_applied = np.atleast_1d(np.asarray(u_applied, dtype=float))
        if self.integral:
            sat = np.abs(u_applied - self._u) > 1e-12
            push = np.sign(self._e) == np.sign(self._u)
            # the integral enters with a negative gain: freeze when saturated and growing
            grow = ~(sat & push)
            self.xi = self.xi + self.Ts * self._e * grow
        self.xp = self.Ad @ self.xf + self.Bd @ u_applied

    def linear_ss(self) -> SS:
        """Linear part ``y -> u`` (r = 0); states ``[x_pred, xi]``."""
        Ad, Bd, C, L, Kx = self.Ad, self.Bd, self.C, self.L, self.Kx
        n, p = Ad.shape[0], C.shape[0]
        IL = np.eye(n) - L @ C
        Cu = -Kx @ IL
        Du = -Kx @ L
        if self.integral:
            Cu = np.hstack([Cu, -self.Ki])
            A = np.block(
                [[Ad @ IL + Bd @ Cu[:, :n], Bd @ Cu[:, n:]], [np.zeros((p, n)), np.eye(p)]]
            )
            B = np.vstack([Ad @ L + Bd @ Du, -self.Ts * np.eye(p)])
        else:
            A = Ad @ IL + Bd @ Cu
            B = Ad @ L + Bd @ Du
        return SS(A, B, Cu, Du, self.Ts)

    @staticmethod
    def for_bandwidth(model, f_bw: float, Ts: float = 1e-4, integral: bool = True, **kw) -> LQG:
        """Weights that place the rigid-body LQR poles near ``f_bw``.

        For ``m x'' = u`` with ``Q = diag(q, 0)``, ``R = 1`` the continuous LQR gives a
        Butterworth pair at ``wn = (q / m^2)^(1/4)``; so ``q = m^2 wn^4``. The integral
        weight is ``q (wn/4)^2`` (an integrator about four times slower)."""
        m = model.total_mass if hasattr(model, "total_mass") else model.m
        wn = 2 * np.pi * f_bw
        q = m**2 * wn**4
        n = model.A.shape[0]
        qs = [0.0] * n
        pos = list(np.nonzero(model.C[0])[0])
        qs[pos[0]] = q
        kw.setdefault("w_force", (0.1) ** 2)
        kw.setdefault("v_sensor", (1e-9) ** 2)
        return LQG(model, Ts, tuple(qs), q * (wn / 4) ** 2 if integral else 0.0, 1.0, **kw)
