"""Reference trajectories with analytic derivatives, and input shapers.

A :class:`Reference` evaluates position, velocity and acceleration at any time, so
shaped references (sums of time-shifted copies) stay exact between samples.

* :class:`Step`: ``r = L`` for ``t >= t0``.
* :class:`Quintic`: the manual's rest-to-rest move ``r = L (10 tau^3 - 15 tau^4 + 6 tau^5)``,
  ``tau = (t - t0) / T``; peak velocity ``15 L / (8 T)``, peak acceleration
  ``10 L / (sqrt(3) T^2)``.
* :class:`Septic`: the jerk-continuous rest-to-rest move
  ``r = L (35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7)``. A quintic's jerk jumps at both
  ends, so an exact flexible-plant inverse needs impulsive motor forces there; the septic
  profile keeps jerk continuous (snap stays finite).
* :class:`Scan`: quintic acceleration to a constant scan velocity, a constant-velocity
  (exposure) segment, then a quintic deceleration.
* :class:`Shaped`: a reference convolved with an impulse sequence (ZV / ZVD shapers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

QUINTIC_VMAX = 15 / 8  # peak velocity  * L / T
QUINTIC_AMAX = 10 / np.sqrt(3)  # peak acceleration * L / T^2
QUINTIC_JMAX = 60.0  # peak jerk * L / T^3 (at tau = 0 and 1)


class Reference:
    """Base class: subclasses implement ``eval(t) -> (r, rd, rdd)`` for arrays ``t``."""

    def eval(self, t):  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, t):
        return self.eval(np.asarray(t, dtype=float))

    def high(self, t):
        """Jerk and snap ``(r''', r'''')``, used by flexible-plant feedforward
        (zero unless a subclass provides them)."""
        z = np.zeros_like(np.asarray(t, dtype=float))
        return z, z

    @property
    def end_time(self) -> float:
        return 0.0

    @property
    def final(self) -> float:
        return float(self.eval(np.array([1e9]))[0][0])


@dataclass(frozen=True)
class Step(Reference):
    L: float = 1e-3
    t0: float = 0.0

    def eval(self, t):
        r = np.where(t >= self.t0, self.L, 0.0)
        z = np.zeros_like(t, dtype=float)
        return r, z, z

    @property
    def end_time(self):
        return self.t0


def _quintic_high(tau):
    """Third and fourth derivatives of the quintic step (zero outside (0, 1))."""
    inside = (tau > 0) & (tau < 1)
    return (60 - 360 * tau + 360 * tau**2) * inside, (-360 + 720 * tau) * inside


def _quintic(tau):
    tau = np.clip(tau, 0.0, 1.0)
    p = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    dp = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    ddp = 60 * tau - 180 * tau**2 + 120 * tau**3
    return p, dp, ddp


class _PolyMove(Reference):
    """Rest-to-rest move ``r = L p(tau)``, ``tau = (t - t0) / T``, with a polynomial
    ``p`` rising from 0 to 1 (coefficients in increasing powers)."""

    COEFFS: ClassVar[tuple] = ()

    def _derivs(self, t, orders):
        P = np.polynomial.Polynomial(self.COEFFS)
        tau = (np.asarray(t, dtype=float) - self.t0) / self.T
        inside = (tau > 0) & (tau < 1)
        tc = np.clip(tau, 0.0, 1.0)
        out = []
        for n in orders:
            v = P.deriv(n)(tc) if n else P(tc)
            out.append(self.L / self.T**n * (v * inside if n else v))
        return out

    def eval(self, t):
        return tuple(self._derivs(t, (0, 1, 2)))

    def high(self, t):
        return tuple(self._derivs(t, (3, 4)))


@dataclass(frozen=True)
class Quintic(_PolyMove):
    """The manual's quintic, the minimum-jerk rest-to-rest move (continuous
    acceleration; the jerk jumps at both ends)."""

    COEFFS: ClassVar[tuple] = (0, 0, 0, 10, -15, 6)
    L: float = 1e-3
    T: float = 0.05
    t0: float = 0.0

    @property
    def end_time(self):
        return self.t0 + self.T

    @property
    def v_max(self):
        return QUINTIC_VMAX * abs(self.L) / self.T

    @property
    def a_max(self):
        return QUINTIC_AMAX * abs(self.L) / self.T**2

    def peak_force(self, m: float, b: float = 0.0, k: float = 0.0) -> float:
        """Exact peak of ``|m r'' + b r' + k r|`` (dense evaluation)."""
        t = np.linspace(self.t0, self.end_time, 20001)
        r, rd, rdd = self.eval(t)
        return float(np.max(np.abs(m * rdd + b * rd + k * r)))

    @staticmethod
    def min_time(L: float, m: float, b: float, u_max: float, margin: float = 0.8) -> float:
        """Shortest ``T`` whose feedforward force stays below ``margin * u_max``.

        Solves ``max_t |m r'' + b r'| = margin u_max`` by bisection (the peak is
        monotone in ``T``)."""
        lo, hi = 1e-4, 100.0
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if Quintic(L, mid).peak_force(m, b) > margin * u_max:
                lo = mid
            else:
                hi = mid
        return hi


@dataclass(frozen=True)
class Septic(Quintic):
    """Jerk-continuous rest-to-rest move (zero velocity, acceleration and jerk at both
    ends): the minimum-snap rest-to-rest move; peak velocity ``35 L / (16 T)``."""

    COEFFS: ClassVar[tuple] = (0, 0, 0, 0, 35, -84, 70, -20)

    @property
    def v_max(self):
        return 35 / 16 * abs(self.L) / self.T

    @property
    def a_max(self):
        t = np.linspace(self.t0, self.end_time, 20001)
        return float(np.max(np.abs(self.eval(t)[2])))

    @staticmethod
    def min_time(L: float, m: float, b: float, u_max: float, margin: float = 0.8) -> float:
        lo, hi = 1e-4, 100.0
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if Septic(L, mid).peak_force(m, b) > margin * u_max:
                lo = mid
            else:
                hi = mid
        return hi


@dataclass(frozen=True)
class Scan(Reference):
    """Accelerate to ``v_scan`` (quintic velocity profile over ``T_acc``), scan at
    constant velocity for ``T_scan`` (the exposure window), decelerate over ``T_acc``."""

    v_scan: float = 0.1  # m/s
    T_acc: float = 0.02  # s
    T_scan: float = 0.02  # s
    t0: float = 0.0

    def _vel(self, t):
        """Velocity with the quintic shape; position is its exact integral."""
        a, s = self.T_acc, self.T_scan
        tt = t - self.t0
        p_up, _, _ = _quintic(tt / a)
        p_dn, _, _ = _quintic((tt - a - s) / a)
        return self.v_scan * (p_up - p_dn)

    def eval(self, t):
        a, s, v = self.T_acc, self.T_scan, self.v_scan
        tt = t - self.t0

        def ramp_integral(tau):  # int_0^tau p(u) du, p = quintic step
            tau = np.clip(tau, 0, 1)
            return 2.5 * tau**4 - 3 * tau**5 + tau**6

        x = v * a * (ramp_integral(tt / a) + np.maximum(tt / a - 1, 0))
        x -= v * a * (ramp_integral((tt - a - s) / a) + np.maximum((tt - a - s) / a - 1, 0))
        x = np.where(tt <= 0, 0.0, x)
        _, dp_up, _ = _quintic(tt / a)
        _, dp_dn, _ = _quintic((tt - a - s) / a)
        in_up = (tt > 0) & (tt < a)
        in_dn = (tt > a + s) & (tt < 2 * a + s)
        acc = v / a * (dp_up * in_up - dp_dn * in_dn)
        return x, self._vel(t), acc

    def high(self, t):
        a, s, v = self.T_acc, self.T_scan, self.v_scan
        tt = np.asarray(t, dtype=float) - self.t0
        tau_up, tau_dn = tt / a, (tt - a - s) / a
        in_up = (tau_up > 0) & (tau_up < 1)
        in_dn = (tau_dn > 0) & (tau_dn < 1)
        ddp_up = (60 * tau_up - 180 * tau_up**2 + 120 * tau_up**3) * in_up
        ddp_dn = (60 * tau_dn - 180 * tau_dn**2 + 120 * tau_dn**3) * in_dn
        j_up, _ = _quintic_high(tau_up)
        j_dn, _ = _quintic_high(tau_dn)
        return v / a**2 * (ddp_up - ddp_dn), v / a**3 * (j_up - j_dn)

    @property
    def end_time(self):
        return self.t0 + 2 * self.T_acc + self.T_scan

    @property
    def exposure_window(self) -> tuple[float, float]:
        return self.t0 + self.T_acc, self.t0 + self.T_acc + self.T_scan

    @property
    def a_max(self):
        return QUINTIC_VMAX * self.v_scan / self.T_acc


@dataclass(frozen=True)
class Sinusoid(Reference):
    amplitude: float = 1e-6
    freq_hz: float = 50.0

    def eval(self, t):
        w = 2 * np.pi * self.freq_hz
        return (
            self.amplitude * np.sin(w * t),
            self.amplitude * w * np.cos(w * t),
            -self.amplitude * w**2 * np.sin(w * t),
        )

    def high(self, t):
        w = 2 * np.pi * self.freq_hz
        t = np.asarray(t, dtype=float)
        return -self.amplitude * w**3 * np.cos(w * t), self.amplitude * w**4 * np.sin(w * t)


# ---------------------------------------------------------------- input shaping
@dataclass(frozen=True)
class Shaper:
    """Impulse sequence ``sum_i A_i delta(t - t_i)`` with ``sum A_i = 1``."""

    amplitudes: tuple
    times: tuple

    @staticmethod
    def zv(f_hz: float, zeta: float) -> Shaper:
        """Zero-vibration shaper for a mode at ``f_hz`` with damping ``zeta``."""
        wd = 2 * np.pi * f_hz * np.sqrt(1 - zeta**2)
        K = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
        return Shaper((1 / (1 + K), K / (1 + K)), (0.0, np.pi / wd))

    @staticmethod
    def zvd(f_hz: float, zeta: float) -> Shaper:
        """Zero-vibration-and-derivative shaper (robust to frequency error)."""
        wd = 2 * np.pi * f_hz * np.sqrt(1 - zeta**2)
        K = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
        d = 1 + 2 * K + K**2
        return Shaper((1 / d, 2 * K / d, K**2 / d), (0.0, np.pi / wd, 2 * np.pi / wd))

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    def residual_vibration(self, f_hz: float, zeta: float) -> float:
        """Fraction of residual vibration ``V(w, zeta)`` left by the shaper at a mode
        (1 = unshaped, 0 = perfect cancellation)."""
        w = 2 * np.pi * f_hz
        wd = w * np.sqrt(1 - zeta**2)
        A, t = np.array(self.amplitudes), np.array(self.times)
        e = A * np.exp(zeta * w * (t - t[-1]))
        return float(np.hypot(np.sum(e * np.cos(wd * t)), np.sum(e * np.sin(wd * t))))


@dataclass(frozen=True)
class Shaped(Reference):
    base: Reference = field(default_factory=Quintic)
    shaper: Shaper = field(default_factory=lambda: Shaper((1.0,), (0.0,)))

    def eval(self, t):
        r = np.zeros_like(t, dtype=float)
        rd = np.zeros_like(r)
        rdd = np.zeros_like(r)
        for A, ti in zip(self.shaper.amplitudes, self.shaper.times, strict=True):
            a, b, c = self.base.eval(t - ti)
            r += A * a
            rd += A * b
            rdd += A * c
        return r, rd, rdd

    def high(self, t):
        t = np.asarray(t, dtype=float)
        j = np.zeros_like(t)
        s = np.zeros_like(t)
        for A, ti in zip(self.shaper.amplitudes, self.shaper.times, strict=True):
            a, b = self.base.high(t - ti)
            j += A * a
            s += A * b
        return j, s

    @property
    def end_time(self):
        return self.base.end_time + self.shaper.duration
