"""Discrete-time LTI helpers: state-space blocks, series connection, frequency response,
loop closure with sensor delay, closed-loop poles and stability margins.

Conventions: a controller's linear part is a discrete state-space ``K: y -> u`` that
already contains the feedback sign (``u = -C(z) y`` for a PID). The loop transfer
function broken at the plant input is therefore ``L(z) = -K(z) z^{-d} P(z)`` and the
closed loop is stable iff all eigenvalues of the interconnection lie inside the unit
circle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SS:
    """Discrete state-space ``x' = A x + B u``, ``y = C x + D u`` (sample time ``Ts``)."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    Ts: float

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def freqresp(self, f_hz) -> np.ndarray:
        """``H(e^{j w Ts})`` for each frequency; returns array (nf, ny, nu)."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        z = np.exp(2j * np.pi * f * self.Ts)
        n = self.n
        out = np.empty((len(f), self.C.shape[0], self.B.shape[1]), dtype=complex)
        eye = np.eye(n)
        for i, zi in enumerate(z):
            if n:
                out[i] = self.C @ np.linalg.solve(zi * eye - self.A, self.B) + self.D
            else:
                out[i] = self.D
        return out

    def siso(self, f_hz) -> np.ndarray:
        return self.freqresp(f_hz)[:, 0, 0]

    def dcgain(self) -> np.ndarray:
        return self.C @ np.linalg.solve(np.eye(self.n) - self.A, self.B) + self.D


def gain(k: float | np.ndarray, Ts: float) -> SS:
    k = np.atleast_2d(np.asarray(k, dtype=float))
    z = np.zeros((0, 0))
    return SS(z, np.zeros((0, k.shape[1])), np.zeros((k.shape[0], 0)), k, Ts)


def series(first: SS, second: SS) -> SS:
    """``second(first(u))``."""
    n1, n2 = first.n, second.n
    A = np.zeros((n1 + n2, n1 + n2))
    A[:n1, :n1] = first.A
    A[n1:, :n1] = second.B @ first.C
    A[n1:, n1:] = second.A
    B = np.vstack([first.B, second.B @ first.D])
    C = np.hstack([second.D @ first.C, second.C])
    D = second.D @ first.D
    return SS(A, B, C, D, first.Ts)


def delay(d: int, n_ch: int, Ts: float) -> SS:
    """Pure delay ``z^{-d}`` on ``n_ch`` channels (shift register)."""
    if d == 0:
        return gain(np.eye(n_ch), Ts)
    N = d * n_ch
    A = np.zeros((N, N))
    A[n_ch:, :-n_ch] = np.eye(N - n_ch)
    B = np.zeros((N, n_ch))
    B[:n_ch] = np.eye(n_ch)
    C = np.zeros((n_ch, N))
    C[:, -n_ch:] = np.eye(n_ch)
    return SS(A, B, C, np.zeros((n_ch, n_ch)), Ts)


def plant_ss(Ad, Bd, C, Ts) -> SS:
    return SS(Ad, Bd, C, np.zeros((C.shape[0], Bd.shape[1])), Ts)


def close_loop(plant: SS, controller: SS, sensor_delay: int = 0) -> np.ndarray:
    """State matrix of the closed loop ``u = K(z^{-d} y)`` (positive interconnection;
    the controller carries its own sign). Requires a strictly proper plant."""
    assert np.allclose(plant.D, 0), "plant must be strictly proper"
    meas = series(plant, delay(sensor_delay, plant.C.shape[0], plant.Ts))
    K = controller
    n1, n2 = meas.n, K.n
    A = np.zeros((n1 + n2, n1 + n2))
    A[:n1, :n1] = meas.A + meas.B @ K.D @ meas.C
    A[:n1, n1:] = meas.B @ K.C
    A[n1:, :n1] = K.B @ meas.C
    A[n1:, n1:] = K.A
    return A


def closed_loop_poles(plant: SS, controller: SS, sensor_delay: int = 0) -> np.ndarray:
    return np.linalg.eigvals(close_loop(plant, controller, sensor_delay))


def is_stable(plant: SS, controller: SS, sensor_delay: int = 0, tol: float = 1e-9) -> bool:
    return bool(np.max(np.abs(closed_loop_poles(plant, controller, sensor_delay))) < 1 - tol)


def loop_response(plant: SS, controller: SS, f_hz, sensor_delay: int = 0) -> np.ndarray:
    """SISO loop transfer ``L = -K z^{-d} P`` broken at the plant input (negative-
    feedback convention, so ``1 + L`` is the return difference)."""
    f = np.asarray(f_hz, dtype=float)
    P = plant.siso(f)
    K = controller.siso(f)
    zd = np.exp(-2j * np.pi * f * plant.Ts * sensor_delay)
    return -K * zd * P


@dataclass(frozen=True)
class Margins:
    gain_margin_db: float  # gain *increase* that destabilises (inf if none)
    gain_reduction_margin_db: float  # gain *decrease* that destabilises (conditionally
    # stable loops, e.g. with integral action; inf if none)
    phase_margin_deg: float  # inf if |L| never crosses 1
    f_gain_cross_hz: float  # |L| = 1
    f_phase_cross_hz: float  # angle L = -180 deg
    modulus_margin: float  # min |1 + L| (inverse peak sensitivity)
    delay_margin_s: float  # extra delay that destabilises (from the phase margin)


def _refine(fun, a, b, it=60):
    fa = fun(a)
    for _ in range(it):
        m = np.sqrt(a * b)
        fm = fun(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return np.sqrt(a * b)


def margins(plant: SS, controller: SS, sensor_delay: int = 0, f_min=0.1, n=4000) -> Margins:
    """Classical margins of the SISO loop from a dense log grid refined by bisection.

    Takes the *smallest* gain margin over all -180 deg crossings and the smallest phase
    margin over all unity-gain crossings, so multiple crossings (flexible modes) are
    handled. Frequencies up to Nyquist."""
    f_nyq = 0.5 / plant.Ts
    f = np.geomspace(f_min, f_nyq * 0.999999, n)

    def L(x):
        return loop_response(plant, controller, np.atleast_1d(x), sensor_delay)

    Lf = L(f)
    mag = np.abs(Lf)
    # unwrap the phase to find genuine -180 + k*360 crossings of Im(L)=0 with Re(L)<0
    pm, fc = np.inf, np.nan
    lm = np.log(mag)
    for i in np.nonzero(np.sign(lm[:-1]) != np.sign(lm[1:]))[0]:
        fx = _refine(lambda x: np.log(np.abs(L(x)[0])), f[i], f[i + 1])
        ph = np.degrees(np.angle(L(fx)[0]))
        m_ = ((ph + 180) + 180) % 360 - 180  # distance to -180 deg, wrapped
        if abs(m_) < abs(pm) or np.isinf(pm):
            pm, fc = m_, fx
    gm, fp, gr = np.inf, np.nan, np.inf
    im = Lf.imag
    for i in np.nonzero(np.sign(im[:-1]) != np.sign(im[1:]))[0]:
        if Lf.real[i] >= 0 and Lf.real[i + 1] >= 0:
            continue
        fx = _refine(lambda x: L(x)[0].imag, f[i], f[i + 1])
        Lx = L(fx)[0]
        if Lx.real < 0:
            g = -20 * np.log10(abs(Lx))
            if g > 0 and g < gm:
                gm, fp = g, fx
            elif g <= 0 and -g < gr:
                gr = -g
    mod = float(np.min(np.abs(1 + Lf)))
    dm = np.inf if not np.isfinite(pm) else np.radians(pm) / (2 * np.pi * fc)
    return Margins(float(gm), float(gr), float(pm), float(fc), float(fp), mod, float(dm))
