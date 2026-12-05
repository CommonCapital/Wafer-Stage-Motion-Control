"""Linear stage models in state-space form, and their exact zero-order-hold discretisation.

Every plant exposes the continuous matrices

    dz/dt = A z + B u + E d,      y = C z

with ``u`` the actuator force [N], ``d`` a force disturbance [N] acting on the
wafer-carrying mass, and ``y`` the measured (wafer) position [m]. SI units throughout.

* :class:`RigidPlant`: ``m x'' + b x' + k x = u + d`` (``k = 0`` for a free stage).
* :class:`TwoMassPlant`: motor mass ``m1`` driven by ``u``, wafer mass ``m2`` coupled
  through a spring ``kf`` and damper ``bf``; ``y = x2``.
* :class:`TwoAxisPlant`: two independent axes whose force inputs are mixed by a
  coupling matrix ``u_applied = K_c u_commanded`` (actuator/geometry cross-talk).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Discrete:
    """Exact ZOH discretisation: ``z[k+1] = Ad z[k] + Bd u[k] + Ed d[k]``, ``y = C z``."""

    Ad: np.ndarray
    Bd: np.ndarray
    Ed: np.ndarray
    C: np.ndarray
    Ts: float


def zoh(A: np.ndarray, B: np.ndarray, Ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretisation via the matrix exponential of the block
    matrix ``[[A, B], [0, 0]]`` (Van Loan): ``Ad = e^{A Ts}``, ``Bd = int_0^Ts e^{A s} ds B``."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    Phi = expm(M * Ts)
    return Phi[:n, :n], Phi[:n, n:]


class _Plant:
    """Shared helpers; subclasses define ``A, B, E, C`` and ``state_names``."""

    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    C: np.ndarray

    @property
    def n_states(self) -> int:
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        return self.B.shape[1]

    def discretize(self, Ts: float) -> Discrete:
        Ad, BE = zoh(self.A, np.hstack([self.B, self.E]), Ts)
        m = self.n_inputs
        return Discrete(Ad, BE[:, :m], BE[:, m:], self.C.copy(), Ts)

    def freqresp(self, f_hz: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Continuous frequency response ``C (j w I - A)^-1 B`` (SISO from input 0)."""
        C = self.C if out is None else out
        w = 2 * np.pi * np.asarray(f_hz, dtype=float)
        n = self.n_states
        return np.array(
            [(C @ np.linalg.solve(1j * wi * np.eye(n) - self.A, self.B))[0, 0] for wi in w]
        )

    def poles(self) -> np.ndarray:
        return np.linalg.eigvals(self.A)


@dataclass(frozen=True)
class RigidPlant(_Plant):
    m: float = 5.0  # kg
    b: float = 20.0  # N s/m
    k: float = 0.0  # N/m

    state_names = ("x", "v")

    @property
    def A(self):
        return np.array([[0.0, 1.0], [-self.k / self.m, -self.b / self.m]])

    @property
    def B(self):
        return np.array([[0.0], [1.0 / self.m]])

    @property
    def E(self):
        return self.B.copy()

    @property
    def C(self):
        return np.array([[1.0, 0.0]])

    @property
    def total_mass(self) -> float:
        return self.m

    def scaled(self, mass: float = 1.0, damping: float = 1.0) -> RigidPlant:
        return dataclasses.replace(self, m=self.m * mass, b=self.b * damping)

    def tf(self, s):
        """Transfer function ``G(s) = 1 / (m s^2 + b s + k)``."""
        return 1.0 / (self.m * s**2 + self.b * s + self.k)

    def feedforward(self, r, rd, rdd, r3=0.0, r4=0.0, r5=0.0):
        """Inverse model: ``u_ff = m r'' + b r' + k r``."""
        return self.m * rdd + self.b * rd + self.k * r

    def reference_state(self, r, rd, rdd, r3=0.0, r4=0.0):
        return np.array([r, rd])


@dataclass(frozen=True)
class FrictionPlant(RigidPlant):
    """Rigid stage with smoothed Coulomb friction ``Fc tanh(v / v_eps)``: a nonlinear
    extension integrated with ``solve_ivp`` (``A, B`` are the friction-free linear part
    used for controller design)."""

    Fc: float = 2.0  # N
    v_eps: float = 1e-5  # m/s

    def rhs(self, _t, z, u, d):
        x, v = z
        f = u[0] + d[0] - self.b * v - self.k * x - self.Fc * np.tanh(v / self.v_eps)
        return np.array([v, f / self.m])


@dataclass(frozen=True)
class TwoMassPlant(_Plant):
    """Motor mass ``m1`` (force input, damping ``b1`` to ground) coupled to the wafer
    mass ``m2`` (damping ``b2`` to ground) by ``kf``, ``bf``. States ``[x1, v1, x2, v2]``;
    the sensor measures the wafer, ``y = x2``; the disturbance acts on ``m2``."""

    m1: float = 4.0
    m2: float = 1.0
    kf: float = 1.0e6
    bf: float = 40.0
    b1: float = 20.0
    b2: float = 0.0
    ff_flexible: bool = True  # feedforward includes the jerk/snap terms of the spring

    state_names = ("x1", "v1", "x2", "v2")

    @property
    def A(self):
        m1, m2, kf, bf = self.m1, self.m2, self.kf, self.bf
        return np.array(
            [
                [0, 1, 0, 0],
                [-kf / m1, -(bf + self.b1) / m1, kf / m1, bf / m1],
                [0, 0, 0, 1],
                [kf / m2, bf / m2, -kf / m2, -(bf + self.b2) / m2],
            ],
            dtype=float,
        )

    @property
    def B(self):
        return np.array([[0.0], [1.0 / self.m1], [0.0], [0.0]])

    @property
    def E(self):
        return np.array([[0.0], [0.0], [0.0], [1.0 / self.m2]])

    @property
    def C(self):
        return np.array([[0.0, 0.0, 1.0, 0.0]])

    @property
    def C_motor(self):
        return np.array([[1.0, 0.0, 0.0, 0.0]])

    @property
    def total_mass(self) -> float:
        return self.m1 + self.m2

    @property
    def m(self) -> float:  # rigid-body equivalent, for feedforward and PD design
        return self.m1 + self.m2

    @property
    def b(self) -> float:
        return self.b1 + self.b2

    k = 0.0

    @property
    def resonance_hz(self) -> float:
        """Free-free mode ``w = sqrt(kf (m1 + m2) / (m1 m2))`` (undamped)."""
        return np.sqrt(self.kf * (self.m1 + self.m2) / (self.m1 * self.m2)) / (2 * np.pi)

    @property
    def antiresonance_hz(self) -> float:
        """Zero of the collocated response ``x1/u``: ``w = sqrt(kf / m2)``."""
        return np.sqrt(self.kf / self.m2) / (2 * np.pi)

    def scaled(self, mass: float = 1.0, damping: float = 1.0) -> TwoMassPlant:
        return dataclasses.replace(
            self,
            m1=self.m1 * mass,
            m2=self.m2 * mass,
            b1=self.b1 * damping,
            b2=self.b2 * damping,
            bf=self.bf * damping,
        )

    def feedforward(self, r, rd, rdd, r3=0.0, r4=0.0, r5=0.0):
        """Inverse model for ``y = x2 = r``.

        The coupling must carry ``g = m2 r'' + b2 r'``; the deflection ``d = x1 - x2``
        solves ``kf d + bf d' = g``, to first order in ``bf / kf``
        ``d = g / kf - bf g' / kf^2``. The motor force is then

            u = m1 (r'' + d'') + b1 (r' + d') + g

        with ``g^(n)`` from the jerk, snap and the fifth derivative ("snap feedforward").
        With ``ff_flexible = False`` only the rigid-body part ``(m1 + m2) r'' + (b1 + b2) r'``
        is used."""
        u = self.m * rdd + self.b * rd
        if self.ff_flexible:
            kf, bf = self.kf, self.bf
            g1 = self.m2 * r3 + self.b2 * rdd
            g2 = self.m2 * r4 + self.b2 * r3
            g3 = self.m2 * r5 + self.b2 * r4
            d1 = g1 / kf - bf * g2 / kf**2
            d2 = g2 / kf - bf * g3 / kf**2
            u = u + self.m1 * d2 + self.b1 * d1
        return u

    def reference_state(self, r, rd, rdd, r3=0.0, r4=0.0):
        """States consistent with ``x2 = r``. The coupling must carry ``g = m2 r'' + b2 r'``:
        ``kf d + bf d' = g`` for the deflection ``d = x1 - x2``, whose quasi-static solution
        is ``d = g / kf - bf g' / kf^2`` (and ``d' = g' / kf - bf g'' / kf^2``). The motor
        velocity ``r' + d'`` matters: during a 0.1 m/s scan ramp ``m2 r^(3) / kf`` is about
        1 mm/s, which an LQR with a large motor-velocity gain would otherwise fight."""
        g = self.m2 * rdd + self.b2 * rd
        g1 = self.m2 * r3 + self.b2 * rdd
        g2 = self.m2 * r4 + self.b2 * r3
        d = g / self.kf - self.bf * g1 / self.kf**2
        dd = g1 / self.kf - self.bf * g2 / self.kf**2
        return np.array([r + d, rd + dd, r, rd])


@dataclass(frozen=True)
class TwoAxisPlant(_Plant):
    """Two axes (x, y), each a :class:`RigidPlant` or :class:`TwoMassPlant`, with force
    cross-talk ``u_applied = coupling @ u_commanded`` (e.g. actuator misalignment)."""

    x: _Plant = field(default_factory=RigidPlant)
    y: _Plant = field(default_factory=RigidPlant)
    coupling: tuple = ((1.0, 0.0), (0.0, 1.0))

    @property
    def Kc(self) -> np.ndarray:
        return np.asarray(self.coupling, dtype=float)

    @property
    def A(self):
        nx, ny = self.x.n_states, self.y.n_states
        A = np.zeros((nx + ny, nx + ny))
        A[:nx, :nx] = self.x.A
        A[nx:, nx:] = self.y.A
        return A

    @property
    def B(self):
        nx = self.x.n_states
        Bb = np.zeros((self.A.shape[0], 2))
        Bb[:nx, 0:1] = self.x.B
        Bb[nx:, 1:2] = self.y.B
        return Bb @ self.Kc

    @property
    def E(self):
        nx = self.x.n_states
        Eb = np.zeros((self.A.shape[0], 2))
        Eb[:nx, 0:1] = self.x.E
        Eb[nx:, 1:2] = self.y.E
        return Eb

    @property
    def C(self):
        nx, ny = self.x.n_states, self.y.n_states
        C = np.zeros((2, nx + ny))
        C[0, :nx] = self.x.C[0]
        C[1, nx:] = self.y.C[0]
        return C

    def scaled(self, mass: float = 1.0, damping: float = 1.0) -> TwoAxisPlant:
        return dataclasses.replace(
            self, x=self.x.scaled(mass, damping), y=self.y.scaled(mass, damping)
        )

    def feedforward(self, r, rd, rdd, r3=(0.0, 0.0), r4=(0.0, 0.0), r5=(0.0, 0.0)):
        """Per-axis inverse models, mapped through the inverse coupling so the applied
        forces equal the forces each axis needs."""
        f = np.array(
            [
                self.x.feedforward(r[0], rd[0], rdd[0], r3[0], r4[0], r5[0]),
                self.y.feedforward(r[1], rd[1], rdd[1], r3[1], r4[1], r5[1]),
            ]
        )
        return np.linalg.solve(self.Kc, f)

    def reference_state(self, r, rd, rdd, r3=(0.0, 0.0), r4=(0.0, 0.0)):
        return np.concatenate(
            [
                self.x.reference_state(r[0], rd[0], rdd[0], r3[0], r4[0]),
                self.y.reference_state(r[1], rd[1], rdd[1], r3[1], r4[1]),
            ]
        )

    def decoupler(self, nominal: np.ndarray | None = None) -> np.ndarray:
        """Static decoupling matrix ``K_c^{-1}`` (from the nominal coupling if given)."""
        return np.linalg.inv(self.Kc if nominal is None else np.asarray(nominal, dtype=float))


def free_response_rigid(m: float, b: float, x0: float, v0: float, t: np.ndarray) -> np.ndarray:
    """Analytic free response of ``m x'' + b x' = 0``: ``x = x0 + v0 m/b (1 - e^{-b t/m})``."""
    if b == 0:
        return x0 + v0 * t
    return x0 + v0 * m / b * (1 - np.exp(-b * t / m))


def step_response_msd(m: float, b: float, k: float, F: float, t: np.ndarray) -> np.ndarray:
    """Analytic response of ``m x'' + b x' + k x = F`` (step force, zero initial state),
    ``k > 0``, all damping regimes."""
    wn = np.sqrt(k / m)
    z = b / (2 * np.sqrt(k * m))
    xs = F / k
    if z < 1:
        wd = wn * np.sqrt(1 - z**2)
        return xs * (
            1 - np.exp(-z * wn * t) * (np.cos(wd * t) + z / np.sqrt(1 - z**2) * np.sin(wd * t))
        )
    if z == 1:
        return xs * (1 - np.exp(-wn * t) * (1 + wn * t))
    r1 = -wn * (z - np.sqrt(z**2 - 1))
    r2 = -wn * (z + np.sqrt(z**2 - 1))
    return xs * (1 + (r2 * np.exp(r1 * t) - r1 * np.exp(r2 * t)) / (r1 - r2))


def step_response_2nd_order(wn: float, zeta: float, L: float, t: np.ndarray) -> np.ndarray:
    """Unit-gain second-order step ``L * (1 - ...)`` for ``wn^2 / (s^2 + 2 zeta wn s + wn^2)``."""
    return step_response_msd(1.0, 2 * zeta * wn, wn**2, wn**2 * L, t)
