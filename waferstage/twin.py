"""Educational lithography digital twin: stage error during exposure -> blurred image.

While a wafer point passes under the exposure slit (duration ``tau = slit / v_scan``)
the stage tracking error ``delta(t) = r(t) - y(t)`` moves the projected image relative
to the wafer. With a constant dose rate, the dose-weighted (incoherent) time average is

    I_eff(x, y) = sum_t w_t I(x - dx_t, y - dy_t),        sum_t w_t = 1,

which in Fourier space is a multiplication by the *exposure kernel*

    K(f) = sum_t w_t exp(-2 pi i (fx dx_t + fy dy_t)),
    I_eff = F^-1[ F(I) K ].

This is exact for any shifts (no interpolation) on the periodic tile used by the
lithography model. The resist threshold is applied only after the dose is accumulated.

Two standard summary statistics of the error in the window:
* moving average ``MA = mean(delta)``: a pure placement (overlay) shift;
* moving standard deviation ``MSD = std(delta)``: blur, which costs image contrast.
For a Gaussian error with standard deviation ``s``, a sinusoid of period ``p`` keeps a
fraction ``exp(-2 pi^2 s^2 / p^2)`` of its modulation.

The lithography model comes from the Computational Lithography Simulator
(https://github.com/CommonCapital/Computational-Lithography-Simulator), an optional
dependency (``pip install wafer-stage-control[twin]``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NM = 1e-9


def exposure_kernel(fx: np.ndarray, fy: np.ndarray, dx, dy, w=None) -> np.ndarray:
    """``K(f) = sum_t w_t exp(-2 pi i (fx dx_t + fy dy_t))`` on the frequency grid."""
    dx = np.atleast_1d(np.asarray(dx, dtype=float))
    dy = np.atleast_1d(np.asarray(dy, dtype=float))
    w = np.full(len(dx), 1.0 / len(dx)) if w is None else np.asarray(w, dtype=float) / np.sum(w)
    K = np.zeros(np.broadcast(fx, fy).shape, dtype=complex)
    for wi, a, b in zip(w, dx, dy, strict=True):
        K += wi * np.exp(-2j * np.pi * (fx * a + fy * b))
    return K


def time_average_image(I: np.ndarray, pixel: float, dx, dy, w=None) -> np.ndarray:
    """Dose-weighted average of ``I`` shifted by ``(dx_t, dy_t)`` [m] (periodic tile)."""
    ny, nx = I.shape
    fx = np.fft.fftfreq(nx, pixel)[None, :]
    fy = np.fft.fftfreq(ny, pixel)[:, None]
    K = exposure_kernel(fx, fy, dx, dy, w)
    return np.real(np.fft.ifft2(np.fft.fft2(I) * K))


def window_stats(delta: np.ndarray) -> dict:
    """MA and MSD of an error trace (per axis columns) [m]."""
    d = np.atleast_2d(delta)
    if d.shape[0] < d.shape[1]:
        d = d.T
    return {"ma": d.mean(axis=0), "msd": d.std(axis=0), "rms": np.sqrt((d**2).mean(axis=0))}


# ------------------------------------------------------------------ scan scenario
@dataclass
class ScanTrace:
    t: np.ndarray  # exposure-window times [s]
    dx: np.ndarray  # scan-axis error r - y [m]
    dy: np.ndarray  # cross-axis error [m]
    v_scan: float
    T_acc: float
    tau: float  # exposure time per wafer point = slit / v_scan
    sim: object  # full SimResult


def scan_trace(
    v_scan: float = 0.1,
    controller: str = "PD+FF",
    noise: float = 0.0,
    delay: int = 0,
    white_force: float = 0.0,
    slit: float = 2e-3,
    settle: float = 0.0,
    coupling=((1.0, 0.03), (0.03, 1.0)),
    u_max: float = 50.0,
    Ts: float = 1e-4,
    notch: bool = True,
    seed: int = 0,
    acc_margin: float = 0.8,
    delay_compensation: int | None = None,
    **opts,
) -> ScanTrace:
    """Scan the flexible two-axis stage at ``v_scan`` and return the tracking error during
    the exposure of one wafer point.

    The x axis accelerates (quintic velocity profile, the shortest ramp whose rigid-body
    feedforward stays below ``acc_margin * u_max``), waits ``settle``, then scans at
    constant velocity for ``tau = slit / v_scan``; the y axis holds position and sees the
    x forces through the ``coupling`` matrix. The controller is designed on the nominal
    model and decouples with the inverse nominal coupling. The sensor delay is known and
    compensated unless ``delay_compensation`` says otherwise."""
    from .model import make_controller
    from .plants import TwoAxisPlant, TwoMassPlant
    from .simulate import Disturbance, SimConfig, simulate
    from .trajectory import QUINTIC_VMAX, Scan, Step

    P = TwoAxisPlant(TwoMassPlant(), TwoMassPlant(), coupling)
    m = P.x.total_mass
    T_acc = QUINTIC_VMAX * v_scan * m / (acc_margin * u_max) + 1e-12
    T_acc = max(T_acc, 5e-3)
    tau = slit / v_scan
    ref_x = Scan(v_scan, T_acc, settle + tau)
    c = make_controller(controller, P, Ts, u_max, notch=notch, **opts)
    cfg = SimConfig(
        Ts=Ts,
        t_end=T_acc + settle + tau + 1e-3,
        u_max=u_max,
        noise_rms=noise,
        delay=delay,
        seed=seed,
        disturbance=Disturbance(white_rms=white_force),
        delay_compensation=delay if delay_compensation is None else delay_compensation,
    )
    res = simulate(P, c, [ref_x, Step(0.0)], cfg)
    t0 = T_acc + settle
    sel = (res.t >= t0 - 1e-12) & (res.t <= t0 + tau + 1e-12)
    e = res.e[sel]
    return ScanTrace(res.t[sel], e[:, 0], e[:, 1], v_scan, T_acc, tau, res)


# ------------------------------------------------------------------ lithography
def litho_setup(kind: str = "line_space"):
    """Reference lithography model (193 nm, NA 0.85, disk sigma 0.5, anchored dose).
    ``kind``: ``line_space`` (100 nm L/S, CD site) or a 2D family name (EPE)."""
    from lithography.model import build

    cfg = {
        "grid": {"nx": 240, "ny": 64, "pixel": 5e-9}
        if kind == "line_space"
        else {"nx": 256, "ny": 256, "pixel": 5e-9},
        "optics": {"wavelength": 193e-9, "NA": 0.85},
        "source": {"kind": "disk", "sigma": 0.5, "step": 0.1},
        "imaging": {"kernel_tol": 1e-2},
        "resist": {"threshold": 0.5, "dose": "anchor"},
        "anchor": {"pattern": {"type": "anchor_trenches"}},
        "pattern": (
            {"type": "line_space", "space_nm": 100, "pitch_nm": 200}
            if kind == "line_space"
            else {"type": "family", "family": kind, "seed": 1}
        ),
    }
    if kind == "line_space":
        cfg.pop("anchor")
    return build(cfg)


@dataclass
class TwinResult:
    I: np.ndarray  # static aerial image
    I_eff: np.ndarray  # exposure-averaged image
    metrics: dict
    setup: object


def evaluate_exposure(S, dx, dy, w=None, focus: float = 0.0) -> TwinResult:
    """Image the target, average it over the stage error trace and measure CD / EPE /
    NILS-like contrast with the anchored resist."""
    from lithography.metrics import edge_samples, epe, epe_stats, iou, measure_cd

    g = S.grid
    T = S.target
    I = S.imager.aerial(T, focus)
    Ie = time_average_image(I, g.dx, dx, dy, w)
    V0 = S.resist.latent(I, g)
    V = S.resist.latent(Ie, g)
    m = {
        "contrast_static": float((I.max() - I.min()) / (I.max() + I.min())),
        "contrast_eff": float((Ie.max() - Ie.min()) / (Ie.max() + Ie.min())),
        "iou": iou(V >= 0, T),
    }
    for site in S.pattern.sites[:1]:
        r0 = measure_cd(V0, g, site, I)
        r = measure_cd(V, g, site, Ie)
        m["cd_static_nm"] = r0["cd"] / NM
        m["cd_nm"] = np.nan if r["missing"] or r["bridged"] else r["cd"] / NM
        m["cd_error_nm"] = m["cd_nm"] - site.target / NM
        m["nils"] = r["nils"]
        m["nils_static"] = r0["nils"]
    if S.pattern.family != "line_space":
        smp = edge_samples(T, g)
        e0, miss0 = epe(V0, g, smp)
        e, miss = epe(V, g, smp)
        s0, s = epe_stats(e0, miss0), epe_stats(e, miss)
        m["epe_rms_static_nm"] = s0["epe_rms_nm"]
        m["epe_rms_nm"] = s["epe_rms_nm"]
        m["epe_missing"] = s["epe_missing"]
    return TwinResult(I, Ie, m, S)


def sinusoid_blur_factor(sigma: float, period: float) -> float:
    """Contrast kept by a sinusoid of period ``p`` under Gaussian jitter ``sigma``."""
    return float(np.exp(-2 * np.pi**2 * sigma**2 / period**2))
