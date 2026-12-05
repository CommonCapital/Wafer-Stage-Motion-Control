"""Performance metrics of a simulated move (all on the *true* position, not the
noisy measurement).

* tracking error RMS / peak during the move and after it (residual vibration);
* 2 % settling time: last time ``|r_final - y|`` exceeds 2 % of the move length;
* overshoot: ``max(y - r_final) / L`` in percent (sign-aware for negative moves);
* actuator RMS / peak force, fraction of saturated samples, limit violations.
"""

from __future__ import annotations

import numpy as np

from .simulate import SimResult


def settling_time(t, y, final, L, tol=0.02, t_start=0.0) -> float:
    """Time (from ``t_start``) after which ``|y - final| <= tol |L|`` for good; ``inf``
    if the response has not settled by the end of the record."""
    out = np.abs(y - final) > tol * abs(L)
    if out[-1]:
        return np.inf
    idx = np.nonzero(out)[0]
    if len(idx) == 0:
        return 0.0
    return float(t[min(idx[-1] + 1, len(t) - 1)] - t_start)


def overshoot_pct(y, final, L) -> float:
    s = np.sign(L) if L else 1.0
    return float(max(0.0, np.max(s * (y - final))) / abs(L) * 100) if L else 0.0


def summarize(res: SimResult, axis: int = 0, t_move_end: float | None = None, u_max=None) -> dict:
    """Metrics for one axis. ``t_move_end`` splits the record into the move (tracking)
    and the residual window; by default the reference's last change, or the end of the
    record for a step (which has no tracking phase: the whole response is the move)."""
    t, r, y = res.t, res.r[:, axis], res.y[:, axis]
    e = r - y
    final = r[-1]
    L = final - y[0]  # move length from where the stage starts
    start = np.nonzero(np.abs(r - y[0]) > 0)[0]
    t0 = t[start[0]] if len(start) else 0.0
    if t_move_end is None:
        moving = np.nonzero(np.abs(np.diff(r)) > 0)[0]
        t_move_end = t[moving[-1] + 1] if len(moving) > 1 else t[-1]
    mv = t <= t_move_end + 1e-12
    after = ~mv
    u = res.u[:, min(axis, res.u.shape[1] - 1)]
    u_max = res.cfg.u_max if u_max is None else u_max
    return {
        "rms_error_move": float(np.sqrt(np.mean(e[mv] ** 2))),
        "peak_error_move": float(np.max(np.abs(e[mv]))),
        "rms_error_after": float(np.sqrt(np.mean(e[after] ** 2))) if after.any() else 0.0,
        "peak_error_after": float(np.max(np.abs(e[after]))) if after.any() else 0.0,
        "rms_error": float(np.sqrt(np.mean(e**2))),
        "peak_error": float(np.max(np.abs(e))),
        "settling_time": settling_time(t, y, final, L, t_start=t0) if L else 0.0,
        "overshoot_pct": overshoot_pct(y, final, L),
        "final_error": float(abs(e[-1])),
        "force_rms": float(np.sqrt(np.mean(u**2))),
        "force_peak": float(np.max(np.abs(u))),
        "saturation_fraction": float(np.mean(res.saturated[:, min(axis, res.u.shape[1] - 1)])),
        "limit_violation": bool(np.max(np.abs(res.u_cmd)) > u_max + 1e-9),
        "t_move_end": float(t_move_end),
    }


def window_error(res: SimResult, t0: float, t1: float, axis: int = 0) -> np.ndarray:
    """Tracking error samples inside ``[t0, t1]`` (e.g. an exposure window)."""
    sel = (res.t >= t0 - 1e-12) & (res.t <= t1 + 1e-12)
    return res.e[sel, axis]
