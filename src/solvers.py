"""Numerical ODE solvers and step-size sensitivity tracking."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

RhsFn = Callable[..., np.ndarray]


@dataclass
class SolverResult:
    """Standardized integration output across fixed-step and adaptive solvers.

    Attributes:
        t: Time grid of shape `(n_steps,)`.
        y: State trajectory of shape `(n_vars, n_steps)` (matches `solve_ivp`).
        method: Solver identifier string.
        dt: Nominal fixed step size in ms (`None` for adaptive solvers).
        success: Whether integration completed without divergence or solver failure.
        status: `"ok"`, `"blowup"`, or `"solver_error"`.
        message: Human-readable status or failure explanation.
        wall_time_s: Elapsed wall-clock time in seconds.
        nfev: Number of right-hand-side evaluations.
    """

    t: np.ndarray
    y: np.ndarray
    method: str
    dt: float | None
    success: bool
    status: str
    message: str
    wall_time_s: float
    nfev: int


def _build_fixed_grid(t_span: tuple[float, float], dt: float) -> np.ndarray:
    """Construct a deterministic time grid from t0 to t1 with step size dt."""
    t0, t1 = float(t_span[0]), float(t_span[1])
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if t1 <= t0:
        raise ValueError(f"t_span must satisfy t1 > t0, got {t_span}")
    n_steps = int(np.floor((t1 - t0) / dt + 1e-12))
    t = t0 + np.arange(n_steps + 1, dtype=float) * dt
    if t[-1] < t1 - 1e-12:
        t = np.append(t, t1)
    else:
        t[-1] = t1
    return t


def _state_exploded(y: np.ndarray, max_abs_state: float) -> bool:
    """Return True if state contains non-finite values or exceeds safe magnitude."""
    return bool((not np.all(np.isfinite(y))) or np.max(np.abs(y)) > max_abs_state)


def solve_euler(
    rhs: RhsFn,
    t_span: tuple[float, float],
    y0: Sequence[float] | np.ndarray,
    dt: float,
    args: tuple[Any, ...] = (),
    max_abs_state: float = 500.0,
) -> SolverResult:
    """Integrate an ODE system using explicit Forward Euler."""
    t_start = time.perf_counter()
    t = _build_fixed_grid(t_span, dt)
    y0_arr = np.asarray(y0, dtype=float)
    n_vars = y0_arr.size
    n_pts = t.size
    y = np.full((n_vars, n_pts), np.nan, dtype=float)
    y[:, 0] = y0_arr

    nfev = 0
    for idx in range(n_pts - 1):
        h = float(t[idx + 1] - t[idx])
        k1 = np.asarray(rhs(float(t[idx]), y[:, idx], *args), dtype=float)
        nfev += 1
        if _state_exploded(k1, 1e8):
            wall = time.perf_counter() - t_start
            return SolverResult(
                t=t[: idx + 1],
                y=y[:, : idx + 1],
                method="euler",
                dt=float(dt),
                success=False,
                status="blowup",
                message=f"Forward Euler RHS blew up at t={t[idx]:.4f} ms (dt={dt} ms).",
                wall_time_s=wall,
                nfev=nfev,
            )
        y_next = y[:, idx] + h * k1
        if _state_exploded(y_next, max_abs_state):
            wall = time.perf_counter() - t_start
            return SolverResult(
                t=t[: idx + 1],
                y=y[:, : idx + 1],
                method="euler",
                dt=float(dt),
                success=False,
                status="blowup",
                message=(
                    f"Forward Euler state exceeded |y|>{max_abs_state} or became "
                    f"non-finite at t={t[idx + 1]:.4f} ms (dt={dt} ms)."
                ),
                wall_time_s=wall,
                nfev=nfev,
            )
        y[:, idx + 1] = y_next

    wall = time.perf_counter() - t_start
    return SolverResult(
        t=t,
        y=y,
        method="euler",
        dt=float(dt),
        success=True,
        status="ok",
        message="Completed successfully.",
        wall_time_s=wall,
        nfev=nfev,
    )


def solve_rk4(
    rhs: RhsFn,
    t_span: tuple[float, float],
    y0: Sequence[float] | np.ndarray,
    dt: float,
    args: tuple[Any, ...] = (),
    max_abs_state: float = 500.0,
) -> SolverResult:
    """Integrate an ODE system using classic 4th-order Runge-Kutta (RK4)."""
    t_start = time.perf_counter()
    t = _build_fixed_grid(t_span, dt)
    y0_arr = np.asarray(y0, dtype=float)
    n_vars = y0_arr.size
    n_pts = t.size
    y = np.full((n_vars, n_pts), np.nan, dtype=float)
    y[:, 0] = y0_arr

    nfev = 0
    for idx in range(n_pts - 1):
        ti = float(t[idx])
        h = float(t[idx + 1] - ti)
        yi = y[:, idx]

        k1 = np.asarray(rhs(ti, yi, *args), dtype=float)
        k2 = np.asarray(rhs(ti + 0.5 * h, yi + 0.5 * h * k1, *args), dtype=float)
        k3 = np.asarray(rhs(ti + 0.5 * h, yi + 0.5 * h * k2, *args), dtype=float)
        k4 = np.asarray(rhs(ti + h, yi + h * k3, *args), dtype=float)
        nfev += 4

        if (
            _state_exploded(k1, 1e8)
            or _state_exploded(k2, 1e8)
            or _state_exploded(k3, 1e8)
            or _state_exploded(k4, 1e8)
        ):
            wall = time.perf_counter() - t_start
            return SolverResult(
                t=t[: idx + 1],
                y=y[:, : idx + 1],
                method="rk4",
                dt=float(dt),
                success=False,
                status="blowup",
                message=f"RK4 stage derivative blew up at t={ti:.4f} ms (dt={dt} ms).",
                wall_time_s=wall,
                nfev=nfev,
            )

        y_next = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if _state_exploded(y_next, max_abs_state):
            wall = time.perf_counter() - t_start
            return SolverResult(
                t=t[: idx + 1],
                y=y[:, : idx + 1],
                method="rk4",
                dt=float(dt),
                success=False,
                status="blowup",
                message=(
                    f"RK4 state exceeded |y|>{max_abs_state} or became non-finite "
                    f"at t={t[idx + 1]:.4f} ms (dt={dt} ms)."
                ),
                wall_time_s=wall,
                nfev=nfev,
            )
        y[:, idx + 1] = y_next

    wall = time.perf_counter() - t_start
    return SolverResult(
        t=t,
        y=y,
        method="rk4",
        dt=float(dt),
        success=True,
        status="ok",
        message="Completed successfully.",
        wall_time_s=wall,
        nfev=nfev,
    )


def solve_reference(
    rhs: RhsFn,
    t_span: tuple[float, float],
    y0: Sequence[float] | np.ndarray,
    method: str = "BDF",
    t_eval: np.ndarray | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    max_step: float = np.inf,
    args: tuple[Any, ...] = (),
) -> SolverResult:
    """Integrate using `scipy.integrate.solve_ivp` (BDF/Radau stiff-aware reference)."""
    t_start = time.perf_counter()
    y0_arr = np.asarray(y0, dtype=float)
    sol = solve_ivp(
        fun=rhs,
        t_span=(float(t_span[0]), float(t_span[1])),
        y0=y0_arr,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        args=args,
    )
    wall = time.perf_counter() - t_start
    status = "ok" if sol.success else "solver_error"
    return SolverResult(
        t=np.asarray(sol.t, dtype=float),
        y=np.asarray(sol.y, dtype=float),
        method=method,
        dt=None,
        success=bool(sol.success),
        status=status,
        message=str(sol.message),
        wall_time_s=wall,
        nfev=int(sol.nfev),
    )


def integrate_ode(
    rhs: RhsFn,
    t_span: tuple[float, float],
    y0: Sequence[float] | np.ndarray,
    solver: str = "rk4",
    dt: float = 0.025,
    args: tuple[Any, ...] = (),
    t_eval: np.ndarray | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    max_step: float = np.inf,
) -> SolverResult:
    """Unified dispatch across Euler, RK4, and SciPy reference solvers."""
    key = solver.lower()
    if key == "euler":
        return solve_euler(rhs, t_span, y0, dt=dt, args=args)
    if key == "rk4":
        return solve_rk4(rhs, t_span, y0, dt=dt, args=args)
    if key in {"bdf", "radau", "dop853", "rk45", "lsoda"}:
        return solve_reference(
            rhs,
            t_span,
            y0,
            method=solver,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            args=args,
        )
    raise ValueError(f"Unsupported solver '{solver}'.")
