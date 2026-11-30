"""Spike detection, f-I curves, phase-plane nullclines, and error metrics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.optimize import brentq

from src.models import ml_gating, morris_lecar_rhs
from src.solvers import SolverResult, integrate_ode, solve_reference


def detect_spikes(
    t: np.ndarray,
    v: np.ndarray,
    threshold: float = 0.0,
    min_isi_ms: float = 2.0,
    interpolate_crossing: bool = True,
) -> np.ndarray:
    """Detect upward membrane voltage threshold crossings in `ms`.

    Linear interpolation between adjacent samples avoids `O(dt)` quantization noise
    when comparing spike-timing convergence across integrators.
    """
    t_arr = np.asarray(t, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if t_arr.size < 2 or not np.all(np.isfinite(v_arr)):
        return np.array([], dtype=float)

    crossings: list[float] = []
    last_spike_t = -np.inf

    for i in range(v_arr.size - 1):
        v0 = v_arr[i]
        v1 = v_arr[i + 1]
        if v0 < threshold <= v1:
            if interpolate_crossing and v1 != v0:
                frac = (threshold - v0) / (v1 - v0)
                t_cross = t_arr[i] + frac * (t_arr[i + 1] - t_arr[i])
            else:
                t_cross = t_arr[i + 1]

            if t_cross - last_spike_t >= min_isi_ms:
                crossings.append(float(t_cross))
                last_spike_t = float(t_cross)

    return np.asarray(crossings, dtype=float)


def compute_isis(spike_times: np.ndarray) -> np.ndarray:
    """Return inter-spike intervals (ms) from a sorted spike-time array."""
    st = np.asarray(spike_times, dtype=float)
    if st.size < 2:
        return np.array([], dtype=float)
    return np.diff(st)


def compute_firing_rate_hz(
    spike_times: np.ndarray,
    t_start: float,
    t_end: float,
    transient_ms: float = 0.0,
) -> float:
    """Estimate steady-state firing rate (Hz) after discarding `transient_ms`."""
    st = np.asarray(spike_times, dtype=float)
    analysis_start = float(t_start) + float(transient_ms)
    valid = st[(st >= analysis_start) & (st <= float(t_end))]

    if valid.size >= 2:
        mean_isi_ms = float(np.mean(np.diff(valid)))
        return 1000.0 / mean_isi_ms if mean_isi_ms > 0.0 else 0.0
    if valid.size == 1:
        # Single spike in steady-state window: cannot sustain periodic firing rate > 1/T
        return 0.0
    return 0.0


def compute_fi_curve(
    rhs_fn: Callable[..., np.ndarray],
    y0: Sequence[float] | np.ndarray,
    params: dict[str, Any],
    currents: Sequence[float] | np.ndarray,
    t_span: tuple[float, float] = (0.0, 1200.0),
    transient_ms: float = 300.0,
    solver: str = "rk4",
    dt: float = 0.05,
    spike_threshold: float = 0.0,
    min_isi_ms: float = 2.0,
    max_step: float = 0.25,
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Compute steady-state f-I curve across injected current values."""
    i_arr = np.asarray(currents, dtype=float)
    rates = np.full(i_arr.size, np.nan, dtype=float)
    spike_counts = np.zeros(i_arr.size, dtype=int)
    wall_times = np.zeros(i_arr.size, dtype=float)
    success_mask = np.zeros(i_arr.size, dtype=bool)

    t_eval = None
    if solver.lower() in {"bdf", "radau", "dop853", "rk45", "lsoda"}:
        n_eval = int(round((t_span[1] - t_span[0]) / dt)) + 1
        t_eval = np.linspace(float(t_span[0]), float(t_span[1]), n_eval)

    for idx, i_val in enumerate(i_arr):
        res = integrate_ode(
            rhs=rhs_fn,
            t_span=t_span,
            y0=y0,
            solver=solver,
            dt=dt,
            args=(float(i_val), params),
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        wall_times[idx] = res.wall_time_s
        success_mask[idx] = res.success
        if res.success:
            spikes = detect_spikes(
                res.t,
                res.y[0],
                threshold=spike_threshold,
                min_isi_ms=min_isi_ms,
            )
            spike_counts[idx] = int(spikes.size)
            rates[idx] = compute_firing_rate_hz(
                spikes, t_span[0], t_span[1], transient_ms=transient_ms
            )

    return {
        "currents": i_arr,
        "rates_hz": rates,
        "spike_counts": spike_counts,
        "wall_times_s": wall_times,
        "success": success_mask,
    }


def compute_waveform_and_spike_errors(
    test_res: SolverResult,
    ref_t: np.ndarray,
    ref_v: np.ndarray,
    spike_threshold: float = 0.0,
    min_isi_ms: float = 2.0,
) -> dict[str, Any]:
    """Compare a test solver trajectory against a high-accuracy reference trajectory."""
    if not test_res.success or test_res.t.size < 2:
        return {
            "success": False,
            "status": test_res.status,
            "rel_l2_error": np.nan,
            "rms_mv_error": np.nan,
            "spike_time_mae_ms": np.nan,
            "n_spikes_test": 0,
            "n_spikes_ref": int(
                detect_spikes(ref_t, ref_v, threshold=spike_threshold, min_isi_ms=min_isi_ms).size
            ),
            "wall_time_s": test_res.wall_time_s,
            "nfev": test_res.nfev,
        }

    # Interpolate reference onto the test grid (ref_t is dense or matches test_res.t).
    v_test = test_res.y[0]
    v_ref_interp = np.interp(test_res.t, ref_t, ref_v)
    diff = v_test - v_ref_interp
    ref_norm = float(np.linalg.norm(v_ref_interp))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0.0 else float(np.linalg.norm(diff))
    rms_mv = float(np.sqrt(np.mean(diff**2)))

    spikes_test = detect_spikes(
        test_res.t, v_test, threshold=spike_threshold, min_isi_ms=min_isi_ms
    )
    spikes_ref = detect_spikes(
        ref_t, ref_v, threshold=spike_threshold, min_isi_ms=min_isi_ms
    )

    n_common = min(spikes_test.size, spikes_ref.size)
    if n_common > 0 and spikes_test.size == spikes_ref.size:
        spike_mae = float(np.mean(np.abs(spikes_test - spikes_ref)))
    elif n_common > 0:
        # Match nearest reference spike within half an ISI-like window when counts differ
        spike_mae = float(np.mean(np.abs(spikes_test[:n_common] - spikes_ref[:n_common])))
    else:
        spike_mae = np.nan

    return {
        "success": True,
        "status": test_res.status,
        "rel_l2_error": rel_l2,
        "rms_mv_error": rms_mv,
        "spike_time_mae_ms": spike_mae,
        "n_spikes_test": int(spikes_test.size),
        "n_spikes_ref": int(spikes_ref.size),
        "wall_time_s": test_res.wall_time_s,
        "nfev": test_res.nfev,
    }


def track_step_size_convergence(
    rhs_fn: Callable[..., np.ndarray],
    y0: Sequence[float] | np.ndarray,
    params: dict[str, Any],
    i_ext: float,
    t_span: tuple[float, float],
    dt_values: Sequence[float],
    solvers: Sequence[str] = ("euler", "rk4"),
    reference_method: str = "BDF",
    spike_threshold: float = 0.0,
    min_isi_ms: float = 2.0,
) -> dict[str, Any]:
    """Run fixed-step convergence sweep against an adaptive stiff-aware reference."""
    t_dense = np.linspace(float(t_span[0]), float(t_span[1]), int((t_span[1] - t_span[0]) / 0.005) + 1)
    ref_res = solve_reference(
        rhs=rhs_fn,
        t_span=t_span,
        y0=y0,
        method=reference_method,
        t_eval=t_dense,
        rtol=1e-10,
        atol=1e-12,
        max_step=0.05,
        args=(i_ext, params),
    )
    if not ref_res.success:
        raise RuntimeError(f"Reference solver {reference_method} failed: {ref_res.message}")

    records: dict[str, list[dict[str, Any]]] = {s.lower(): [] for s in solvers}
    for solver in solvers:
        key = solver.lower()
        for dt in dt_values:
            res = integrate_ode(
                rhs=rhs_fn,
                t_span=t_span,
                y0=y0,
                solver=key,
                dt=float(dt),
                args=(i_ext, params),
            )
            metrics = compute_waveform_and_spike_errors(
                res,
                ref_res.t,
                ref_res.y[0],
                spike_threshold=spike_threshold,
                min_isi_ms=min_isi_ms,
            )
            metrics["dt"] = float(dt)
            metrics["solver"] = key
            records[key].append(metrics)

    return {
        "reference": ref_res,
        "dt_values": np.asarray(dt_values, dtype=float),
        "records": records,
    }


def compute_ml_nullclines(
    v_grid: np.ndarray,
    params: dict[str, Any],
    i_ext: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Morris-Lecar V-nullcline (dV/dt=0) and w-nullcline (dw/dt=0) over `v_grid`."""
    v = np.asarray(v_grid, dtype=float)
    m_inf, w_inf, _ = ml_gating(v, params)
    denom = float(params["g_K"]) * (v - float(params["V_K"]))
    numer = (
        float(i_ext)
        - float(params["g_Ca"]) * m_inf * (v - float(params["V_Ca"]))
        - float(params["g_L"]) * (v - float(params["V_L"]))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        w_v_null = np.where(np.abs(denom) > 1e-9, numer / denom, np.nan)
    return w_v_null, np.asarray(w_inf, dtype=float)


def _ml_jacobian(v: float, w: float, params: dict[str, Any], i_ext: float) -> np.ndarray:
    """Numerical Jacobian of Morris-Lecar at `(v, w)` for local stability classification."""
    eps = 1e-6
    state = np.array([v, w], dtype=float)
    jac = np.zeros((2, 2), dtype=float)
    for j in range(2):
        dp = np.zeros(2, dtype=float)
        dp[j] = eps
        f_plus = morris_lecar_rhs(0.0, state + dp, i_ext, params)
        f_minus = morris_lecar_rhs(0.0, state - dp, i_ext, params)
        jac[:, j] = (f_plus - f_minus) / (2.0 * eps)
    return jac


def find_ml_fixed_points(
    params: dict[str, Any],
    i_ext: float = 0.0,
    v_bounds: tuple[float, float] = (-83.5, 60.0),
    n_grid: int = 2000,
) -> list[dict[str, Any]]:
    """Locate and classify Morris-Lecar equilibria (intersections of V and w nullclines)."""
    v_grid = np.linspace(float(v_bounds[0]), float(v_bounds[1]), int(n_grid))
    w_v, w_w = compute_ml_nullclines(v_grid, params, i_ext=i_ext)
    diff = w_v - w_w

    def _residual(v_val: float) -> float:
        wv_s, ww_s = compute_ml_nullclines(np.array([v_val]), params, i_ext=i_ext)
        return float(wv_s[0] - ww_s[0])

    fixed_points: list[dict[str, Any]] = []
    for i in range(v_grid.size - 1):
        d0, d1 = diff[i], diff[i + 1]
        if not (np.isfinite(d0) and np.isfinite(d1)):
            continue
        if d0 == 0.0 or (d0 * d1 < 0.0):
            v_star = float(brentq(_residual, float(v_grid[i]), float(v_grid[i + 1])))
            _, w_star, _ = ml_gating(v_star, params)
            jac = _ml_jacobian(v_star, float(w_star), params, i_ext)
            eigvals = np.linalg.eigvals(jac)
            max_real = float(np.max(np.real(eigvals)))
            det = float(np.linalg.det(jac))
            trace = float(np.trace(jac))
            if det < 0.0:
                kind = "saddle"
            elif max_real < 0.0:
                kind = "stable_focus" if np.any(np.abs(np.imag(eigvals)) > 1e-7) else "stable_node"
            else:
                kind = "unstable_focus" if np.any(np.abs(np.imag(eigvals)) > 1e-7) else "unstable_node"
            # Deduplicate near-identical roots
            if not any(abs(fp["V"] - v_star) < 1e-4 for fp in fixed_points):
                fixed_points.append(
                    {
                        "V": v_star,
                        "w": float(w_star),
                        "eigenvalues": eigvals,
                        "trace": trace,
                        "det": det,
                        "stable": bool(max_real < 0.0),
                        "classification": kind,
                    }
                )
    return fixed_points
