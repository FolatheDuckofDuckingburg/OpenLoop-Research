"""Reproducible OpenLoop experiment runner for HH (4D) and Morris-Lecar (2D).

Generates:
- results/fi_and_timestep_convergence.png
- results/ml_phase_plane.png
- results/experiment_metrics.json
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import scipy

from src.analysis import (
    compute_fi_curve,
    compute_firing_rate_hz,
    compute_isis,
    compute_ml_nullclines,
    detect_spikes,
    find_ml_fixed_points,
    track_step_size_convergence,
)
from src.models import (
    HH_STANDARD_PARAMS,
    ML_TYPE_I_PARAMS,
    ML_TYPE_II_PARAMS,
    hodgkin_huxley_rhs,
    hodgkin_huxley_steady_state,
    make_periodic_drive,
    make_step_drive,
    morris_lecar_rhs,
    morris_lecar_steady_state,
)
from src.plotting import plot_fi_and_timestep_convergence, plot_ml_phase_plane
from src.solvers import solve_euler, solve_reference, solve_rk4

SEED = 0
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _build_quiver(params: dict[str, Any], i_ext: float) -> list[tuple[float, float, float, float]]:
    """Compute normalized vector-field arrows on the (V, w) Morris-Lecar plane."""
    vs = np.linspace(-75.0, 50.0, 18)
    ws = np.linspace(-0.02, 0.70, 14)
    v_span = 135.0
    w_span = 0.80
    arrows: list[tuple[float, float, float, float]] = []
    for v_val in vs:
        for w_val in ws:
            dv, dw = morris_lecar_rhs(0.0, np.array([v_val, w_val]), i_ext, params)
            # Normalize in visual aspect coordinates
            vx_s = dv / v_span
            wy_s = dw / w_span
            mag = float(np.hypot(vx_s, wy_s))
            if mag > 1e-12:
                arrows.append((float(v_val), float(w_val), float(vx_s / mag), float(wy_s / mag)))
    return arrows


def _json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays/complex eigenvalues to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, complex):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def run_all(results_dir: Path = RESULTS_DIR, seed: int = SEED) -> dict[str, Any]:
    """Run all baseline, open-loop perturbation, convergence, and phase-plane experiments."""
    rng = np.random.default_rng(seed)
    _ = rng.random()  # Reserve deterministic RNG instance for protocol logging

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
    }

    y0_hh = hodgkin_huxley_steady_state(-65.0, HH_STANDARD_PARAMS)
    y0_ml1 = morris_lecar_steady_state(-60.0, ML_TYPE_I_PARAMS)
    y0_ml2 = morris_lecar_steady_state(-60.0, ML_TYPE_II_PARAMS)

    # -----------------------------------------------------------------------
    # 1. Baseline constant-current f-I curves
    # -----------------------------------------------------------------------
    ml1_currents = np.array(
        [30.0, 35.0, 39.0, 40.0, 40.5, 41.0, 42.0, 44.0, 46.0, 50.0, 60.0, 75.0, 90.0, 105.0, 112.0, 120.0]
    )
    ml2_currents = np.array(
        [30.0, 50.0, 70.0, 84.0, 88.0, 89.0, 90.0, 92.0, 95.0, 100.0, 110.0, 120.0, 130.0]
    )
    hh_currents = np.array(
        [0.0, 2.5, 5.0, 6.0, 6.5, 7.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 26.0]
    )

    print("[1/5] Computing baseline f-I curves...", flush=True)
    fi_ml1_rk4 = compute_fi_curve(
        morris_lecar_rhs, y0_ml1, ML_TYPE_I_PARAMS, ml1_currents,
        t_span=(0.0, 1800.0), transient_ms=400.0, solver="rk4", dt=0.1,
    )
    fi_ml1_bdf = compute_fi_curve(
        morris_lecar_rhs, y0_ml1, ML_TYPE_I_PARAMS, ml1_currents,
        t_span=(0.0, 1800.0), transient_ms=400.0, solver="BDF", dt=0.25, max_step=2.0, rtol=1e-6, atol=1e-8,
    )

    fi_ml2_rk4 = compute_fi_curve(
        morris_lecar_rhs, y0_ml2, ML_TYPE_II_PARAMS, ml2_currents,
        t_span=(0.0, 1800.0), transient_ms=400.0, solver="rk4", dt=0.1,
    )
    fi_ml2_bdf = compute_fi_curve(
        morris_lecar_rhs, y0_ml2, ML_TYPE_II_PARAMS, ml2_currents,
        t_span=(0.0, 1800.0), transient_ms=400.0, solver="BDF", dt=0.25, max_step=2.0, rtol=1e-6, atol=1e-8,
    )

    fi_hh_bdf = compute_fi_curve(
        hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, hh_currents,
        t_span=(0.0, 250.0), transient_ms=70.0, solver="BDF", dt=0.05, max_step=0.5, rtol=1e-6, atol=1e-8,
    )
    fi_hh_rk4 = compute_fi_curve(
        hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, hh_currents,
        t_span=(0.0, 250.0), transient_ms=70.0, solver="rk4", dt=0.025,
    )
    fi_hh_euler = compute_fi_curve(
        hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, hh_currents,
        t_span=(0.0, 250.0), transient_ms=70.0, solver="euler", dt=0.025,
    )

    # -----------------------------------------------------------------------
    # 2. Timestep convergence & computational cost comparison (HH vs ML)
    # -----------------------------------------------------------------------
    print("[2/5] Running timestep convergence & solver cost sweeps...", flush=True)
    dt_values = [0.25, 0.15, 0.10, 0.05, 0.025, 0.01, 0.005]
    conv_hh = track_step_size_convergence(
        hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, i_ext=10.0,
        t_span=(0.0, 100.0), dt_values=dt_values, solvers=("euler", "rk4"),
        reference_method="BDF",
    )
    conv_ml1 = track_step_size_convergence(
        morris_lecar_rhs, y0_ml1, ML_TYPE_I_PARAMS, i_ext=50.0,
        t_span=(0.0, 250.0), dt_values=dt_values, solvers=("euler", "rk4"),
        reference_method="BDF",
    )

    # Direct wall-clock comparison over 200 ms active spiking window
    hh_bdf_cost = solve_reference(
        hodgkin_huxley_rhs, (0.0, 200.0), y0_hh, method="BDF",
        rtol=1e-9, atol=1e-11, args=(10.0, HH_STANDARD_PARAMS),
    )
    hh_radau_cost = solve_reference(
        hodgkin_huxley_rhs, (0.0, 200.0), y0_hh, method="Radau",
        rtol=1e-9, atol=1e-11, args=(10.0, HH_STANDARD_PARAMS),
    )
    hh_rk4_cost = solve_rk4(
        hodgkin_huxley_rhs, (0.0, 200.0), y0_hh, dt=0.025, args=(10.0, HH_STANDARD_PARAMS),
    )
    hh_eul_cost = solve_euler(
        hodgkin_huxley_rhs, (0.0, 200.0), y0_hh, dt=0.025, args=(10.0, HH_STANDARD_PARAMS),
    )
    ml_bdf_cost = solve_reference(
        morris_lecar_rhs, (0.0, 200.0), y0_ml1, method="BDF",
        rtol=1e-9, atol=1e-11, args=(50.0, ML_TYPE_I_PARAMS),
    )
    ml_radau_cost = solve_reference(
        morris_lecar_rhs, (0.0, 200.0), y0_ml1, method="Radau",
        rtol=1e-9, atol=1e-11, args=(50.0, ML_TYPE_I_PARAMS),
    )
    ml_rk4_cost = solve_rk4(
        morris_lecar_rhs, (0.0, 200.0), y0_ml1, dt=0.025, args=(50.0, ML_TYPE_I_PARAMS),
    )
    ml_eul_cost = solve_euler(
        morris_lecar_rhs, (0.0, 200.0), y0_ml1, dt=0.025, args=(50.0, ML_TYPE_I_PARAMS),
    )

    cost_summary = {
        "window_ms": 200.0,
        "hh_bdf_ms": hh_bdf_cost.wall_time_s * 1000.0,
        "hh_bdf_nfev": hh_bdf_cost.nfev,
        "hh_radau_ms": hh_radau_cost.wall_time_s * 1000.0,
        "hh_radau_nfev": hh_radau_cost.nfev,
        "hh_rk4_ms": hh_rk4_cost.wall_time_s * 1000.0,
        "hh_rk4_nfev": hh_rk4_cost.nfev,
        "hh_euler_ms": hh_eul_cost.wall_time_s * 1000.0,
        "hh_euler_nfev": hh_eul_cost.nfev,
        "ml1_bdf_ms": ml_bdf_cost.wall_time_s * 1000.0,
        "ml1_bdf_nfev": ml_bdf_cost.nfev,
        "ml1_radau_ms": ml_radau_cost.wall_time_s * 1000.0,
        "ml1_radau_nfev": ml_radau_cost.nfev,
        "ml1_rk4_ms": ml_rk4_cost.wall_time_s * 1000.0,
        "ml1_rk4_nfev": ml_rk4_cost.nfev,
        "ml1_euler_ms": ml_eul_cost.wall_time_s * 1000.0,
        "ml1_euler_nfev": ml_eul_cost.nfev,
    }

    # -----------------------------------------------------------------------
    # 3. Open-loop step & sinusoidal perturbation experiments
    # -----------------------------------------------------------------------
    print("[3/5] Running open-loop step & sinusoidal perturbation sweeps...", flush=True)
    step_experiments: dict[str, Any] = {}
    for label, rhs_fn, y0, params, i_base, delta_i, t_on, t_off, t_end, dt_val in [
        ("ml_type_i", morris_lecar_rhs, y0_ml1, ML_TYPE_I_PARAMS, 35.0, 15.0, 200.0, 700.0, 1000.0, 0.05),
        ("ml_type_ii", morris_lecar_rhs, y0_ml2, ML_TYPE_II_PARAMS, 80.0, 20.0, 200.0, 700.0, 1000.0, 0.05),
        ("hh", hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, 2.0, 8.0, 50.0, 200.0, 300.0, 0.025),
    ]:
        step_fn = make_step_drive(i_base, delta_i, t_on, t_off)
        res_base = solve_rk4(rhs_fn, (0.0, t_end), y0, dt=dt_val, args=(i_base, params))
        res_step = solve_rk4(rhs_fn, (0.0, t_end), y0, dt=dt_val, args=(step_fn, params))
        sp_base = detect_spikes(res_base.t, res_base.y[0])
        sp_step = detect_spikes(res_step.t, res_step.y[0])
        in_window = sp_step[(sp_step >= t_on) & (sp_step <= t_off)]
        step_experiments[label] = {
            "i_base": i_base,
            "delta_i": delta_i,
            "t_on": t_on,
            "t_off": t_off,
            "baseline_spikes": int(sp_base.size),
            "step_total_spikes": int(sp_step.size),
            "step_window_spikes": int(in_window.size),
            "first_spike_latency_ms": float(in_window[0] - t_on) if in_window.size > 0 else None,
            "mean_isi_in_step_ms": float(np.mean(compute_isis(in_window))) if in_window.size >= 2 else None,
        }

    sin_experiments: dict[str, Any] = {}
    for label, rhs_fn, y0, params, i_base, amp, freqs, t_end, transient, dt_val in [
        ("ml_type_i", morris_lecar_rhs, y0_ml1, ML_TYPE_I_PARAMS, 38.0, 10.0, [2.0, 5.0, 10.0, 15.0, 20.0], 2000.0, 400.0, 0.1),
        ("ml_type_ii", morris_lecar_rhs, y0_ml2, ML_TYPE_II_PARAMS, 86.0, 10.0, [2.0, 5.0, 10.0, 15.0, 20.0], 2000.0, 400.0, 0.1),
        ("hh", hodgkin_huxley_rhs, y0_hh, HH_STANDARD_PARAMS, 5.0, 5.0, [20.0, 50.0, 70.0, 100.0], 400.0, 100.0, 0.025),
    ]:
        res_const = solve_rk4(rhs_fn, (0.0, t_end), y0, dt=dt_val, args=(i_base, params))
        sp_const = detect_spikes(res_const.t, res_const.y[0])
        rate_const = compute_firing_rate_hz(sp_const, 0.0, t_end, transient_ms=transient)
        freq_rows = []
        for f_hz in freqs:
            sin_fn = make_periodic_drive(i_base, amp, f_hz)
            res_sin = solve_rk4(rhs_fn, (0.0, t_end), y0, dt=dt_val, args=(sin_fn, params))
            sp_sin = detect_spikes(res_sin.t, res_sin.y[0])
            rate_sin = compute_firing_rate_hz(sp_sin, 0.0, t_end, transient_ms=transient)
            freq_rows.append(
                {
                    "drive_freq_hz": float(f_hz),
                    "n_spikes": int(sp_sin.size),
                    "firing_rate_hz": float(rate_sin),
                }
            )
        sin_experiments[label] = {
            "i_base": i_base,
            "amplitude": amp,
            "baseline_constant_rate_hz": float(rate_const),
            "sweeps": freq_rows,
        }

    # -----------------------------------------------------------------------
    # 4. Morris-Lecar phase plane & nullcline data
    # -----------------------------------------------------------------------
    print("[4/5] Computing Morris-Lecar phase planes & nullclines...", flush=True)
    v_grid = np.linspace(-80.0, 55.0, 600)
    phase_plane_data: dict[str, Any] = {}
    for key, params, y0, i_ext, amp_sin in [
        ("type_i", ML_TYPE_I_PARAMS, y0_ml1, 48.0, 12.0),
        ("type_ii", ML_TYPE_II_PARAMS, y0_ml2, 100.0, 12.0),
    ]:
        w_v_null, w_w_null = compute_ml_nullclines(v_grid, params, i_ext=i_ext)
        fps = find_ml_fixed_points(params, i_ext=i_ext)
        t_eval_pp = np.linspace(0.0, 1000.0, 4001)
        res_base = solve_reference(
            morris_lecar_rhs, (0.0, 1000.0), y0, method="BDF",
            t_eval=t_eval_pp, rtol=1e-9, atol=1e-11, args=(i_ext, params),
        )
        sin_fn = make_periodic_drive(i_ext, amp_sin, freq_hz=10.0)
        res_sin = solve_rk4(
            morris_lecar_rhs, (0.0, 1000.0), y0, dt=0.05, args=(sin_fn, params),
        )
        # Keep post-transient orbit segment for clean phase-plane plotting
        mask_b = res_base.t >= 600.0
        mask_s = res_sin.t >= 600.0
        phase_plane_data[key] = {
            "i_ext": i_ext,
            "v_grid": v_grid,
            "w_v_null": w_v_null,
            "w_w_null": w_w_null,
            "fixed_points": fps,
            "quiver": _build_quiver(params, i_ext),
            "traj_base_v": res_base.y[0, mask_b],
            "traj_base_w": res_base.y[1, mask_b],
            "traj_sin_v": res_sin.y[0, mask_s],
            "traj_sin_w": res_sin.y[1, mask_s],
        }

    # -----------------------------------------------------------------------
    # 5. Render figures and save structured JSON metrics
    # -----------------------------------------------------------------------
    print("[5/5] Rendering PNG figures and saving metrics JSON...", flush=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    fig1_path = results_dir / "fi_and_timestep_convergence.png"
    fig2_path = results_dir / "ml_phase_plane.png"
    metrics_path = results_dir / "experiment_metrics.json"

    plot_fi_and_timestep_convergence(
        {
            "seed": seed,
            "versions": versions,
            "fi_ml1_rk4": fi_ml1_rk4,
            "fi_ml1_bdf": fi_ml1_bdf,
            "fi_ml2_rk4": fi_ml2_rk4,
            "fi_ml2_bdf": fi_ml2_bdf,
            "fi_hh_bdf": fi_hh_bdf,
            "fi_hh_rk4": fi_hh_rk4,
            "fi_hh_euler": fi_hh_euler,
            "conv_hh": conv_hh,
            "conv_ml1": conv_ml1,
            "cost_summary": cost_summary,
        },
        fig1_path,
    )
    plot_ml_phase_plane(phase_plane_data, fig2_path)

    summary_payload = {
        "seed": seed,
        "versions": versions,
        "plotting_backend": "Pillow (2x supersampled; matplotlib.ft2font blocked by OS Application Control policy)",
        "solver_configs": {
            "bdf_reference": {"method": "BDF", "rtol": 1e-10, "atol": 1e-12, "max_step_conv": 0.05},
            "radau_reference": {"method": "Radau", "rtol": 1e-9, "atol": 1e-11},
            "dt_sequence_ms": dt_values,
        },
        "fi_curves": {
            "ml_type_i_rk4": fi_ml1_rk4,
            "ml_type_i_bdf": fi_ml1_bdf,
            "ml_type_ii_rk4": fi_ml2_rk4,
            "ml_type_ii_bdf": fi_ml2_bdf,
            "hh_bdf": fi_hh_bdf,
            "hh_rk4": fi_hh_rk4,
            "hh_euler": fi_hh_euler,
        },
        "timestep_convergence": {
            "hh": conv_hh["records"],
            "ml_type_i": conv_ml1["records"],
        },
        "cost_summary": cost_summary,
        "open_loop_step": step_experiments,
        "open_loop_sinusoidal": sin_experiments,
        "ml_phase_plane_fixed_points": {
            "type_i_I48": phase_plane_data["type_i"]["fixed_points"],
            "type_ii_I100": phase_plane_data["type_ii"]["fixed_points"],
            "type_i_I0": find_ml_fixed_points(ML_TYPE_I_PARAMS, 0.0),
            "type_ii_I0": find_ml_fixed_points(ML_TYPE_II_PARAMS, 0.0),
        },
        "artifacts": {
            "fi_and_timestep_convergence": str(fig1_path),
            "ml_phase_plane": str(fig2_path),
        },
    }
    metrics_path.write_text(json.dumps(_json_safe(summary_payload), indent=2), encoding="utf-8")
    return summary_payload


if __name__ == "__main__":
    out = run_all()
    print("Generated:", out["artifacts"])
    print("Cost summary (200 ms):", out["cost_summary"])
