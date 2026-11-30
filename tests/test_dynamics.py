"""Automated verification suite for Hodgkin-Huxley and Morris-Lecar dynamics."""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis import (
    compute_fi_curve,
    compute_firing_rate_hz,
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
from src.solvers import solve_euler, solve_reference, solve_rk4


# ---------------------------------------------------------------------------
# (a) Resting potential stability under zero injected current (I_ext = 0)
# ---------------------------------------------------------------------------


def test_hh_resting_potential_stability_zero_current() -> None:
    """HH perturbed slightly from rest under I_ext=0 relaxes back without spiking."""
    y0 = hodgkin_huxley_steady_state(-65.0, HH_STANDARD_PARAMS)
    y_perturbed = y0.copy()
    y_perturbed[0] += 2.0  # +2 mV subthreshold perturbation

    res = solve_reference(
        hodgkin_huxley_rhs,
        t_span=(0.0, 200.0),
        y0=y_perturbed,
        method="BDF",
        args=(0.0, HH_STANDARD_PARAMS),
    )
    assert res.success, f"HH rest integration failed: {res.message}"

    spikes = detect_spikes(res.t, res.y[0], threshold=0.0)
    assert spikes.size == 0, f"Unexpected spikes at I_ext=0: {spikes}"

    v_end = float(res.y[0, -1])
    assert -65.5 < v_end < -64.5, f"HH resting potential drifted to {v_end} mV"
    rhs_end = hodgkin_huxley_rhs(res.t[-1], res.y[:, -1], 0.0, HH_STANDARD_PARAMS)
    assert np.linalg.norm(rhs_end) < 1e-3, f"HH did not converge to steady state: {rhs_end}"


@pytest.mark.parametrize("params", [ML_TYPE_I_PARAMS, ML_TYPE_II_PARAMS])
def test_ml_resting_potential_stability_zero_current(params: dict) -> None:
    """ML Type I and Type II relax to their stable equilibria at I_ext=0."""
    fps = find_ml_fixed_points(params, i_ext=0.0)
    stable_fps = [fp for fp in fps if fp["stable"]]
    assert len(stable_fps) >= 1, f"Expected at least one stable fixed point at I_ext=0, got {fps}"
    v_eq = stable_fps[0]["V"]

    y0 = morris_lecar_steady_state(v_eq, params)
    y_perturbed = y0.copy()
    y_perturbed[0] += 3.0  # +3 mV subthreshold perturbation

    res = solve_reference(
        morris_lecar_rhs,
        t_span=(0.0, 500.0),
        y0=y_perturbed,
        method="BDF",
        args=(0.0, params),
    )
    assert res.success, f"ML rest integration failed: {res.message}"

    spikes = detect_spikes(res.t, res.y[0], threshold=0.0)
    assert spikes.size == 0, f"Unexpected spikes at I_ext=0: {spikes}"
    assert abs(float(res.y[0, -1]) - v_eq) < 0.05
    rhs_end = morris_lecar_rhs(res.t[-1], res.y[:, -1], 0.0, params)
    assert np.linalg.norm(rhs_end) < 1e-4


# ---------------------------------------------------------------------------
# (b) Convergence of spike timing & waveform error + Euler instability flagging
# ---------------------------------------------------------------------------


def test_hh_euler_blowup_flagged_at_large_dt() -> None:
    """Forward Euler must detect and flag blow-up on HH when dt is too large."""
    y0 = hodgkin_huxley_steady_state(-65.0, HH_STANDARD_PARAMS)
    res_coarse = solve_euler(
        hodgkin_huxley_rhs,
        t_span=(0.0, 100.0),
        y0=y0,
        dt=0.15,
        args=(10.0, HH_STANDARD_PARAMS),
    )
    assert not res_coarse.success
    assert res_coarse.status == "blowup"


def test_hh_rk4_vs_euler_timestep_convergence() -> None:
    """Waveform and spike-time errors decrease with dt; RK4 outperforms Euler."""
    y0 = hodgkin_huxley_steady_state(-65.0, HH_STANDARD_PARAMS)
    dt_values = [0.04, 0.02, 0.01, 0.005]

    conv = track_step_size_convergence(
        rhs_fn=hodgkin_huxley_rhs,
        y0=y0,
        params=HH_STANDARD_PARAMS,
        i_ext=10.0,
        t_span=(0.0, 100.0),
        dt_values=dt_values,
        solvers=("euler", "rk4"),
        reference_method="BDF",
        spike_threshold=0.0,
    )

    euler_recs = conv["records"]["euler"]
    rk4_recs = conv["records"]["rk4"]
    assert all(r["success"] for r in euler_recs), "Expected Euler stable for dt <= 0.04 ms"
    assert all(r["success"] for r in rk4_recs), "Expected RK4 stable for dt <= 0.04 ms"

    euler_l2 = [r["rel_l2_error"] for r in euler_recs]
    rk4_l2 = [r["rel_l2_error"] for r in rk4_recs]
    euler_mae = [r["spike_time_mae_ms"] for r in euler_recs]
    rk4_mae = [r["spike_time_mae_ms"] for r in rk4_recs]

    # Monotonic error reduction as dt decreases
    assert euler_l2[-1] < euler_l2[0]
    assert euler_mae[-1] < euler_mae[0]
    assert rk4_l2[-1] < rk4_l2[0]
    assert rk4_mae[-1] < rk4_mae[0]

    # RK4 strictly more accurate than Euler at every matched timestep
    for e_err, r_err in zip(euler_l2, rk4_l2):
        assert r_err < e_err
    for e_mae, r_mae in zip(euler_mae, rk4_mae):
        assert r_mae < e_mae

    # Check empirical convergence order: RK4 (~4th order) vs Euler (~1st order)
    euler_ratio = euler_l2[0] / euler_l2[2]  # dt 0.04 -> 0.01 (4x step reduction)
    rk4_ratio = rk4_l2[0] / rk4_l2[2]
    assert 2.0 < euler_ratio < 10.0, f"Unexpected Euler scaling ratio: {euler_ratio}"
    assert rk4_ratio > 50.0, f"Expected higher-order RK4 convergence ratio, got {rk4_ratio}"


def test_bdf_and_radau_reference_agreement() -> None:
    """Stiff-aware reference solvers BDF and Radau agree tightly on HH spike timing."""
    y0 = hodgkin_huxley_steady_state(-65.0, HH_STANDARD_PARAMS)
    t_eval = np.linspace(0.0, 100.0, 2001)
    bdf = solve_reference(
        hodgkin_huxley_rhs, (0.0, 100.0), y0, method="BDF", t_eval=t_eval,
        rtol=1e-9, atol=1e-11, max_step=0.1, args=(10.0, HH_STANDARD_PARAMS)
    )
    radau = solve_reference(
        hodgkin_huxley_rhs, (0.0, 100.0), y0, method="Radau", t_eval=t_eval,
        rtol=1e-9, atol=1e-11, max_step=0.1, args=(10.0, HH_STANDARD_PARAMS)
    )
    assert bdf.success and radau.success
    sp_bdf = detect_spikes(bdf.t, bdf.y[0])
    sp_radau = detect_spikes(radau.t, radau.y[0])
    assert sp_bdf.size == sp_radau.size and sp_bdf.size >= 5
    assert float(np.max(np.abs(sp_bdf - sp_radau))) < 0.02


# ---------------------------------------------------------------------------
# (c) Qualitative Type I (SNIC) vs Type II (Hopf) Morris-Lecar excitability
# ---------------------------------------------------------------------------


def test_ml_type_i_vs_type_ii_fixed_point_topology() -> None:
    """At I_ext=0, Type I has 3 equilibria (node, saddle, unstable); Type II has 1."""
    fps_1 = find_ml_fixed_points(ML_TYPE_I_PARAMS, i_ext=0.0)
    fps_2 = find_ml_fixed_points(ML_TYPE_II_PARAMS, i_ext=0.0)

    assert len(fps_1) == 3, f"Expected 3 fixed points for Type I, got {fps_1}"
    assert any(fp["classification"] == "saddle" for fp in fps_1)
    assert len(fps_2) == 1, f"Expected 1 fixed point for Type II, got {fps_2}"
    assert fps_2[0]["stable"]

    # Verify nullcline intersection residuals are near zero
    for params, fps in [(ML_TYPE_I_PARAMS, fps_1), (ML_TYPE_II_PARAMS, fps_2)]:
        for fp in fps:
            wv, ww = compute_ml_nullclines(np.array([fp["V"]]), params, i_ext=0.0)
            assert abs(float(wv[0] - ww[0])) < 1e-8
            rhs = morris_lecar_rhs(0.0, np.array([fp["V"], fp["w"]]), 0.0, params)
            assert np.linalg.norm(rhs) < 1e-7


def test_ml_type_i_continuous_vs_type_ii_abrupt_onset() -> None:
    """Type I supports low-frequency (<4 Hz) onset; Type II jumps abruptly (>8 Hz)."""
    y0_1 = morris_lecar_steady_state(-60.0, ML_TYPE_I_PARAMS)
    y0_2 = morris_lecar_steady_state(-60.0, ML_TYPE_II_PARAMS)

    # Probe Type I near SNIC threshold (40..44 uA/cm^2) over long window for low-freq ISIs
    fi_1 = compute_fi_curve(
        morris_lecar_rhs,
        y0_1,
        ML_TYPE_I_PARAMS,
        currents=[38.0, 40.0, 40.5, 42.0, 45.0],
        t_span=(0.0, 2500.0),
        transient_ms=500.0,
        solver="rk4",
        dt=0.1,
    )
    active_1 = fi_1["rates_hz"][fi_1["rates_hz"] > 0.0]
    assert active_1.size >= 2
    min_rate_1 = float(np.min(active_1))
    assert 0.0 < min_rate_1 < 4.0, f"Expected low-frequency Type I onset (<4 Hz), got {min_rate_1}"

    # Probe Type II near Hopf threshold (86..96 uA/cm^2)
    fi_2 = compute_fi_curve(
        morris_lecar_rhs,
        y0_2,
        ML_TYPE_II_PARAMS,
        currents=[86.0, 88.0, 90.0, 92.0, 96.0],
        t_span=(0.0, 2000.0),
        transient_ms=500.0,
        solver="rk4",
        dt=0.1,
    )
    assert fi_2["rates_hz"][0] == 0.0  # silent below Hopf threshold
    active_2 = fi_2["rates_hz"][fi_2["rates_hz"] > 0.0]
    assert active_2.size >= 2
    min_rate_2 = float(np.min(active_2))
    assert min_rate_2 > 8.0, f"Expected abrupt nonzero Type II onset (>8 Hz), got {min_rate_2}"
    assert min_rate_2 > 2.0 * min_rate_1


# ---------------------------------------------------------------------------
# Open-loop perturbation waveforms (step and sinusoidal)
# ---------------------------------------------------------------------------


def test_open_loop_step_and_periodic_drives_evoke_controlled_spiking() -> None:
    """Open-loop step and sinusoidal drives produce expected spiking responses."""
    y0 = morris_lecar_steady_state(-60.0, ML_TYPE_I_PARAMS)

    # Subthreshold baseline (I=30) + suprathreshold step (Delta=+25 during [200, 700] ms)
    step_fn = make_step_drive(i_base=30.0, delta_i=25.0, t_on=200.0, t_off=700.0)
    res_step = solve_rk4(morris_lecar_rhs, (0.0, 1000.0), y0, dt=0.1, args=(step_fn, ML_TYPE_I_PARAMS))
    assert res_step.success
    sp_step = detect_spikes(res_step.t, res_step.y[0], threshold=0.0)
    assert sp_step.size >= 3
    assert np.all(sp_step >= 200.0) and np.all(sp_step <= 750.0)

    # Subthreshold mean (I=37): constant drive is silent; low-frequency (5 Hz) sinusoidal
    # modulation evokes 1:1 spiking while 10 Hz at the same amplitude is low-pass filtered.
    res_base = solve_rk4(morris_lecar_rhs, (0.0, 1600.0), y0, dt=0.1, args=(37.0, ML_TYPE_I_PARAMS))
    sin_5hz = make_periodic_drive(i_base=37.0, amplitude=8.0, freq_hz=5.0)
    sin_10hz_low = make_periodic_drive(i_base=37.0, amplitude=8.0, freq_hz=10.0)
    sin_10hz_hi = make_periodic_drive(i_base=37.0, amplitude=12.0, freq_hz=10.0)

    res_5hz = solve_rk4(morris_lecar_rhs, (0.0, 1600.0), y0, dt=0.1, args=(sin_5hz, ML_TYPE_I_PARAMS))
    res_10hz_low = solve_rk4(morris_lecar_rhs, (0.0, 1600.0), y0, dt=0.1, args=(sin_10hz_low, ML_TYPE_I_PARAMS))
    res_10hz_hi = solve_rk4(morris_lecar_rhs, (0.0, 1600.0), y0, dt=0.1, args=(sin_10hz_hi, ML_TYPE_I_PARAMS))

    assert res_base.success and res_5hz.success and res_10hz_low.success and res_10hz_hi.success
    assert detect_spikes(res_base.t, res_base.y[0]).size == 0
    assert detect_spikes(res_10hz_low.t, res_10hz_low.y[0]).size == 0

    rate_5hz = compute_firing_rate_hz(detect_spikes(res_5hz.t, res_5hz.y[0]), 0.0, 1600.0, transient_ms=400.0)
    rate_10hz_hi = compute_firing_rate_hz(detect_spikes(res_10hz_hi.t, res_10hz_hi.y[0]), 0.0, 1600.0, transient_ms=400.0)
    assert 4.5 <= rate_5hz <= 5.5
    assert rate_10hz_hi > 0.0
