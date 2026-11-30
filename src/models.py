"""Conductance-based neuron models: Hodgkin-Huxley (4D) and Morris-Lecar (2D).

Parameter provenance follows METHODOLOGY.md:
- [LITERATURE] parameter sets use standard textbook/canonical conventions and units.
  Exact primary-source edition/table details should still be cross-checked if used
  for archival publication.
- [EXPLORATORY] parameter sets are explicitly separated for numerical/dynamical probes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

CurrentFn = Callable[[float], float]


# ---------------------------------------------------------------------------
# External current (open-loop drive) builders
# ---------------------------------------------------------------------------


def make_constant_drive(i_amp: float) -> CurrentFn:
    """Return a constant external current function I_ext(t) = i_amp (uA/cm^2)."""

    def _drive(_t: float) -> float:
        return float(i_amp)

    return _drive


def make_step_drive(
    i_base: float,
    delta_i: float,
    t_on: float,
    t_off: float,
) -> CurrentFn:
    """Return an open-loop rectangular step current pulse I_ext(t) (uA/cm^2)."""

    def _drive(t: float) -> float:
        if t_on <= t < t_off:
            return float(i_base + delta_i)
        return float(i_base)

    return _drive


def make_periodic_drive(
    i_base: float,
    amplitude: float,
    freq_hz: float,
    phase_rad: float = 0.0,
) -> CurrentFn:
    """Return an open-loop sinusoidal current drive I_ext(t) (uA/cm^2).

    Note: Time `t` is in ms, so angular frequency is 2 * pi * freq_hz * 1e-3 rad/ms.
    """
    omega_per_ms = 2.0 * np.pi * freq_hz * 1e-3

    def _drive(t: float) -> float:
        return float(i_base + amplitude * np.sin(omega_per_ms * t + phase_rad))

    return _drive


def _resolve_i_ext(i_ext: float | CurrentFn, t: float) -> float:
    """Evaluate scalar or callable external current at time `t`."""
    if callable(i_ext):
        return float(i_ext(t))
    return float(i_ext)


def _vtrap_scalar(x: float, y: float) -> float:
    """Scalar fast-path for x / (exp(x / y) - 1) near the x = 0 singularity."""
    z = x / y
    if abs(z) < 1e-6:
        return y * (1.0 - 0.5 * z + (z * z) / 12.0)
    return x / math.expm1(z)


def _vtrap(x: float | np.ndarray, y: float) -> float | np.ndarray:
    """Compute x / (exp(x / y) - 1) safely near the x = 0 removable singularity."""
    if np.ndim(x) == 0:
        return _vtrap_scalar(float(x), float(y))
    z = np.asarray(x, dtype=float) / y
    # Use Taylor series y * (1 - z/2 + z^2/12) where |z| < 1e-6 to avoid 0/0.
    small = np.abs(z) < 1e-6
    safe_z = np.where(small, 1.0, z)
    exact = y * safe_z / np.expm1(safe_z)
    approx = y * (1.0 - 0.5 * z + (z * z) / 12.0)
    return np.where(small, approx, exact)


# ---------------------------------------------------------------------------
# 4-variable Hodgkin-Huxley (HH) model
# ---------------------------------------------------------------------------

HH_STANDARD_PARAMS: dict[str, Any] = {
    "provenance": "LITERATURE",
    "citation": (
        "Hodgkin & Huxley (1952), shifted to resting-potential convention "
        "V_rest ~= -65 mV (Dayan & Abbott / Ermentrout & Terman convention; "
        "original 1952 paper used V_rest = 0 mV depolarization-reversed or shifted)."
    ),
    "units": {
        "V": "mV",
        "t": "ms",
        "C_m": "uF/cm^2",
        "g": "mS/cm^2",
        "I": "uA/cm^2",
        "T_celsius": "degC",
    },
    "C_m": 1.0,
    "g_Na": 120.0,
    "g_K": 36.0,
    "g_L": 0.3,
    "E_Na": 50.0,
    "E_K": -77.0,
    "E_L": -54.387,
    "V_shift": -65.0,
    "T_celsius": 6.3,
    "Q10": 3.0,
}

HH_EXPLORATORY_WARM_PARAMS: dict[str, Any] = {
    **HH_STANDARD_PARAMS,
    "provenance": "EXPLORATORY",
    "citation": (
        "Exploratory elevated-temperature regime (16.3 degC, Q10^1 = 3x faster gating "
        "kinetics) for testing numerical stiffness sensitivity."
    ),
    "T_celsius": 16.3,
}


def hh_rates(
    v: float | np.ndarray,
    params: dict[str, Any] = HH_STANDARD_PARAMS,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Compute Hodgkin-Huxley alpha/beta rate constants (1/ms) at voltage `v` (mV)."""
    v_shift = float(params["V_shift"])
    if np.ndim(v) == 0:
        u_s = float(v) - v_shift
        return (
            0.1 * _vtrap_scalar(25.0 - u_s, 10.0),
            4.0 * math.exp(-u_s / 18.0),
            0.07 * math.exp(-u_s / 20.0),
            1.0 / (math.exp((30.0 - u_s) / 10.0) + 1.0),
            0.01 * _vtrap_scalar(10.0 - u_s, 10.0),
            0.125 * math.exp(-u_s / 80.0),
        )

    u = np.asarray(v, dtype=float) - v_shift  # depolarization relative to V_shift

    alpha_m = 0.1 * _vtrap(25.0 - u, 10.0)
    beta_m = 4.0 * np.exp(-u / 18.0)

    alpha_h = 0.07 * np.exp(-u / 20.0)
    beta_h = 1.0 / (np.exp((30.0 - u) / 10.0) + 1.0)

    alpha_n = 0.01 * _vtrap(10.0 - u, 10.0)
    beta_n = 0.125 * np.exp(-u / 80.0)

    return alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n


def hh_temperature_factor(params: dict[str, Any] = HH_STANDARD_PARAMS) -> float:
    """Compute Q10 temperature scaling factor phi = Q10^((T - 6.3)/10)."""
    q10 = float(params["Q10"])
    temp_c = float(params["T_celsius"])
    return float(q10 ** ((temp_c - 6.3) / 10.0))


def hodgkin_huxley_steady_state(
    v: float = -65.0,
    params: dict[str, Any] = HH_STANDARD_PARAMS,
) -> np.ndarray:
    """Return equilibrium state [V, m_inf(V), h_inf(V), n_inf(V)] at voltage `v`."""
    am, bm, ah, bh, an, bn = hh_rates(v, params)
    m_inf = am / (am + bm)
    h_inf = ah / (ah + bh)
    n_inf = an / (an + bn)
    return np.array([float(v), float(m_inf), float(h_inf), float(n_inf)], dtype=float)


def hodgkin_huxley_currents(
    state: np.ndarray,
    params: dict[str, Any] = HH_STANDARD_PARAMS,
) -> tuple[float, float, float]:
    """Compute ionic currents (I_Na, I_K, I_L) in uA/cm^2 (outward positive)."""
    v, m, h, n = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    i_na = float(params["g_Na"]) * (m**3) * h * (v - float(params["E_Na"]))
    i_k = float(params["g_K"]) * (n**4) * (v - float(params["E_K"]))
    i_l = float(params["g_L"]) * (v - float(params["E_L"]))
    return i_na, i_k, i_l


def hodgkin_huxley_rhs(
    t: float,
    state: np.ndarray,
    i_ext: float | CurrentFn = 0.0,
    params: dict[str, Any] = HH_STANDARD_PARAMS,
) -> np.ndarray:
    """Right-hand side d/dt [V, m, h, n] for the 4-variable Hodgkin-Huxley model."""
    v, m, h, n = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    # Clamp exponent arguments safely only against overflow if solver diverges
    if not np.isfinite(v) or abs(v) > 500.0:
        return np.array([np.nan, np.nan, np.nan, np.nan], dtype=float)

    i_na, i_k, i_l = hodgkin_huxley_currents(state, params)
    i_in = _resolve_i_ext(i_ext, t)
    dv = (i_in - i_na - i_k - i_l) / float(params["C_m"])

    am, bm, ah, bh, an, bn = hh_rates(v, params)
    phi = hh_temperature_factor(params)

    dm = phi * (am * (1.0 - m) - bm * m)
    dh = phi * (ah * (1.0 - h) - bh * h)
    dn = phi * (an * (1.0 - n) - bn * n)
    return np.array([dv, dm, dh, dn], dtype=float)


# ---------------------------------------------------------------------------
# 2-variable Morris-Lecar (ML) model
# ---------------------------------------------------------------------------

ML_TYPE_I_PARAMS: dict[str, Any] = {
    "provenance": "LITERATURE",
    "regime": "Type I (SNIC-like continuous low-frequency onset)",
    "citation": (
        "Morris & Lecar (1981) / Rinzel & Ermentrout (1989, 1998) canonical "
        "Type I parameter set (g_Ca=4.0, V3=12.0, V4=17.4, phi=1/15)."
    ),
    "units": {
        "V": "mV",
        "t": "ms",
        "C_m": "uF/cm^2",
        "g": "mS/cm^2",
        "I": "uA/cm^2",
        "phi": "1/ms",
    },
    "C_m": 20.0,
    "g_Ca": 4.0,
    "g_K": 8.0,
    "g_L": 2.0,
    "V_Ca": 120.0,
    "V_K": -84.0,
    "V_L": -60.0,
    "V1": -1.2,
    "V2": 18.0,
    "V3": 12.0,
    "V4": 17.4,
    "phi": 1.0 / 15.0,
}

ML_TYPE_II_PARAMS: dict[str, Any] = {
    "provenance": "LITERATURE",
    "regime": "Type II (Hopf-like discontinuous firing onset)",
    "citation": (
        "Morris & Lecar (1981) / Rinzel & Ermentrout (1989, 1998) canonical "
        "Type II parameter set (g_Ca=4.4, V3=2.0, V4=30.0, phi=0.04)."
    ),
    "units": {
        "V": "mV",
        "t": "ms",
        "C_m": "uF/cm^2",
        "g": "mS/cm^2",
        "I": "uA/cm^2",
        "phi": "1/ms",
    },
    "C_m": 20.0,
    "g_Ca": 4.4,
    "g_K": 8.0,
    "g_L": 2.0,
    "V_Ca": 120.0,
    "V_K": -84.0,
    "V_L": -60.0,
    "V1": -1.2,
    "V2": 18.0,
    "V3": 2.0,
    "V4": 30.0,
    "phi": 0.04,
}

ML_EXPLORATORY_FAST_PARAMS: dict[str, Any] = {
    **ML_TYPE_I_PARAMS,
    "provenance": "EXPLORATORY",
    "regime": "Exploratory accelerated recovery (phi=0.25)",
    "citation": (
        "Exploratory modification of ML_TYPE_I_PARAMS increasing recovery rate phi "
        "from 1/15 to 0.25 1/ms to reduce timescale separation."
    ),
    "phi": 0.25,
}


def ml_gating(
    v: float | np.ndarray,
    params: dict[str, Any],
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Compute Morris-Lecar m_inf(V), w_inf(V), and tau_w(V) (ms)."""
    if np.ndim(v) == 0:
        vs = float(v)
        m_inf_s = 0.5 * (1.0 + math.tanh((vs - float(params["V1"])) / float(params["V2"])))
        arg_w_s = (vs - float(params["V3"])) / float(params["V4"])
        w_inf_s = 0.5 * (1.0 + math.tanh(arg_w_s))
        tau_w_s = 1.0 / math.cosh(0.5 * arg_w_s)
        return m_inf_s, w_inf_s, tau_w_s

    v_arr = np.asarray(v, dtype=float)
    m_inf = 0.5 * (1.0 + np.tanh((v_arr - float(params["V1"])) / float(params["V2"])))
    arg_w = (v_arr - float(params["V3"])) / float(params["V4"])
    w_inf = 0.5 * (1.0 + np.tanh(arg_w))
    tau_w = 1.0 / np.cosh(0.5 * arg_w)
    return m_inf, w_inf, tau_w


def morris_lecar_steady_state(
    v: float = -60.0,
    params: dict[str, Any] = ML_TYPE_I_PARAMS,
) -> np.ndarray:
    """Return initial state [V, w_inf(V)] at voltage `v`."""
    _, w_inf, _ = ml_gating(v, params)
    return np.array([float(v), float(w_inf)], dtype=float)


def morris_lecar_currents(
    state: np.ndarray,
    params: dict[str, Any] = ML_TYPE_I_PARAMS,
) -> tuple[float, float, float]:
    """Compute Morris-Lecar ionic currents (I_Ca, I_K, I_L) in uA/cm^2."""
    v, w = float(state[0]), float(state[1])
    m_inf, _, _ = ml_gating(v, params)
    i_ca = float(params["g_Ca"]) * float(m_inf) * (v - float(params["V_Ca"]))
    i_k = float(params["g_K"]) * w * (v - float(params["V_K"]))
    i_l = float(params["g_L"]) * (v - float(params["V_L"]))
    return i_ca, i_k, i_l


def morris_lecar_rhs(
    t: float,
    state: np.ndarray,
    i_ext: float | CurrentFn = 0.0,
    params: dict[str, Any] = ML_TYPE_I_PARAMS,
) -> np.ndarray:
    """Right-hand side d/dt [V, w] for the 2-variable Morris-Lecar model."""
    v, w = float(state[0]), float(state[1])
    if not np.isfinite(v) or abs(v) > 500.0:
        return np.array([np.nan, np.nan], dtype=float)

    i_ca, i_k, i_l = morris_lecar_currents(state, params)
    i_in = _resolve_i_ext(i_ext, t)
    dv = (i_in - i_ca - i_k - i_l) / float(params["C_m"])

    _, w_inf, tau_w = ml_gating(v, params)
    dw = float(params["phi"]) * (float(w_inf) - w) / float(tau_w)
    return np.array([dv, dw], dtype=float)
