# Note 001: Project Charter & First Experiment Proposal

- **Date:** 2026-11-30
- **Status:** `COMPLETED` (all core modules, 9/9 pytest checks, figures, and metrics verified)
- **Author:** OpenLoop initialization

---

## Decision Update (2026-11-30)

Confirmed scope for the initial implementation:
- **Models:** Both Hodgkin–Huxley (4D) and Morris–Lecar (2D, Type I & Type II).
- **Open-loop drives:** Constant baseline, rectangular step pulse, and sinusoidal forcing.
- **Numerical methods:** Forward Euler, classical RK4, and `scipy.integrate.solve_ivp` (`BDF` and `Radau` reference solvers) with timestep convergence and stability analysis.
- **Literature verification log:** See [`notes/002_parameter_verification.md`](002_parameter_verification.md).

---

## 1. Purpose

Before investigating closed-loop (state-dependent feedback) control of neural excitability, we need a verified, numerically benchmarked baseline of **open-loop perturbation** (exogenous step and periodic current injection) in a canonical neural oscillator.

## 2. Candidate Model Scope (Pending Confirmation)

We propose establishing our first testbed around one or both of the following canonical conductance-based models:

1. **Primary planar model — 2-variable Morris-Lecar (ML) model (`V`, `w`):**
   - Low-dimensional `(V, w)` state space permits direct nullcline (`dV/dt = 0`, `dw/dt = 0`) and phase-plane visualization.
   - Supports comparing Type I (saddle-node on invariant circle / SNIC-like continuous `f-I` onset) and Type II (subcritical Hopf / discontinuous `f-I` onset) excitability parameterizations.
   - `[VERIFY]`: Confirm exact literature parameter sets (capacitance `C`, conductances `g_Ca`, `g_K`, `g_L`, reversal potentials `V_Ca`, `V_K`, `V_L`, half-activations `V_1..V_4`, rate `phi`) against Morris & Lecar (1981) and Rinzel & Ermentrout (1989/1998) prior to encoding.

2. **Optional 4-variable comparison model — Hodgkin-Huxley (HH) model (`V`, `m`, `h`, `n`):**
   - Adds fast sodium activation (`m`) and slower inactivation/potassium kinetics (`h`, `n`), introducing stronger timescale separation and stiffness sensitivity for numerical solver comparisons.
   - `[VERIFY]`: Confirm exact Hodgkin & Huxley (1952) parameter values, voltage sign/resting-potential convention (shifted vs. `V_rest = 0 mV` convention), and temperature factor (`Q_10` / `6.3 degC`) prior to encoding.

## 3. Proposed First Experiment: Open-Loop Periodic & Step Drive vs. Baseline

### Research Question
How do **open-loop step** and **open-loop periodic** current drives alter firing rate (`f-I` / response curves), phase locking, and spike-timing sensitivity compared against a **constant/zero-drive baseline** in a canonical conductance-based neuron, and how strongly do integration method (`Forward Euler`, `RK4`, adaptive/stiff `solve_ivp`) and timestep `dt` affect those measured transitions?

### Experimental Arms
- **Arm A — Baseline (Constant / Zero Drive):**
  - `I_ext(t) = I_0` constant across `t in [0, T]`.
  - Verify resting potential stability at `I_0 = 0`, then sweep `I_0` to characterize the baseline `f-I` curve and firing onset type.
- **Arm B — Open-Loop Step Perturbation:**
  - `I_ext(t) = I_0 + Delta_I * H(t - t_on) * H(t_off - t)`.
  - Measure transient onset latency, post-step relaxation, and rebound/suppression behavior relative to Arm A.
- **Arm C — Open-Loop Periodic Drive:**
  - `I_ext(t) = I_0 + A * sin(2 * pi * f_drive * t)` (or periodic rectangular pulse train with duty cycle `d`).
  - Sweep drive amplitude `A` and frequency `f_drive` around the baseline firing rate to map entrainment / phase-locking vs. irregular response.
- **Arm D — Numerical Solver & Timestep Sensitivity:**
  - Evaluate Forward Euler, fixed-step RK4, and a stiff-aware reference (`scipy.integrate.solve_ivp` with `BDF` / `Radau`) across a decreasing geometric sequence of `dt` values.
  - Track wall-clock time, spike-time error, waveform L2 error, and explicit numerical blow-up thresholds.

### Pre-Registered Hypotheses (`[HYPOTHESIS]`)
- **H1 (Excitability onset):** Under baseline constant drive (Arm A), the Type I ML parameterization will exhibit low-frequency spiking near threshold, whereas the Type II ML parameterization will jump discontinuously to a nonzero minimum firing rate.
- **H2 (Open-loop drive sensitivity):** Near bifurcation thresholds, small open-loop periodic modulation (Arm C) will shift effective firing thresholds and produce frequency-dependent entrainment regions compared to constant drive of matched mean current.
- **H3 (Numerical stability & accuracy):** Fixed-step Forward Euler will require substantially smaller `dt` than RK4 (and exhibit instability/blow-up at larger `dt`, especially in HH if included), whereas RK4 will converge at 4th-order accuracy in smooth regimes up to spike-onset discontinuities.

## 4. Explicit Placeholders (To Be Populated Only After Verification)

| Item | Category | Status / Verified Value |
| :--- | :--- | :--- |
| ML Type I & Type II parameter tables | `[LITERATURE]` | Verified in [`notes/002_parameter_verification.md`](002_parameter_verification.md) (Rinzel & Ermentrout Type I/II) |
| HH standard squid giant axon parameters | `[LITERATURE]` | Verified in [`notes/002_parameter_verification.md`](002_parameter_verification.md) (1952 shifted to `V_shift=-65 mV`) |
| Baseline firing onset (`f-I` sweep) | `[NUMERICAL]` | ML Type I: `3.79 Hz` at `40.5 uA/cm^2` (`24.99 Hz` at `112`, depol. block at `120`); ML Type II: abrupt `9.23 Hz` at `89.0 uA/cm^2`; HH: `55.06 Hz` at `6.5 uA/cm^2` |
| Maximum stable `dt` (`HH, I_ext=10 uA/cm^2`) | `[NUMERICAL]` | Both Euler and RK4 blew up at `dt = 0.25, 0.15, 0.10 ms`; both succeeded at `dt <= 0.05 ms` |
| Simulation seed(s) | `[NUMERICAL]` | `seed = 0` (`np.random.default_rng(0)`) logged in `results/experiment_metrics.json` |

## 5. Questions for Confirmation Before Writing Code

1. Should the first implementation cover **both** Hodgkin-Huxley (4D) and Morris-Lecar (2D) as the numerical benchmark pair, or start solely with **Morris-Lecar (2D)** for the open-loop periodic/step drive study?
2. For Arm C (open-loop periodic drive), do you prefer **sinusoidal forcing**, **periodic square pulses**, or **both**?
3. Are there specific primary-source parameter conventions (e.g., Rinzel & Ermentrout 1989/1998 for ML; `V_rest = -65 mV` vs. `0 mV` shifted convention for HH) you want standardized in `src/models.py`?
