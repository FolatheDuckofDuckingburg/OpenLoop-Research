# Scientific Methodology & Reproducibility Standards

This document defines the mandatory scientific, numerical, and reporting standards for all code, notes, and figures produced in `openloop`.

## 1. Epistemic Separation

Every claim, parameter, equation, and result recorded in code comments, docstrings, or research notes (`notes/`) must be explicitly categorized so verified facts are never conflated with hypotheses or guesses:

- **`[LITERATURE]`**: Parameter sets, model equations, or empirical findings taken from published sources. Must include full source attribution (authors, year, and verified equation/table reference) and explicit physical units. Until checked against the primary source, mark as `[VERIFY: <source/value to check>]`.
- **`[DERIVATION]`**: Mathematical steps derived analytically from stated equations (e.g., nullclines, Jacobian eigenvalues, nondimensionalizations). State all assumptions and approximations explicitly.
- **`[NUMERICAL]`**: Outputs actually produced by committed code in this repository. Must be traceable to a script/commit, solver configuration, step size (`dt`) or tolerances (`rtol`, `atol`), and random seed. Never transcribe or extrapolate unprinted numbers.
- **`[HYPOTHESIS]`**: Falsifiable predictions stated *before* running a simulation or parameter sweep.
- **`[SPECULATION]`**: Exploratory interpretations, analogies, or unverified ideas. Must be clearly labeled as non-factual until tested or derived.

**Zero-fabrication rule:** Never invent citations, DOIs, parameter values, empirical benchmarks, or runtime metrics. Use explicit `[VERIFY]` or `[PENDING]` placeholders wherever values remain to be checked or computed.

## 2. Reproducibility & Numerical Hygiene

- **Deterministic randomness:** Any stochastic input, randomized initial condition, or Monte Carlo sweep must accept an explicit integer seed (using `numpy.random.Generator` / `np.random.default_rng(seed)`), log the seed in output metadata, and use fixed seeds in tests.
- **Explicit parameter provenance:** Store model parameter sets in structured dictionaries or dataclasses with clear labels distinguishing canonical `[LITERATURE]` sets from `[EXPLORATORY]` parameter regimes.
- **Integrator verification:** Fixed-step solvers (e.g., Forward Euler, RK4) must be cross-checked against a higher-accuracy or stiff-aware reference solver (e.g., `scipy.integrate.solve_ivp` with `BDF` or `Radau`) across multiple step sizes `dt`. Document stability limits, blow-ups, and phase/timing drift rather than hiding them.
- **Units & conventions:** Document units (`mV`, `ms`, `uA/cm^2`, `mS/cm^2`, `uF/cm^2`, or dimensionless) at every model definition and equation boundary.
- **Automated checks:** Core dynamical invariants (e.g., resting-state stability under zero drive, convergence under step-size refinement, qualitative regime distinctions) must have automated `pytest` tests in `tests/`.

## 3. Negative Results, Null Findings, and Novelty Discipline

- **Log negative and inconclusive results:** Failed hypotheses, parameter regimes that exhibit numerical instability, regimes where open-loop forcing fails to synchronize or suppress spiking, and ambiguous outcomes must be documented in `notes/` with the same rigor as positive results.
- **No unverified novelty claims:** Standard conductance-based models, bifurcation regimes, and numerical integration phenomena are well-studied in computational neuroscience. Do not claim scientific novelty unless a systematic literature check supports it; frame reproduction and numerical comparison work accurately as verification, benchmarking, or pedagogical/engineering baselines.
- **Environment & runtime transparency:** Record actual execution constraints, blocked dependencies, or hardware/OS caveats encountered during reproduction.
