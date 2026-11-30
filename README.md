# OpenLoop

A reproducible computational neuroscience repository focused on dynamical systems analysis, conductance-based and reduced spiking neuron/circuit models, and controlled comparisons between **open-loop** (exogenous, pre-scheduled) and **feedback** (state-dependent, closed-loop) perturbation experiments.

> **Repository status:** Core models (`src/models.py`), solvers (`src/solvers.py`), dynamical analysis (`src/analysis.py`), plotting (`src/plotting.py`), verification tests (`tests/test_dynamics.py`), and experiment runners (`run_experiments.py`) are implemented.

## Research Focus

- **Dynamical systems & excitability:** Phase-plane geometry, bifurcations (e.g., saddle-node on invariant circle vs. subcritical Hopf excitability regimes), and timescale separation in single-neuron and small-circuit models.
- **Numerical integrity:** Explicit benchmarking of fixed-step integrators (e.g., Forward Euler, RK4) against adaptive/stiff-aware reference solvers (`scipy.integrate.solve_ivp`), documenting step-size sensitivity, stiffness regimes, and integration artifacts.
- **Open-loop vs. feedback perturbations:** Establishing rigorous open-loop drive baselines (step, pulse-train, and periodic forcing) before introducing closed-loop state-dependent control policies.

## Repository Structure

```text
openloop/
├── README.md                   # Project scope and reproduction instructions
├── METHODOLOGY.md              # Epistemic, reproducibility, and reporting standards
├── pyproject.toml              # Package metadata and dependencies
├── .gitignore                  # VCS exclusions
├── notes/
│   └── 001_project_charter.md  # Initial research log and first experiment proposal
├── src/                        # Core models, numerical solvers, and analysis utilities
├── tests/                      # Automated pytest verification suite
├── experiments/                # Reproducible experiment runner scripts
└── results/                    # Generated figures and numerical summaries (gitignored outputs)
```

## Reproducing Results

Once simulation modules and experiment scripts are implemented:

1. **Create and activate a virtual environment** (Python >= 3.11):

   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```

2. **Install the package and test dependencies:**

   ```bash
   pip install -e ".[dev]"
   ```

3. **Run the verification test suite:**

   ```bash
   pytest
   ```

4. **Run the full experiment suite:**

   ```bash
   python run_experiments.py
   # or via the numbered experiment wrapper:
   python experiments/01_hh_ml_openloop_benchmark.py
   ```

   All experiment scripts log random seeds, solver settings, and package versions, and write figures (`results/fi_and_timestep_convergence.png`, `results/ml_phase_plane.png`) and metrics (`results/experiment_metrics.json`) to `results/`.

   > **Plotting environment note:** `src/plotting.py` renders figures via Pillow (`PIL`) with 2x Lanczos supersampling because `matplotlib` failed to import on this Windows host (`ft2font` DLL blocked by Application Control policy).

## Scientific Standards

All work in this repository follows [`METHODOLOGY.md`](METHODOLOGY.md). Literature values, analytical derivations, numerical outputs, hypotheses, and speculation are kept strictly separated, and unverified numbers or citations are marked explicitly as placeholders until checked.
