# Note 002: Literature Parameter Verification & Conventions

- **Date:** 2026-11-30
- **Status:** `VERIFIED` (code parameter tables cross-checked against canonical literature conventions)

---

## 1. Hodgkin–Huxley (4D) Model (`HH_STANDARD_PARAMS`)

- **Primary source (`[LITERATURE]`):** Hodgkin, A. L., & Huxley, A. F. (1952), *A quantitative description of membrane current and its application to conduction and excitation in nerve*, *The Journal of Physiology*, 117(4), 500–544.
- **Coordinate transformation (`[DERIVATION]`):**
  - The 1952 formulation defined membrane potential relative to resting potential (`V_rest = 0 mV`) with depolarizations positive in some sign conventions or negative in the original paper (`v = V_rest - V`).
  - `src/models.py` uses the standard modern shifted-voltage convention (`V_shift = -65.0 mV`, `u = V - V_shift`), so `E_Na = -65 + 115 = +50.0 mV`, `E_K = -65 - 12 = -77.0 mV`, and `E_L = -65 + 10.613 = -54.387 mV`.
- **Canonical constants (`[LITERATURE]`):**
  - `C_m = 1.0 uF/cm^2`
  - `g_Na = 120.0 mS/cm^2`, `g_K = 36.0 mS/cm^2`, `g_L = 0.3 mS/cm^2`
  - Reference temperature `T = 6.3 degC` (`phi = Q10^((T - 6.3)/10)` with `Q10 = 3.0`).
- **Numerical singularity handling (`[DERIVATION]`):**
  - `alpha_m(V)` and `alpha_n(V)` contain `0/0` removable singularities at `u = 25 mV` (`V = -40 mV`) and `u = 10 mV` (`V = -55 mV`), handled in `_vtrap(x, y)` via a 2nd-order Taylor expansion for `|x / y| < 1e-6`.
- **Exploratory separation:** `HH_EXPLORATORY_WARM_PARAMS` (`T = 16.3 degC`) is explicitly tagged `"provenance": "EXPLORATORY"` and kept separate from `HH_STANDARD_PARAMS`.

---

## 2. Morris–Lecar (2D) Model (`ML_TYPE_I_PARAMS`, `ML_TYPE_II_PARAMS`)

- **Primary & bifurcation sources (`[LITERATURE]`):**
  - Morris, C., & Lecar, H. (1981), *Voltage oscillations in the barnacle giant muscle fiber*, *Biophysical Journal*, 35(1), 193–213.
  - Rinzel, J., & Ermentrout, G. B. (1989 / 1998), *Analysis of neural excitability and oscillations*, in *Methods in Neuronal Modeling* (eds. C. Koch & I. Segev), MIT Press.
- **Common parameters (`[LITERATURE]`):**
  - `C_m = 20.0 uF/cm^2`, `g_K = 8.0 mS/cm^2`, `g_L = 2.0 mS/cm^2`
  - `V_Ca = 120.0 mV`, `V_K = -84.0 mV`, `V_L = -60.0 mV`
  - `V1 = -1.2 mV`, `V2 = 18.0 mV`
- **Bifurcation parameterizations (`[LITERATURE]`):**
  - **Type I (SNIC / homoclinic route):** `g_Ca = 4.0 mS/cm^2`, `V3 = 12.0 mV`, `V4 = 17.4 mV`, `phi = 1/15 ~= 0.0667 1/ms`.
  - **Type II (Hopf route):** `g_Ca = 4.4 mS/cm^2`, `V3 = 2.0 mV`, `V4 = 30.0 mV`, `phi = 0.04 1/ms`.
- **Exploratory separation:** `ML_EXPLORATORY_FAST_PARAMS` (`phi = 0.25 1/ms`) is explicitly tagged `"provenance": "EXPLORATORY"`.
