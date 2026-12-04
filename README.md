# Complex Interferometry Studio (`complex-interf`)

A modular, vectorized Python toolkit and interactive Streamlit application for **complex interferometry of magnetized laser-produced plasmas** and **axisymmetric neutral gas-jet diagnostics**, implementing the physical methodology and accuracy analysis of:

> **Iu. Kochetkov**, T. Pisarczyk, M. Kalal, T. Chodukowski, A. Zaraś-Szydłowska, Z. Rusiniak, R. Dudzak, J. Dostal, M. Krupka, L. Juha, and Ph. Korneev, **"Complex interferometry of magnetized plasma: Accuracy and limitations"**, [*Physics of Plasmas* **28**, 102110 (2021)](https://pubs.aip.org/aip/pop/article/28/10/102110/107633/Complex-interferometry-of-magnetized-plasma).

---

## Table of Contents

1. [Physical Model & Mathematical Formulation](#1-physical-model--mathematical-formulation)
   - [1.1 Interferometric Phase Shift & Electron Density](#11-interferometric-phase-shift--electron-density)
   - [1.2 Neutral Gas-Jet Diagnostics (Gladstone–Dale)](#12-neutral-gas-jet-diagnostics-gladstonedale)
   - [1.3 Linear Density & Particle Counts (Optional TCC Reference)](#13-linear-density--particle-counts-optional-tcc-reference)
   - [1.4 Faraday Rotation in an Axisymmetric Toroidal Magnetic Field](#14-faraday-rotation-in-an-axisymmetric-toroidal-magnetic-field)
   - [1.5 2D FFT Extraction of Faraday Rotation & Malus Law Inversion](#15-2d-fft-extraction-of-faraday-rotation--malus-law-inversion)
   - [1.6 On-Axis Offset Correction & Radial Normalization](#16-on-axis-offset-correction--radial-normalization)
   - [1.7 Axisymmetric Inverse Abel Transform & Automatic Subpixel Alignment](#17-axisymmetric-inverse-abel-transform--automatic-subpixel-alignment)
   - [1.8 Azimuthal Magnetic Field Reconstruction](#18-azimuthal-magnetic-field-reconstruction)
   - [1.9 Current Densities, Integral Currents, Relativistic Limit & Magnetic Energy](#19-current-densities-integral-currents-relativistic-limit--magnetic-energy)
   - [1.10 Physical Constants & Accuracy Benchmarks](#110-physical-constants--accuracy-benchmarks)
2. [Architecture & Code Overview](#2-architecture--code-overview)
3. [Diagnostic Modes & Input/Output Contracts](#3-diagnostic-modes--inputoutput-contracts)
   - [3.1 Spatial Calibration, Padding vs. Resizing & Mismatched Input Sizes](#31-spatial-calibration-padding-vs-resizing--mismatched-input-sizes)
4. [Quick Start (Installation, GUI, CLI & Tests)](#4-quick-start-installation-gui-cli--tests)
5. [Copyright, Citation & License](#5-copyright-citation--license)

---

## 1. Physical Model & Mathematical Formulation

Complex interferometry simultaneously extracts the **electron density distribution** $`n_e(r, z)`$ and the **spontaneous azimuthal (toroidal) magnetic field** $`B_\varphi(r, z)`$ in an axisymmetric plasma plume from a single polaro-interferometric channel. A linearly polarized optical probe beam of wavelength $`\lambda`$ traverses the plasma transversely to the symmetry axis $`z`$ (along the chord direction $`l`$ at impact parameter $`y`$) and passes through a slightly decrossed analyzer (angle $`\varphi_0`$) before forming an interferogram with a reference beam.

The plasma modifies the probe beam in two measurable ways:
1. **Optical phase shift** $`\delta(y, z)`$ (fringe shift $`\Delta\Phi / 2\pi`$), determined by the free-electron refractive index — extracted beforehand via phase unwrapping (e.g. IDEA).
2. **Fringe-envelope amplitude modulation** $`\gamma(y, z)`$, caused by **Faraday rotation** $`\varphi(y, z)`$ of the probe polarization plane transmitted through the analyzer — extracted directly by 2D Fourier low-pass filtering of the shot and reference interferograms.

All physical formulas in `complex-interf` are strictly parameterized by the probe laser wavelength $`\lambda`$ (no hardcoded wavelength) and use exact CODATA constants.

---

### 1.1 Interferometric Phase Shift & Electron Density

In a non-relativistic underdense plasma ($`n_e \ll n_c = \pi m_e c^2 / (e^2 \lambda^2)`$), the refractive index is $`n \approx 1 - n_e / (2 n_c)`$. The line-integrated phase shift measured in interference fringes ($`\delta = \Delta\Phi / 2\pi`$) along a chord at impact parameter $`y`$ is:

$$
\delta(y, z) = \frac{r_e}{2\pi}\,\lambda \int_{-L}^{L} n_e(r, z)\,dl = 2\,\frac{r_e}{2\pi}\,\lambda \int_{y}^{R} \frac{n_e(r, z)\,r\,dr}{\sqrt{r^2 - y^2}}
$$

where $`r_e = e^2 / (m_e c^2) \approx 2.81794 \times 10^{-13}\,\text{cm}`$ is the classical electron radius, $`K_\delta = r_e / (2\pi) \approx 4.48489 \times 10^{-14}\,\text{cm}`$, and $`L = \sqrt{R^2 - y^2}`$.

Inverting the axisymmetric Abel transform $`\mathcal{A}[\cdot]`$ yields the local electron number density:

$$
n_e(r, z)\,[\text{cm}^{-3}] = \frac{1}{K_\delta\,\lambda\,[\text{cm}]}\,\mathcal{A}^{-1}[\delta](r, z)
$$

---

### 1.2 Neutral Gas-Jet Diagnostics (Gladstone–Dale)

For an axisymmetric neutral gas jet (`mode: gas_jet`), the refractive index perturbation is proportional to the neutral number density $`n_{\text{gas}}`$ via the species-specific **Gladstone–Dale constant** $`K_{\text{GD}}`$ ($`\text{cm}^3`$):

$$
\Delta n(r, z) = K_{\text{GD}}\,n_{\text{gas}}(r, z), \qquad \delta(y, z) = \frac{K_{\text{GD}}}{\lambda} \int_{-L}^{L} n_{\text{gas}}(r, z)\,dl
$$

Inverting the Abel transform gives:

$$
n_{\text{gas}}(r, z)\,[\text{cm}^{-3}] = \frac{\lambda\,[\text{cm}]}{K_{\text{GD}}\,[\text{cm}^3]}\,\mathcal{A}^{-1}[\delta](r, z)
$$

In `gas_jet` mode, $`K_{\text{GD}} > 0`$ is strictly validated at startup (for example, $`K_{\text{GD}} \approx 1.0667 \times 10^{-23}\,\text{cm}^3`$ for Ar / N₂ gas targets), and all Faraday/magnetic stages are disabled.

---

### 1.3 Linear Density & Particle Counts (Optional TCC Reference)

From the reconstructed 2D electron density $`n_e(r, z)`$, the pipeline computes the **linear (cross-section integrated) electron density** and **total electron number**:

$$
N_e(z)\,[\text{cm}^{-1}] = \int_0^R 2\pi r\,n_e(r, z)\,dr, \qquad N_{\text{tot}} = \int_{z_{\min}}^{z_{\max}} N_e(z)\,dz
$$

When an experiment specifies a **Target Chamber Center** coordinate (`tcc_z_px`, setting $`z = 0`$ at the target plane, e.g. VEGA shots), $`N_{\text{tot}}`$ is additionally split into electrons before ($`z < 0`$) and after ($`z \ge 0`$) TCC. When `tcc_z_px` is unset, the TCC split is omitted.

---

### 1.4 Faraday Rotation in an Axisymmetric Toroidal Magnetic Field

For a purely azimuthal magnetic field $`\mathbf{B} = B_\varphi(r, z)\,\hat{\mathbf{e}}_\varphi`$, the component parallel to the probe wavevector $`\mathbf{k}`$ along a chord at impact parameter $`y`$ is $`B_\parallel = B_\varphi(r, z)\,(y / r)`$. Integrating the Faraday rotation along both halves of the chord gives:

$$
\varphi(y, z)\,[\text{rad}] = \frac{e^3}{2\pi m_e^2 c^4}\,\lambda^2 \int_{-L}^{L} n_e(r, z)\,B_\parallel\,dl = \underbrace{2\,\frac{e^3}{2\pi m_e^2 c^4}}_{C_F^{\text{chord}}}\,\lambda^2\,y \int_{y}^{R} \frac{n_e(r, z)\,B_\varphi(r, z)}{\sqrt{r^2 - y^2}}\,dr
$$

Key physical properties:
- **Exact antisymmetry:** $`\varphi(-y, z) = -\varphi(y, z)`$ and $`\varphi(0, z) = 0`$ on the symmetry axis because $`B_\parallel`$ changes sign across the axis and is perpendicular to $`\mathbf{k}`$ at $`y = 0`$.
- **Exact CODATA coupling:** The ratio of the Faraday and phase coefficients satisfies $`C_F^{\text{chord}} = 2\,K_\delta / (m_e c^2 / e) \approx 5.26239 \times 10^{-17}\,\text{rad}\cdot\text{G}^{-1}\cdot\text{cm}^{-1}`$, with $`m_e c^2 / e \approx 1704.509\,\text{G}\cdot\text{cm}`$.
- Dividing by $`|y| / R`$ reduces the Faraday integral directly to a standard scalar Abel transform:

$$
\frac{\varphi(y, z)}{y / R} = \frac{C_F^{\text{chord}}}{2}\,\lambda^2 R\;\mathcal{A}\!\left[\frac{n_e(r, z)\,B_\varphi(r, z)}{r}\right]\!(y, z)
$$

---

### 1.5 2D FFT Extraction of Faraday Rotation & Malus Law Inversion

The recorded polaro-interferogram intensity is:

$$
I(y, z) = A_p^2(y, z) + A_r^2 + 2 A_p(y, z) A_r \cos\!\bigl(2\pi(\nu_y y + \nu_z z) - 2\pi\delta(y, z)\bigr)
$$

where the probe amplitude $`A_p`$ is modulated by Malus's law according to the Faraday rotation $`\varphi(y, z)`$ relative to the initial analyzer angle $`\varphi_0`$, while the carrier fringes occupy sidebands at $`\pm(\nu_y, \nu_z)`$ in 2D Fourier space.

Extraction proceeds in four steps:
1. **Background brightness normalization:** The shot frame is scaled by the mean intensity ratio in a plasma-free ROI to compensate shot-to-shot probe energy fluctuations.
2. **Hermitian-symmetric 2D FFT low-pass filtering:** Both `shot` and `ref` images are padded (`mirror` or `zero`) and multiplied in Fourier space by an odd-sized $`(2 w_y + 1)\times(2 w_z + 1)`$ low-pass window strictly symmetric around DC (`tukey`, `hann`, `gaussian`, or `rect`). Apodized windows (`tukey` by default) strongly suppress Gibbs ringing at image edges while keeping the inverse transform purely real.
3. **Amplitude modulation ratio** $`\gamma`$: For balanced interferometer arms ($`A_{p0} = A_r`$), separating the DC component gives $`I_{\text{low}} / I_{\text{ref,low}} = (\gamma^2 + 1)/2`$, hence:

$$
\gamma(y, z) = \sqrt{\max\!\left(2\frac{I_{\text{low}}(y, z)}{I_{\text{ref,low}}(y, z)} - 1,\;0\right)}
$$

   Pixels where $`2 I_{\text{low}} / I_{\text{ref,low}} - 1 < 0`$ (exceeding Malus extinction $`|\varphi| \ge |\varphi_0|`$ or strong plasma absorption/refraction) are clamped to $`\gamma = 0`$ (the extinction boundary) rather than jumping discontinuously to $`\gamma = 1`$ ($`\varphi = 0`$), and the GUI reports a warning whenever > 0.1% of pixels are clipped.
4. **Malus law inversion:** Three standard analyzer conventions are supported:
   - `crossed_plus`: $`\varphi = \arccos\!\bigl(\gamma \cos(\tfrac{\pi}{2} + \varphi_0)\bigr) - (\tfrac{\pi}{2} + \varphi_0)`$
   - `crossed_minus`: $`\varphi = -\arccos\!\bigl(\gamma \cos(-\tfrac{\pi}{2} - \varphi_0)\bigr) + (\tfrac{\pi}{2} + \varphi_0)`$
   - `parallel`: $`\varphi = \arcsin(\gamma \sin\varphi_0) - \varphi_0`$

---

### 1.6 On-Axis Offset Correction & Radial Normalization

Because reconstruction divides $`\varphi(y, z)`$ by $`|y| / R`$, any residual DC or FFT-ringing offset $`\varphi(0, z) \ne 0`$ near the symmetry axis diverges as $`1 / |y|`$ and contaminates $`B_\varphi`$ near $`r = 0`$.

The pipeline distinguishes two input geometries:
- **Antisymmetric inputs** (`antisymmetric_input=True`, automatic for FFT-extracted interferograms): On an even grid of height $`N`$, the virtual symmetry axis $`y = 0`$ lies at $`(N - 1)/2`$ halfway between rows $`N/2 - 1`$ ($`y = -0.5\,\text{px}`$) and $`N/2`$ ($`y = +0.5\,\text{px}`$). The continuous on-axis offset is the midpoint $`C(z) = \frac{1}{2}\bigl(\varphi[N/2-1, z] + \varphi[N/2, z]\bigr)`$. Subtracting $`C(z)\,w(d)`$ with $`w(0) = 1`$ forces $`\varphi(y = 0, z) = 0`$ **exactly** while preserving the smooth physical linear crossing $`\pm\varepsilon`$ at $`y = \pm 0.5\,\text{px}`$, and flips the upper half sign when `part="up"` or `"both"`.
- **Pre-mirrored symmetric inputs** (`antisymmetric_input=False`, e.g. pre-symmetrized angle files): Both halves share the same sign, so each half's innermost pixel is zeroed directly.

Six offset-removal profiles $`w(d)`$ (where $`d = 0`$ at the innermost pixel pair) are implemented:

| Method | Profile / Behavior | Typical Use |
| :--- | :--- | :--- |
| `exponential` | $`w(d) = \exp\!\bigl(-k\,d / (N/2 - 0.5)\bigr)`$ | Default (recommended in *Phys. Plasmas* **28**, 102110); localized decay near axis |
| `uniform` | $`w(d) = 1`$ everywhere | Global constant baseline/analyzer-zero offset |
| `gauss` | $`w(d) = \exp\!\bigl(-d^2 / (2\sigma^2)\bigr)`$ | Smooth Gaussian localization near $`y = 0`$ |
| `smooth_rectangle` | Gaussian-smoothed boxcar of half-width $`a`$ | Flat removal in central band $`\pm a`$ |
| `line_zero` | Linear ramp through 0 at $`y = 0`$ inside $`\pm a`$ | Strong localized on-axis corruption |
| `phase_power` | $`w(y, z) = \bigl(\bar{n}_e(y,z) / \bar{n}_e(0,z)\bigr)^{16}`$ | Density-weighted on-axis subtraction |
| `none` | No subtraction | Exact noise-free synthetic tests |

Each column is normalized as $`S_\varphi(y, z) = \varphi_{\text{corr}}(y, z) / (|y| / R(z))`$ using either the frame radius (`ignore_border=True`) or the per-column plasma contour radius (`ignore_border=False`), and the exact same $`R(z)`$ array is passed to Step 5 so $`R(z)`$ cancels identically.

---

### 1.7 Axisymmetric Inverse Abel Transform & Automatic Subpixel Alignment

Four inverse Abel schemes are implemented in fully vectorized matrix form (`scipy.linalg.solve_triangular` with LRU-cached radial operators):

1. **`step`** *(Bokasten piecewise-constant)*: Piecewise-constant annular shells; fast and numerically robust against noise.
2. **`linear_mod`** *(modified piecewise-linear)*: Piecewise-linear radial shells with exact logarithmic chord weights; highest accuracy on smooth profiles.
3. **`gegenbauer`**: Projection onto even Gegenbauer polynomials $`C_{2j}^{(3/2)}(x)`$; inherently smooths high-frequency noise.
4. **`gradient`**: Direct integration of the classical formula $`f(r) = -\frac{1}{\pi}\int_r^R \frac{S'(y)\,dy}{\sqrt{y^2 - r^2}}`$ using exact analytical $`\mathrm{arccosh}`$ shell integrals.

**Automatic subpixel grid alignment (`auto_subpixel=True`):**
Even-sized arrays symmetrized around $`(N-1)/2`$ have nodes at half-integer radii $`r_k = (k + 0.5)\Delta r`$, whereas `step` and `linear_mod` expect integer impact-parameter nodes $`y_i = i\,\Delta r`$ (`step` outputs at shell midpoints $`k + 0.5`$; `linear_mod` outputs at integer nodes $`k`$). `abel_invert_2d` automatically detects half-pixel symmetry by comparing $`\|S[N/2-1] - S[N/2]\|`$ against $`\|S[N/2-1] - S[N/2+1]\|`$, shifts inputs by $`+0.5\,\text{px}`$ onto integer nodes (and resamples `linear_mod` output back by $`-0.5\,\text{px}`$ onto $`r_k = (k + 0.5)\Delta r`$), eliminating the ~5–10% on-axis discretization bias without requiring any manual checkbox.

---

### 1.8 Azimuthal Magnetic Field Reconstruction

Applying the scalar inverse Abel transform to $`S_\varphi(y, z) = \varphi_{\text{corr}}(y, z) / (|y| / R(z))`$ and dividing by the reconstructed electron density yields the toroidal magnetic field in megagauss:

$$
B_\varphi(r, z)\,[\text{MG}] = \left(\frac{m_e c^2 / e}{\lambda\,[\text{cm}]}\times 10^{-6}\right)\,\frac{\mathcal{A}^{-1}[S_\varphi](r, z) / (K_\delta \lambda)}{n_e(r, z)}\,\frac{|r|}{R(z)}
$$

Because $`B_\varphi \propto \varphi / n_e`$ diverges in low-density outer regions where $`n_e \to 0`$, $`B_\varphi`$ is masked to the plasma region $`n_e(r, z) > n_{\text{thresh}}`$ (typically $`10^{18}\,\text{cm}^{-3}`$).

---

### 1.9 Current Densities, Integral Currents, Relativistic Limit & Magnetic Energy

From Ampère's law $`\nabla \times \mathbf{B} = \mu_0 \mathbf{j}`$ in cylindrical symmetry ($`\partial / \partial\varphi = 0`$, $`\mathbf{B} = B_\varphi \hat{\mathbf{e}}_\varphi`$):

$$
j_z(r, z) = \frac{1}{\mu_0 r}\frac{\partial (r B_\varphi)}{\partial r}, \qquad j_r(r, z) = -\frac{1}{\mu_0}\frac{\partial B_\varphi}{\partial z}
$$

**Numerical discretization & boundary treatment:**
- Inside the valid $`B_\varphi`$ domain ($`n_e > n_{\text{thresh}, B}`$), derivatives use **2nd-order central differences** directly on the conservative flux $`r B_\varphi`$ and on $`B_\varphi(z)`$.
- At the innermost radial node $`r_0 = 0.5\Delta r`$, exact cylindrical symmetry ($`r B_\varphi = 0`$ at $`r = 0`$) gives $`j_z(r_0) = (B_1 + B_0)/(\mu_0 \Delta r)`$, which is exact to machine precision for uniform axial current density.
- At pixels adjacent to the outer mask edge, **interior one-sided differences** are used so the mask drop $`B_\varphi \to 0`$ never creates a spurious return-current sheet; thus the true **net axial current** $`I_{\text{net}}(z) = I_{\text{dir}}(z) + I_{\text{ret}}(z) = (2\pi/\mu_0) R B_\varphi(R)`$ is preserved.
- **Sign conventions:** Optional `negate_b_for_currents` ($`\nabla \times (-B_\varphi)`$) handles analyzer/half-plane sign conventions, and `electron_direction` plots $`-\mathbf{j}`$ (actual electron flow velocity direction).
- **Separate current density mask threshold (`mask_density_threshold_cm3`):** Allows applying a stricter density cutoff for currents (e.g. $`n_e > 2\times 10^{18}\,\text{cm}^{-3}`$) than for $`B_\varphi`$ ($`n_e > 1\times 10^{18}\,\text{cm}^{-3}`$) to suppress outer-rim noise in integral currents.
- **Relativistic physical current cap (`apply_nec_limit=True`):** Pixels where $`|j_z|`$ or $`|j_r|`$ exceeds the physical upper bound $`j_{\max} = e n_e c`$ (all local electrons moving at the speed of light $`c`$; $`\approx 4.803 \times 10^{13}\,\text{A/m}^2`$ at $`n_e = 10^{18}\,\text{cm}^{-3}`$) are masked out.

**Integrated quantities & self-consistency check:**
- **Axial currents** (direct $`j_z > 0`$, return $`j_z < 0`$, and net $`I_{\text{dir}} + I_{\text{ret}}`$, integrated over the full radius and configurable cylinder diameters Ø₁, Ø₂, Ø₃):

$$
I_z^{\text{dir/ret}}(z) = \int_0^{R_{\text{cyl}}} 2\pi r\,j_z^{\pm}(r, z)\,dr
$$

- **Radial currents:** $`I_r^{\text{dir/ret}}(r) = \int 2\pi r\,j_r^{\pm}(r, z)\,dz`$
- **Magnetic field energy:** $`dE_B(z) = \int_0^R \frac{B_\varphi^2}{2\mu_0}\,2\pi r\,dr\,dz`$, $`E_B = \sum_z dE_B(z)`$
- **Ampère circulation back-check:** Reconstructs $`B_{\varphi,\text{check}}(r_k, z) = \frac{\mu_0}{2\pi r_k} I_{\text{enc}}(r_k, z)`$ using exact sub-ring areas up to the node center $`r_k = (k + 0.5)\Delta r`$ to verify self-consistency between $`j_z`$ and $`B_\varphi`$.

---

### 1.10 Physical Constants & Accuracy Benchmarks

**CODATA constants** (`constants.py`):

| Quantity | Formula | Value |
| :--- | :--- | :--- |
| Phase coefficient $`K_\delta`$ | $`r_e / (2\pi)`$ | $`4.484891 \times 10^{-14}\,\text{cm}`$ |
| Faraday chord coefficient $`C_F^{\text{chord}}`$ | $`2 e^3 / (2\pi m_e^2 c^4) = 2 K_\delta / (m_e c^2 / e)`$ | $`5.262385 \times 10^{-17}\,\text{rad}\cdot\text{G}^{-1}\cdot\text{cm}^{-1}`$ |
| Magnetic ratio coefficient | $`m_e c^2 / e`$ | $`1704.509\,\text{G}\cdot\text{cm}`$ |
| Vacuum permeability $`\mu_0`$ | $`4\pi \times 10^{-7}`$ | $`1.256637 \times 10^{-6}\,\text{H/m}`$ |

**End-to-end synthetic benchmark** (`complex-interf benchmark --no-plots`, 512 × 512, $`\lambda = 808\,\text{nm}`$, $`B_{\text{peak}} = 0.5\,\text{MG}`$, $`\varphi_0 = 5^\circ`$, `tukey` FFT window):

| Stage | Relative $`L_2`$ Error | Peak Diff | Pearson $`r`$ | SSIM |
| :--- | :---: | :---: | :---: | :---: |
| Electron density $`n_e`$ (Abel) | `0.06%` | `0.11%` | `1.00000` | `1.00000` |
| $`B_\varphi`$ (exact angle → Abel) | `0.19%` | `0.09%` | `1.00000` | `1.00000` |
| Faraday angle $`\varphi`$ (2D FFT + Malus) | `5.01%` | `8.24%` | `0.99875` | `0.99388` |
| $`B_\varphi`$ (full FFT → Abel) | `16.72%` | `18.30%` | `0.96903` | `0.98166` |
| Ampère circulation check ($`j_z \to B_\varphi`$) | `0.05%` | `0.05%` | `1.00000` | `1.00000` |

**Experimental validation:**
- **PALS shot `52991/1_1`** (1024 × 1024, $`\lambda = 808\,\text{nm}`$): $`B_\varphi`$ vs reference reconstruction (`n_e > 2e18`): `r = 0.9950`, `SSIM = 0.9985`; currents at $`2\times 10^{18}\,\text{cm}^{-3}`$ mask: `I_dir` `r = 0.99975` (`1.97%`), `I_ret` `r = 0.99978` (`1.51%`), `I_net` `r = 0.99801` (`4.94%`).
- **VEGA shot `134`** (3840 × 5120, $`\lambda = 808\,\text{nm}`$, `plasma_density`): $`n_e`$ vs reference reconstruction: `r = 0.9988`.

---

## 2. Architecture & Code Overview

The codebase is organized as a pure-Python `src`-layout package relying solely on standard scientific Python libraries (`numpy`, `scipy`, `matplotlib`, `pillow`, `pyyaml`, and `streamlit` for the GUI).

```text
├── configs/
│   ├── pals_shots.yaml        # PALS shot metadata catalog (delays, energy, φ0, z-limits)
│   ├── pals_52991.yaml        # Example full plasma_magnetic config (PALS 52991)
│   ├── vega_134_density.yaml  # Example plasma_density config (VEGA 134 with TCC)
│   └── gas_jet_msu.yaml       # Example gas_jet config (Gladstone-Dale K_GD)
├── examples/
│   ├── shot_interferogram.png # Synthetic plasma polaro-interferogram (16-bit PNG)
│   ├── ref_interferogram.png  # Synthetic reference interferogram (16-bit PNG)
│   ├── plasma_density.dat     # Synthetic electron density n_e(r, z) (3-col .dat)
│   ├── plasma_phase.txt       # Synthetic unwrapped phase shift δ(y, z) (2D .txt)
│   └── synthetic_example.yaml # Ready-to-run config for the bundled synthetic example
├── src/complex_interf/
│   ├── constants.py           # Wavelength-parameterized CODATA constants
│   ├── config.py              # Typed dataclasses, YAML loader, strict mode validation
│   ├── io.py                  # Auto-detecting 2D .txt / 3-col .dat (row & col major) & image I/O
│   ├── grid.py                # Analytical Grid2D, resizing, zero-padded shifting, mask contour
│   ├── abel.py                # Vectorized 4-method inverse Abel (LRU-cached) + auto subpixel + forward Abel
│   ├── faraday.py             # Hermitian 2D FFT low-pass, γ & Malus inversion, 6 axis-correction methods
│   ├── physics.py             # Phase preprocessing, plasma/gas density, B_φ, conservative curl, Ampère check
│   ├── pipeline.py            # Shared step functions (step_*) + full orchestrator & .npz/.dat export
│   ├── synthetic.py           # Forward analytical model + interferogram synthesizer + RMSE/SSIM/r metrics
│   ├── plotting.py            # Reusable Matplotlib Figure builders (log/lin heatmaps, 1D curves, RZ quiver)
│   ├── cli.py                 # CLI entry point: `complex-interf run | benchmark | gui`
│   └── gui.py                 # Interactive Streamlit Studio (shared steps + bounded @st.cache_data)
└── tests/
    └── test_pipeline.py       # 53 unit & integration tests (Abel, synthetic, axis zeroing, currents, I/O)
```

**Design highlights:**
- **Single source of truth:** Both CLI (`run_pipeline`) and Streamlit GUI call the exact same modular `step_*` functions in `pipeline.py`.
- **Safe bounded caching in GUI:** Heavy stages (file I/O with `mtime`, 2D FFT, Abel inversion, B-field, currents) use `@st.cache_data(max_entries=2..3)` with explicit dependency keys, capping RAM across sequential shots while immediately invalidating downstream steps when any upstream parameter changes.
- **No auto-saving in GUI:** Figures (PNG/PDF), numeric arrays (`.npz` / 3-column Origin `.dat`), and reproducible CLI-ready YAML configs are saved only when explicitly requested.

---

## 3. Diagnostic Modes & Input/Output Contracts

| Mode | Required Inputs | Required Physics | Primary Outputs |
| :--- | :--- | :--- | :--- |
| `plasma_magnetic` | Unwrapped IDEA phase (or pre-reconstructed `_DM.dat`) + either `(shot, ref)` interferograms or pre-extracted angle file | $`\lambda`$, pixel scale (or frame extent), $`\varphi_0`$ (for interferograms) | $`n_e(r,z)`$, $`N_e(z)`$, $`\varphi(y,z)`$, $`B_\varphi(r,z)`$, $`j_z, j_r`$, $`I_z, I_r`$, $`E_B`$, Ampère check |
| `plasma_density` | Unwrapped IDEA phase (`.txt` / `.dat`) | $`\lambda`$, pixel scale (optional `tcc_z_px`) | $`n_e(r,z)`$, $`N_e(z)`$, $`N_{\text{tot}}`$ (optional before/after TCC) |
| `gas_jet` | Unwrapped IDEA phase (`.txt` / `.dat`) | $`\lambda`$, pixel scale, Gladstone–Dale $`K_{\text{GD}}`$ | Neutral gas density $`n_{\text{gas}}(r,z)`$ |

### 3.1 Spatial Calibration, Padding vs. Resizing & Mismatched Input Sizes

When combining cropped polaro-interferograms (e.g. `724 × 582` at camera pixel size $`p\,\mu\text{m/px}`$) with an unwrapped phase or pre-reconstructed density file on a `1024 × 1024` working grid, choose the **Resize** toggle and **Spatial calibration mode** according to how the phase/density file was prepared:

| Scenario | `Resize input to working grid` | Spatial Calibration Mode | Resulting Working Grid Scale |
| :--- | :---: | :--- | :--- |
| **1. Matching cropped matrices**<br>Interferograms `724 × 582` + phase/density `724 × 582` | **OFF** *(Pad/Crop)* | `Square pixels [μm/px]` = $`p`$ | Both zero-padded to `1024 × 1024` with native 1:1 scale $`dr = dz = p`$ |
| **2. Stretched density/phase**<br>Interferograms `724 × 582` + density/phase **stretched** to `1024 × 1024` (same physical FOV) | **ON** *(Resize)* | **Option A:** `Separate Y / Z pixel sizes [μm/px]` (auto-detected if `.dat` stores physical μm)<br>**Option B:** `Full frame extent Y × Z [μm]` = $`724 p \times 582 p`$ | Interferograms stretched identically to `1024 × 1024`; anisotropic scale $`dr = 724 p / 1024`$, $`dz = 582 p / 1024`$ |
| **3. Zero-padded density/phase**<br>Interferograms `724 × 582` + density/phase **zero-padded** to `1024 × 1024` at native pixel scale | **OFF** *(Pad/Crop)* | `Square pixels [μm/px]` = $`p`$ | Interferograms zero-padded to `1024 × 1024`; both share exact 1:1 scale $`dr = dz = p`$ |

**How to verify quickly in the GUI:**
- When a 3-column `.dat` file contains physical coordinates, the sidebar displays `Detected in .dat coordinates: dr (Y) = ..., dz (Z) = ...` ($`dr \ne dz`$ indicates stretched Scenario 2; $`dr = dz = p`$ indicates zero-padded Scenario 3).
- Step 1 always displays the active effective grid spacing (`dr`, `dz`, and total extent in μm), and comparing the plasma outline in Step 2 (density) against Step 3 (Faraday angle) immediately confirms geometric alignment.

---

## 4. Quick Start (Installation, GUI, CLI & Tests)

### Installation (Python ≥ 3.11)

**macOS / Linux:**
```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,gui]"
```

**Windows (PowerShell):**
```powershell
py -m venv .venv
.venv\Scripts\pip install -e ".[dev,gui]"
```

*(With `uv`, run `uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev,gui]"` on macOS/Linux or `.venv\Scripts\python.exe` on Windows.)*

### Launch Interactive Streamlit GUI

```bash
# macOS / Linux
.venv/bin/complex-interf gui
# or: .venv/bin/streamlit run src/complex_interf/gui.py

# Windows (PowerShell / CMD)
.venv\Scripts\complex-interf gui
# or: .venv\Scripts\streamlit run src/complex_interf/gui.py
```

The GUI supports **Drag & Drop** uploads, the bundled **`Synthetic example (examples/ folder)`** preset, local experiment paths, and an interactive **Synthetic benchmark** mode with live step-by-step inspection across 7 tabs.

### CLI Usage

```bash
# macOS / Linux (replace `.venv/bin/` with `.venv\Scripts\` on Windows)
.venv/bin/complex-interf run -c examples/synthetic_example.yaml

# Run the synthetic round-trip benchmark
.venv/bin/complex-interf benchmark --grid-size 512 --wavelength-nm 808 --no-plots
```

### Run Test Suite

```bash
.venv/bin/pytest -v          # macOS / Linux
.venv\Scripts\pytest -v      # Windows
```

---

## 5. Copyright, Citation & License

**Copyright © Iurii Kochetkov.**

If you use this software in academic research or publications, please cite:
- **Iu. Kochetkov**, T. Pisarczyk, M. Kalal, T. Chodukowski, A. Zaraś-Szydłowska, Z. Rusiniak, R. Dudzak, J. Dostal, M. Krupka, L. Juha, and Ph. Korneev, *"Complex interferometry of magnetized plasma: Accuracy and limitations"*, [*Physics of Plasmas* **28**, 102110 (2021)](https://pubs.aip.org/aip/pop/article/28/10/102110/107633/Complex-interferometry-of-magnetized-plasma), DOI: `10.1063/5.0063162`.

**License:** Licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))** — see [LICENSE](LICENSE) for full terms. Commercial use requires separate written permission from the author.
