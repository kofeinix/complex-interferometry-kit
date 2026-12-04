# Synthetic Example Dataset

This folder contains a **fully synthetic** polaro-interferometry test case generated from the analytical forward model in `complex_interf.synthetic` (so anyone cloning the repository can test both the CLI and Streamlit GUI without private experimental data).

## Files

| File | Description | Format |
| :--- | :--- | :--- |
| `shot_interferogram.png` | Synthetic plasma polaro-interferogram (with phase shift + Faraday rotation) | 16-bit lossless PNG (`256 × 256`) |
| `ref_interferogram.png` | Synthetic reference interferogram (no plasma, same intensity scale) | 16-bit lossless PNG (`256 × 256`) |
| `plasma_density.dat` | Ground-truth electron density $`n_e(r, z)`$ [cm⁻³] | 3-column `(z_um, r_um, n_e)` ASCII |
| `plasma_phase.txt` | Unwrapped phase shift $`\delta(y, z)`$ [rad / 2π] | 2D whitespace matrix (`256 × 256`) |
| `synthetic_example.yaml` | Ready-to-run CLI configuration | YAML |

## Ground-Truth Parameters

- Grid: `256 × 256`, pixel size `3.66 μm/px`
- Probe wavelength: `808 nm`
- Peak electron density: `1.5 × 10¹⁹ cm⁻³`
- Peak toroidal magnetic field: `0.50 MG`
- Initial analyzer angle $`\varphi_0`$: `+5.0°` (`crossed_plus`)
- Carrier fringe frequency $`\nu_z`$: `0.25 cycles/px`

## Quick Run

```bash
# CLI
.venv/bin/complex-interf run -c examples/synthetic_example.yaml

# GUI (select Local path / preset -> "Synthetic example (examples/ folder)", or Drag & Drop these files)
.venv/bin/complex-interf gui
```
