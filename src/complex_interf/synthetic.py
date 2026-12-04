"""Forward synthetic model and quantitative error metrics (for Phys. Plasmas 28, 102110 benchmarking)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import uniform_filter

from complex_interf.abel import forward_abel_faraday_integral, forward_abel_scalar
from complex_interf.constants import PhysicsConstants
from complex_interf.grid import Grid2D


@dataclass
class SyntheticGroundTruth:
    """Analytical plasma profiles and forward-simulated observables."""

    grid: Grid2D
    constants: PhysicsConstants
    density_cm3: np.ndarray         # True n_e(r, z) [cm^-3]
    b_field_mg: np.ndarray          # True B_φ(r, z) [MG]
    phase_fringes: np.ndarray       # True phase shift δ(y, z) [rad / 2π]
    angle_rad: np.ndarray           # True Faraday rotation φ(y, z) [rad] (antisymmetric)
    shot_interferogram: np.ndarray  # Synthetic interferogram with plasma & B-field
    ref_interferogram: np.ndarray   # Synthetic reference interferogram (no plasma)
    init_angle_deg: float
    carrier_freq_z: float


@dataclass
class ComparisonMetrics:
    """Quantitative error statistics comparing reconstructed vs reference 2D field."""

    rmse: float
    mae: float
    rel_l2_pct: float
    max_val_diff_pct: float
    pearson_r: float
    ssim: float


def build_analytical_plasma(
    grid: Grid2D,
    ne_peak_cm3: float = 2.0e19,
    b_peak_mg: float = 1.0,
    r_ne_um: float = 350.0,
    z_ne_um: float = 800.0,
    r_b_um: float = 250.0,
    z_b_um: float = 650.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth, physically realistic axisymmetric plasma `n_e(r, z)` and toroidal `B_φ(r, z)`.

    `n_e(r, z)` is Gaussian in r and exponentially/Gaussian decaying in z.
    `B_φ(r, z)` vanishes linearly at `r = 0` (`∝ r * exp(-r^2 / (2 r_b^2))`) as required
    by cylindrical symmetry, peaking near `r = r_b_um`.
    """
    zz, rr = np.meshgrid(grid.z_um, np.abs(grid.r_um))
    # Smooth radial & axial profiles (compact enough to vanish cleanly well inside grid boundary)
    density = ne_peak_cm3 * np.exp(-0.5 * (rr / r_ne_um) ** 2) * np.exp(-0.5 * (zz / z_ne_um) ** 2)

    # Toroidal magnetic field vanishing at r=0 and peaking at r = r_b_um with peak value b_peak_mg
    r_norm = rr / r_b_um
    radial_b = r_norm * np.exp(0.5 * (1.0 - r_norm**2))
    axial_b = np.exp(-0.5 * ((zz - 0.15 * z_b_um) / z_b_um) ** 2)
    b_field = b_peak_mg * radial_b * axial_b
    return density, b_field


def synthesize_interferograms(
    phase_fringes: np.ndarray,
    angle_rad: np.ndarray,
    init_angle_deg: float = 2.0,
    carrier_freq_z: float = 0.08,
    carrier_freq_y: float = 0.0,
    noise_level: float = 0.0,
    seed: int = 42,
    convention: str = "crossed_plus",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic polaro-interferogram pair `(shot, ref)` from `(δ, φ)`.

    Matches the complex interferometry intensity equation:
        `I(y, z) = A_p^2 + A_r^2 + 2 A_p A_r cos(2π (ν_y y + ν_z z) - 2π δ(y, z))`
    where probe amplitude is modulated by the analyzer transmission (Malus law).
    """
    ny, nz = phase_fringes.shape
    deg_rad = math.radians(init_angle_deg)
    if convention == "crossed_plus":
        phi0 = 0.5 * math.pi + deg_rad
        amp_ref = abs(math.cos(phi0))
        amp_probe = np.abs(np.cos(angle_rad + phi0))
    elif convention == "crossed_minus":
        phi0 = -(0.5 * math.pi + deg_rad)
        amp_ref = abs(math.cos(phi0))
        amp_probe = np.abs(np.cos(angle_rad + phi0))
    elif convention == "parallel":
        phi0 = deg_rad
        amp_ref = abs(math.sin(phi0))
        amp_probe = np.abs(np.sin(angle_rad + phi0))
    else:
        raise ValueError(f"Unknown convention '{convention}'")

    yy, zz = np.meshgrid(np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1), np.arange(nz, dtype=np.float64), indexing="ij")
    carrier = 2.0 * math.pi * (carrier_freq_y * yy + carrier_freq_z * zz)

    scale = 1e5
    a_r = scale * amp_ref
    a_p_ref = scale * amp_ref
    a_p_shot = scale * amp_probe

    ref_img = a_p_ref**2 + a_r**2 + 2.0 * a_p_ref * a_r * np.cos(carrier)
    shot_img = a_p_shot**2 + a_r**2 + 2.0 * a_p_shot * a_r * np.cos(carrier - 2.0 * math.pi * phase_fringes)

    # Normalize both by the SAME reference scale so relative intensity ratio I / I_ref is preserved!
    norm = float(np.max(ref_img)) if np.max(ref_img) > 0 else 1.0
    ref_img = 255.0 * ref_img / norm
    shot_img = 255.0 * shot_img / norm

    if noise_level > 0.0:
        rng = np.random.default_rng(seed)
        ref_img = np.clip(ref_img + rng.normal(0.0, noise_level * 255.0, size=ref_img.shape), 0.0, None)
        shot_img = np.clip(shot_img + rng.normal(0.0, noise_level * 255.0, size=shot_img.shape), 0.0, None)

    return shot_img, ref_img


def generate_synthetic_benchmark(
    grid_size: int = 512,
    wavelength_nm: float = 808.0,
    pixel_size_um: float = 3.66,
    ne_peak_cm3: float = 2.0e19,
    b_peak_mg: float = 0.5,
    init_angle_deg: float = 5.0,
    carrier_freq_z: float = 0.22,
    noise_level: float = 0.0,
    convention: str = "crossed_plus",
    use_legacy_constants: bool = False,
) -> SyntheticGroundTruth:
    """Create a complete end-to-end synthetic complex-interferometry test case."""
    grid = Grid2D(ny=grid_size, nz=grid_size, dr_um=pixel_size_um, dz_um=pixel_size_um)
    constants = PhysicsConstants(wavelength_nm=wavelength_nm, use_legacy_constants=use_legacy_constants)

    # Scale plasma radii gently with grid extent so plasma sits comfortably inside frame
    half_extent_um = 0.5 * grid_size * pixel_size_um
    density, b_field = build_analytical_plasma(
        grid,
        ne_peak_cm3=ne_peak_cm3,
        b_peak_mg=b_peak_mg,
        r_ne_um=0.22 * half_extent_um,
        z_ne_um=0.55 * half_extent_um,
        r_b_um=0.18 * half_extent_um,
        z_b_um=0.45 * half_extent_um,
    )

    # Forward Abel: density -> phase [fringes]
    phase = constants.phase_coeff * constants.wavelength_cm * forward_abel_scalar(density, grid.dr_cm)

    # Forward Faraday Abel: n_e * B[G] -> angle φ [rad]
    ne_b_gauss = density * (b_field * 1e6)
    angle = (
        constants.faraday_chord_coeff
        * (constants.wavelength_cm**2)
        * forward_abel_faraday_integral(ne_b_gauss, grid.dr_cm)
    )

    shot_img, ref_img = synthesize_interferograms(
        phase_fringes=phase,
        angle_rad=angle,
        init_angle_deg=init_angle_deg,
        carrier_freq_z=carrier_freq_z,
        noise_level=noise_level,
        convention=convention,
    )

    return SyntheticGroundTruth(
        grid=grid,
        constants=constants,
        density_cm3=density,
        b_field_mg=b_field,
        phase_fringes=phase,
        angle_rad=angle,
        shot_interferogram=shot_img,
        ref_interferogram=ref_img,
        init_angle_deg=init_angle_deg,
        carrier_freq_z=carrier_freq_z,
    )


def ssim_2d(a: np.ndarray, b: np.ndarray, win_size: int = 7) -> float:
    """Compute 2D Structural Similarity Index (SSIM) using pure SciPy (no scikit-image needed)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    data_range = float(max(np.max(x) - np.min(x), np.max(y) - np.min(y)))
    if data_range <= 1e-30:
        return 1.0 if np.allclose(x, y) else 0.0

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = uniform_filter(x, size=win_size)
    mu_y = uniform_filter(y, size=win_size)
    sigma_x2 = np.maximum(uniform_filter(x * x, size=win_size) - mu_x * mu_x, 0.0)
    sigma_y2 = np.maximum(uniform_filter(y * y, size=win_size) - mu_y * mu_y, 0.0)
    sigma_xy = uniform_filter(x * y, size=win_size) - mu_x * mu_y

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / den))


def compare_fields(
    reconstructed: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray | None = None,
) -> ComparisonMetrics:
    """Compare a reconstructed 2D field against a ground-truth or golden reference field."""
    rec = np.asarray(reconstructed, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if rec.shape != ref.shape:
        raise ValueError(f"Shape mismatch: reconstructed {rec.shape} vs reference {ref.shape}")

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        rec_v = rec[m]
        ref_v = ref[m]
    else:
        rec_v = rec.ravel()
        ref_v = ref.ravel()

    diff = rec_v - ref_v
    rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    mae = float(np.mean(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref_v))
    rel_l2 = 100.0 * float(np.linalg.norm(diff)) / ref_norm if ref_norm > 1e-30 else 0.0

    ref_peak = float(np.max(np.abs(ref_v))) if ref_v.size else 0.0
    rec_peak = float(np.max(np.abs(rec_v))) if rec_v.size else 0.0
    max_diff_pct = 100.0 * abs(rec_peak - ref_peak) / ref_peak if ref_peak > 1e-30 else 0.0

    if rec_v.size > 1 and np.std(rec_v) > 1e-30 and np.std(ref_v) > 1e-30:
        pearson = float(np.corrcoef(rec_v, ref_v)[0, 1])
    else:
        pearson = 1.0 if np.allclose(rec_v, ref_v) else 0.0

    ssim_val = ssim_2d(rec * mask if mask is not None else rec, ref * mask if mask is not None else ref)
    return ComparisonMetrics(
        rmse=rmse,
        mae=mae,
        rel_l2_pct=rel_l2,
        max_val_diff_pct=max_diff_pct,
        pearson_r=pearson,
        ssim=ssim_val,
    )
