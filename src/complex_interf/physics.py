"""Core physical reconstruction routines: density, B-field, currents, and magnetic energy."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import uniform_filter

from complex_interf.abel import abel_invert_2d
from complex_interf.config import AbelConfig, CurrentsConfig, MagneticConfig, PreprocessConfig, SymmetryHalfType
from complex_interf.constants import PhysicsConstants
from complex_interf.grid import Grid2D, shift_vertical_zero_pad


def box_blur(array: np.ndarray, kernel: int, passes: int = 1) -> np.ndarray:
    """Apply `passes` iterations of a `kernel x kernel` box blur (equivalent to `cv2.blur`)."""
    if kernel <= 1 or passes <= 0:
        return array.copy()
    out = np.asarray(array, dtype=np.float64).copy()
    for _ in range(passes):
        out = uniform_filter(out, size=kernel, mode="reflect")
    return out


def symmetrize_2d(array: np.ndarray, half_mode: SymmetryHalfType) -> np.ndarray:
    """Symmetrize a 2D array around its virtual horizontal midline `(ny - 1) / 2`."""
    out = np.asarray(array, dtype=np.float64).copy()
    half = out.shape[0] // 2
    if half_mode == "none":
        return out
    if half_mode == "up":
        out[half:, :] = out[:half, :][::-1, :]
    elif half_mode == "down":
        out[:half, :] = out[half:, :][::-1, :]
    elif half_mode == "mean":
        avg = 0.5 * (out[:half, :] + out[half:, :][::-1, :])
        out[:half, :] = avg
        out[half:, :] = avg[::-1, :]
    else:
        raise ValueError(f"Unknown symmetry_half '{half_mode}'. Expected up, down, mean, or none.")
    return out


def preprocess_phase(
    phase: np.ndarray,
    cfg: PreprocessConfig,
    symmetry_override: SymmetryHalfType | None = None,
    *,
    already_flipped: bool = False,
) -> np.ndarray:
    """Apply background subtraction, sign normalization, blurring, shifting, and symmetrization."""
    out = np.asarray(phase, dtype=np.float64).copy()
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    if cfg.flip_lr and not already_flipped:
        out = np.fliplr(out)

    if cfg.axis_shift_px != 0:
        out = shift_vertical_zero_pad(out, cfg.axis_shift_px)

    if cfg.background_roi is not None and len(cfg.background_roi) == 4:
        y0, y1, z0, z1 = cfg.background_roi
        y0 = max(0, min(y0, out.shape[0] - 1))
        y1 = max(y0 + 1, min(y1, out.shape[0]))
        z0 = max(0, min(z0, out.shape[1] - 1))
        z1 = max(z0 + 1, min(z1, out.shape[1]))
        out -= float(np.mean(out[y0:y1, z0:z1]))

    if cfg.invert_phase_sign:
        out = -out
    elif cfg.auto_flip_phase_sign:
        ny, nz = out.shape
        core = out[ny // 4 : 3 * ny // 4, : max(1, nz // 4)]
        if float(np.mean(core)) < -0.5:
            out = -out

    if cfg.zero_z_before is not None and cfg.zero_z_before > 0:
        out[:, : cfg.zero_z_before] = 0.0
    if cfg.zero_z_after is not None and cfg.zero_z_after < out.shape[1]:
        out[:, cfg.zero_z_after :] = 0.0
    if cfg.zero_y_before is not None and cfg.zero_y_before > 0:
        out[: cfg.zero_y_before, :] = 0.0
    if cfg.zero_y_after is not None and cfg.zero_y_after < out.shape[0]:
        out[cfg.zero_y_after :, :] = 0.0

    if cfg.clamp_negative_phase:
        out = np.where(out > cfg.phase_floor, out, 0.0)

    if cfg.blur_kernel > 1:
        out = box_blur(out, cfg.blur_kernel, cfg.blur_passes)

    sym = symmetry_override if symmetry_override is not None else cfg.symmetry_half
    out = symmetrize_2d(out, sym)

    return out


def reconstruct_density_plasma(
    phase_sym: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
    abel_cfg: AbelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct plasma electron density `n_e(r, z)` [cm^-3] from symmetrized phase shift."""
    f_phys, radii_px = abel_invert_2d(
        phase_sym,
        method=abel_cfg.method,
        dr_cm=grid.dr_cm,
        z_start=abel_cfg.z_start,
        z_end=abel_cfg.z_end,
        boundary_mode=abel_cfg.boundary_mode,
        boundary_threshold=abel_cfg.boundary_threshold,
        gegenbauer_order=abel_cfg.gegenbauer_order,
        auto_subpixel=abel_cfg.auto_subpixel,
    )
    density = f_phys * constants.linear_density_factor()
    density = np.maximum(density, 0.0)
    if abel_cfg.density_blur_kernel > 1:
        density = box_blur(density, abel_cfg.density_blur_kernel, 1)
    return density, radii_px


def reconstruct_density_gas(
    phase_sym: np.ndarray,
    grid: Grid2D,
    wavelength_nm: float,
    gladstone_dale_cm3: float,
    abel_cfg: AbelConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct neutral gas number density `n_gas(r, z)` [cm^-3] via Gladstone-Dale constant.

    For neutral gas, `Δn = K_GD * n_gas` and `δ = (1/λ) ∫ Δn dl`, so:
        `n_gas(r, z) = (λ[cm] / K_GD[cm^3]) * Abel^-1[δ](r, z)`.
    """
    f_phys, radii_px = abel_invert_2d(
        phase_sym,
        method=abel_cfg.method,
        dr_cm=grid.dr_cm,
        z_start=abel_cfg.z_start,
        z_end=abel_cfg.z_end,
        boundary_mode=abel_cfg.boundary_mode,
        boundary_threshold=abel_cfg.boundary_threshold,
        gegenbauer_order=abel_cfg.gegenbauer_order,
        auto_subpixel=abel_cfg.auto_subpixel,
    )
    wavelength_cm = wavelength_nm * 1e-7
    density = f_phys * (wavelength_cm / gladstone_dale_cm3)
    density = np.maximum(density, 0.0)
    if abel_cfg.density_blur_kernel > 1:
        density = box_blur(density, abel_cfg.density_blur_kernel, 1)
    return density, radii_px


def compute_linear_density(density_cm3: np.ndarray, grid: Grid2D) -> np.ndarray:
    """Integrate 2D density over cross-section: `N_e(z) = ∫_0^R 2π r n_e(r, z) dr` [cm^-1]."""
    half = grid.half_ny
    r_cm = grid.r_pos_um * 1e-4
    n_pos = np.maximum(density_cm3[half:, :], 0.0)
    return np.sum(n_pos * (2.0 * math.pi * r_cm[:, None]) * grid.dr_cm, axis=0)


def compute_particle_counts(linear_density_cm1: np.ndarray, grid: Grid2D) -> tuple[float, float, float]:
    """Compute total particles (total, before z=0 / TCC, after z=0 / TCC)."""
    z_um = grid.z_um
    before_mask = z_um < 0.0
    after_mask = ~before_mask
    n_before = float(np.sum(linear_density_cm1[before_mask]) * grid.dz_cm)
    n_after = float(np.sum(linear_density_cm1[after_mask]) * grid.dz_cm)
    return n_before + n_after, n_before, n_after


def reconstruct_bfield(
    angle_normalized: np.ndarray,
    density_cm3: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
    abel_cfg: AbelConfig,
    mag_cfg: MagneticConfig,
    r_norm_px: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct azimuthal magnetic field `B_φ(r, z)` [MG] from normalized Faraday angle & density.

    Returns
    -------
    b_masked_mg:
        Masked azimuthal magnetic field in megagauss [MG].
    b_unmasked_mg:
        Unmasked azimuthal magnetic field in megagauss [MG].
    angle_abel_like_dens:
        Abel-inverted normalized angle scaled with `linear_density_factor()` (for diagnostics).
    """
    mag_method = abel_cfg.magnetic_method or abel_cfg.method
    radii_override = None if mag_cfg.ignore_border else r_norm_px
    f_ang_phys, radii_px = abel_invert_2d(
        angle_normalized,
        method=mag_method,
        dr_cm=grid.dr_cm,
        z_start=0,
        z_end=grid.nz,
        boundary_mode="border" if mag_cfg.ignore_border else abel_cfg.boundary_mode,
        boundary_threshold=abel_cfg.boundary_threshold,
        gegenbauer_order=abel_cfg.gegenbauer_order,
        auto_subpixel=abel_cfg.auto_subpixel,
        radii_override_px=radii_override,
    )
    angle_abel_like_dens = f_ang_phys * constants.linear_density_factor()
    if abel_cfg.angle_abel_blur_kernel > 1:
        angle_abel_like_dens = box_blur(angle_abel_like_dens, abel_cfg.angle_abel_blur_kernel, 1)

    ny, nz = density_cm3.shape
    half = ny // 2
    axis_virt = grid.axis_virtual

    # Radial factor |r| / R_eff matching the EXACT R used in prepare_angle_for_abel
    rows = np.arange(ny, dtype=np.float64)[:, None]
    if r_norm_px is not None:
        r_eff = np.maximum(np.asarray(r_norm_px, dtype=np.float64), 1.0)[None, :]
    else:
        r_eff = np.where(radii_px > 0, radii_px, half - 1).astype(np.float64)[None, :]
    r_frac = np.abs(rows - axis_virt) / r_eff

    safe_dens = np.where(density_cm3 >= 1e-10, density_cm3, np.nan)
    b_unmasked = constants.b_field_mg_factor() * (angle_abel_like_dens / safe_dens) * r_frac
    b_unmasked = np.nan_to_num(b_unmasked, nan=0.0, posinf=0.0, neginf=0.0)

    # Symmetrize around virtual axis (half-pixel exact)
    b_unmasked[:half, :] = b_unmasked[half:, :][::-1, :]

    plasma_mask = density_cm3 > mag_cfg.density_threshold_cm3
    b_masked = b_unmasked * plasma_mask
    if mag_cfg.clamp_positive_b:
        b_masked = np.maximum(b_masked, 0.0)

    return b_masked, b_unmasked, angle_abel_like_dens


@dataclass
class CurrentsResult:
    """Current densities, integral currents, magnetic energy, and circulation verification."""

    jz: np.ndarray                                   # Axial current density [A/m^2]
    jr: np.ndarray                                   # Radial current density [A/m^2]
    j_mag: np.ndarray                                # |j| * sign(jz) [A/m^2]
    jz_masked: np.ndarray                            # After plasma & |j| < e*n_e*c limit
    jr_masked: np.ndarray
    i_z_dir: np.ndarray                              # Direct axial current [A] vs z
    i_z_ret: np.ndarray                              # Return axial current [A] vs z
    i_z_cylinders: dict[float, tuple[np.ndarray, np.ndarray]]  # diameter_um -> (dir, ret) [A]
    i_r_dir: np.ndarray                              # Radial outward current [A] vs r
    i_r_ret: np.ndarray                              # Radial inward current [A] vs r
    energy_slices_j: np.ndarray                      # dE_B per axial slice [J]
    total_energy_j: float                            # Total magnetic energy [J]
    b_from_current_mg: np.ndarray | None = None      # Back-calculated B_φ from j_z [MG]


def _masked_derivative_axis0(f: np.ndarray, mask: np.ndarray, dx: float) -> np.ndarray:
    """2nd-order central derivative inside `mask`, falling back to interior one-sided
    differences at mask boundaries so step-drops at the mask edge never create fake spikes.
    """
    n, m = f.shape
    df = np.zeros_like(f)
    if n < 2:
        return df

    # Interior rows 1..n-2
    m_mid = mask[1:-1, :]
    m_prev = mask[:-2, :]
    m_next = mask[2:, :]

    both = m_mid & m_prev & m_next
    only_prev = m_mid & m_prev & (~m_next)
    only_next = m_mid & (~m_prev) & m_next

    central = (f[2:, :] - f[:-2, :]) / (2.0 * dx)
    bwd = (f[1:-1, :] - f[:-2, :]) / dx
    fwd = (f[2:, :] - f[1:-1, :]) / dx

    # Upgrade boundary backward/forward to 2nd order when 2 interior neighbors exist
    if n >= 3:
        m_prev2 = np.zeros_like(m_mid)
        m_prev2[1:, :] = mask[:-3, :]
        bwd2_ok = only_prev & m_prev2
        bwd2 = np.zeros_like(bwd)
        bwd2[1:, :] = (3.0 * f[2:-1, :] - 4.0 * f[1:-2, :] + f[:-3, :]) / (2.0 * dx)
        bwd = np.where(bwd2_ok, bwd2, bwd)

        m_next2 = np.zeros_like(m_mid)
        m_next2[:-1, :] = mask[3:, :]
        fwd2_ok = only_next & m_next2
        fwd2 = np.zeros_like(fwd)
        fwd2[:-1, :] = (-3.0 * f[1:-2, :] + 4.0 * f[2:-1, :] - f[3:, :]) / (2.0 * dx)
        fwd = np.where(fwd2_ok, fwd2, fwd)

    df[1:-1, :] = np.where(both, central, np.where(only_prev, bwd, np.where(only_next, fwd, 0.0)))

    # First row (k=0) and last row (k=n-1)
    top_ok = mask[0, :] & mask[1, :]
    df[0, :] = np.where(top_ok, (f[1, :] - f[0, :]) / dx, 0.0)
    bot_ok = mask[-1, :] & mask[-2, :]
    df[-1, :] = np.where(bot_ok, (f[-1, :] - f[-2, :]) / dx, 0.0)
    return df


def compute_currents(
    b_field_mg: np.ndarray,
    density_cm3: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
    mag_cfg: MagneticConfig,
    cur_cfg: CurrentsConfig,
) -> CurrentsResult:
    """Compute current densities (∇ × B = μ0 j), integral currents, magnetic energy, and circulation check.

    Uses a conservative 2nd-order mask-aware curl inside the plasma region:
      - `j_z = (1 / (μ0 r)) ∂(r B_φ)/∂r` with exact cylindrical symmetry at `r = 0` (`r B_φ = 0`),
      - `j_r = -(1 / μ0) ∂B_φ/∂z`.
    Because boundary pixels use interior one-sided differences rather than differentiating across
    the mask discontinuity `B_φ -> 0`, no artificial return-current sheet is created on the plasma
    rim and the true net axial current `I_net = I_dir + I_ret = (2π/μ0) R B_φ(R)` is preserved.
    """
    ny, nz = b_field_mg.shape
    half = ny // 2

    b_valid_mask = density_cm3 > mag_cfg.density_threshold_cm3
    mask_thresh = cur_cfg.mask_density_threshold_cm3 or mag_cfg.density_threshold_cm3
    plasma_mask = (density_cm3 > mask_thresh) & b_valid_mask
    # Differentiate smoothly inside the full valid B_phi region (e.g. 1e18), then mask currents to mask_thresh (e.g. 2e18)
    mask_pos = b_valid_mask[half:, :]

    # Convert MG -> Tesla (1 MG = 100 T), with optional sign convention for B_φ
    b_sign = -1.0 if mag_cfg.negate_b_for_currents else 1.0
    b_tesla = b_sign * b_field_mg * 100.0

    # Positive half r_k = (k + 0.5) * dr_m
    r_m = grid.r_pos_um * 1e-6  # shape (half,)
    b_pos = b_tesla[half:, :]   # shape (half, nz)

    # Conservative radial derivative d(r B_φ)/dr inside plasma mask (2nd-order interior, 1-sided at rim)
    rb_pos = r_m[:, None] * b_pos
    drb_dr = _masked_derivative_axis0(rb_pos, mask_pos, grid.dr_m)
    # Exact cylindrical symmetry at innermost node r_0 = 0.5*dr (since r*B_φ = 0 at r = 0):
    #   (1/r_0) d(r B_φ)/dr |_{r_0} = (B_1 + B_0) / dr  (exact for uniform j_z -> B_φ ∝ r!)
    if half >= 2:
        ax_both = mask_pos[0, :] & mask_pos[1, :]
        ax_only0 = mask_pos[0, :] & (~mask_pos[1, :])
        drb_dr[0, :] = np.where(
            ax_both,
            r_m[0] * (b_pos[1, :] + b_pos[0, :]) / grid.dr_m,
            np.where(ax_only0, r_m[0] * (2.0 * b_pos[0, :]) / grid.dr_m, 0.0),
        )

    # Axial derivative dB_φ/dz inside plasma mask (transpose to reuse axis-0 stencil)
    db_dz = _masked_derivative_axis0(b_pos.T, mask_pos.T, grid.dz_m).T

    jz_pos = (drb_dr / r_m[:, None]) / constants.mu_0
    jr_pos = -db_dz / constants.mu_0

    if cur_cfg.electron_direction:
        jz_pos = -jz_pos
        jr_pos = -jr_pos

    jz = np.zeros((ny, nz), dtype=np.float64)
    jz[half:, :] = jz_pos
    jz[:half, :] = jz_pos[::-1, :]

    jr = np.zeros((ny, nz), dtype=np.float64)
    jr[half:, :] = jr_pos
    jr[:half, :] = jr_pos[::-1, :]  # radial outward scalar component (symmetric across axis)

    j_mag = np.hypot(jz, jr) * np.sign(jz)

    # Always keep plasma density mask; optionally apply relativistic electron current limit |j| < e * n_e * c
    jz_masked = jz * plasma_mask
    jr_masked = jr * plasma_mask
    if cur_cfg.apply_nec_limit:
        j_limit = density_cm3 * constants.nec_current_limit_factor()
        jz_masked = jz_masked * (np.abs(jz_masked) < j_limit)
        jr_masked = jr_masked * (np.abs(jr_masked) < j_limit)

    jz_use = jz_masked
    jr_use = jr_masked

    i_z_dir, i_z_ret = integrate_current_z(jz_use, grid, diameter_um=None)
    cylinders: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for diam in cur_cfg.cylinder_diameters_um:
        cylinders[float(diam)] = integrate_current_z(jz_use, grid, diameter_um=float(diam))
    i_r_dir, i_r_ret = integrate_current_r(jr_use, grid)

    # Magnetic energy E_B = ∫ (B^2 / (2 μ0)) * 2π r dr dz (masked to plasma)
    b_energy = b_pos * mask_pos
    ring_vol = (2.0 * math.pi * r_m[:, None]) * grid.dr_m * grid.dz_m
    energy_slices = np.sum(ring_vol * (b_energy**2) / (2.0 * constants.mu_0), axis=0)
    total_energy = float(np.sum(energy_slices))

    b_from_curr = None
    if cur_cfg.verify_circulation:
        # Circulation theorem uses conventional current sign (+j_z if electron_direction flipped it)
        jz_conv = -jz_use if cur_cfg.electron_direction else jz_use
        b_from_curr = circulation_field_from_jz(jz_conv, grid, constants)
        if mag_cfg.negate_b_for_currents:
            b_from_curr = -b_from_curr
        # Compare inside plasma mask where j_z is defined
        b_from_curr = b_from_curr * plasma_mask

    return CurrentsResult(
        jz=jz,
        jr=jr,
        j_mag=j_mag,
        jz_masked=jz_masked,
        jr_masked=jr_masked,
        i_z_dir=i_z_dir,
        i_z_ret=i_z_ret,
        i_z_cylinders=cylinders,
        i_r_dir=i_r_dir,
        i_r_ret=i_r_ret,
        energy_slices_j=energy_slices,
        total_energy_j=total_energy,
        b_from_current_mg=b_from_curr,
    )


def integrate_current_z(
    jz: np.ndarray,
    grid: Grid2D,
    diameter_um: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate positive (direct) and negative (return) axial current `I_z(z)` [A]."""
    half = grid.half_ny
    r_m = grid.r_pos_um * 1e-6
    if diameter_um is None:
        k_max = half
    else:
        k_max = min(half, max(1, int(round((0.5 * diameter_um) / grid.dr_um))))

    area_rings = (2.0 * math.pi * r_m[:k_max, None]) * grid.dr_m
    jz_pos = jz[half : half + k_max, :]
    i_dir = np.sum(np.where(jz_pos > 0.0, jz_pos, 0.0) * area_rings, axis=0)
    i_ret = np.sum(np.where(jz_pos < 0.0, jz_pos, 0.0) * area_rings, axis=0)
    return i_dir, i_ret


def integrate_current_r(jr: np.ndarray, grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    """Integrate positive (outward) and negative (return) radial current `I_r(r)` [A]."""
    half = grid.half_ny
    r_m = grid.r_pos_um * 1e-6
    cyl_band = (2.0 * math.pi * r_m[:, None]) * grid.dz_m
    jr_pos = jr[half:, :]
    i_dir = np.sum(np.where(jr_pos > 0.0, jr_pos, 0.0) * cyl_band, axis=1)
    i_ret = np.sum(np.where(jr_pos < 0.0, jr_pos, 0.0) * cyl_band, axis=1)
    return i_dir, i_ret


def circulation_field_from_jz(
    jz_conv: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
) -> np.ndarray:
    """Recompute azimuthal magnetic field `B_φ(r, z)` [MG] from `j_z` via Ampère's law.

    Vectorized equivalent of legacy `curr_to_field_circul`:
        `B_φ(r, z) = (μ0 / (2π r)) ∫_0^r 2π r' j_z(r', z) dr'`
    """
    ny, nz = jz_conv.shape
    half = ny // 2
    k = np.arange(half, dtype=np.float64)[:, None]
    r_m = grid.r_pos_um * 1e-6
    jz_pos = jz_conv[half:, :]
    # Exact annular area for each full shell [k*dr, (k+1)*dr] is 2π r_k dr,
    # while the inner sub-ring [k*dr, (k+0.5)*dr] up to node r_k has area π (k + 0.25) dr^2.
    ring_currents = jz_pos * (2.0 * math.pi * r_m[:, None]) * grid.dr_m
    inner_subring = jz_pos * (math.pi * (k + 0.25) * (grid.dr_m**2))
    prior_i = np.zeros_like(ring_currents)
    prior_i[1:, :] = np.cumsum(ring_currents[:-1, :], axis=0)
    enclosed_i = prior_i + inner_subring
    b_tesla_pos = (constants.mu_0 / (2.0 * math.pi * r_m[:, None])) * enclosed_i
    b_mg_pos = b_tesla_pos * 1e-2  # 1 T = 0.01 MG

    out = np.zeros((ny, nz), dtype=np.float64)
    out[half:, :] = b_mg_pos
    out[:half, :] = b_mg_pos[::-1, :]
    return out
