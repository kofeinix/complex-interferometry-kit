"""Staged pipeline orchestrator returning structured results (CLI- and GUI-ready)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import numpy as np

from complex_interf.config import (
    AbelConfig,
    CurrentsConfig,
    FaradayConfig,
    MagneticConfig,
    ModeType,
    PhysicsConfig,
    PipelineConfig,
    PreprocessConfig,
    SymmetryHalfType,
)
from complex_interf.constants import PhysicsConstants
from complex_interf.faraday import (
    PreparedAngle,
    extract_gamma,
    gamma_to_angle,
    normalize_brightness,
    prepare_angle_for_abel,
)
from complex_interf.grid import (
    Grid2D,
    build_grid,
    extract_mask_contour,
    fit_to_grid,
    resize_2d,
    shift_horizontal_zero_pad,
    shift_vertical_zero_pad,
)
from complex_interf.io import load_array, load_image, save_xyz_dat
from complex_interf.physics import (
    CurrentsResult,
    compute_currents,
    compute_linear_density,
    compute_particle_counts,
    preprocess_phase,
    reconstruct_bfield,
    reconstruct_density_gas,
    reconstruct_density_plasma,
)


@dataclass
class DensityVariantResult:
    """Density reconstruction for a single symmetry choice (up / down / mean)."""

    half: SymmetryHalfType
    phase_sym: np.ndarray
    density_cm3: np.ndarray
    linear_density_cm1: np.ndarray | None = None
    total_particles: float | None = None
    particles_before_tcc: float | None = None
    particles_after_tcc: float | None = None


@dataclass
class PipelineResult:
    """Complete structured output of a pipeline run, ready for plotting, export, or GUI display."""

    config: PipelineConfig
    grid: Grid2D
    constants: PhysicsConstants

    # Density stage (populated in all modes)
    phase_raw: np.ndarray | None = None
    phase_sym: np.ndarray | None = None
    density_cm3: np.ndarray | None = None
    linear_density_cm1: np.ndarray | None = None
    total_particles: float | None = None
    particles_before_tcc: float | None = None
    particles_after_tcc: float | None = None
    density_variants: dict[str, DensityVariantResult] = field(default_factory=dict)

    # Faraday & magnetic stages (populated in plasma_magnetic mode)
    shot_image: np.ndarray | None = None
    ref_image: np.ndarray | None = None
    brightness_scale: float | None = None
    gamma: np.ndarray | None = None
    gamma_clipped_pct: float | None = None
    angle_raw: np.ndarray | None = None
    angle_alignment_warning: str | None = None
    prepared_angle: PreparedAngle | None = None
    angle_abel_like_dens: np.ndarray | None = None
    plasma_mask: np.ndarray | None = None
    contour_mask: np.ndarray | None = None
    b_field_mg: np.ndarray | None = None
    b_field_unmasked_mg: np.ndarray | None = None
    currents: CurrentsResult | None = None


def crop_around_axis(arr: np.ndarray, axis_px: int | None) -> tuple[np.ndarray, float]:
    """Crop vertically symmetrically around `axis_px` if specified; returns `(cropped, y_keep_ratio)`."""
    ny = arr.shape[0]
    if axis_px is None:
        return arr, 1.0
    if not (0 < axis_px < ny):
        raise ValueError(f"preprocess.axis_px={axis_px} is out of bounds for array height {ny}.")
    dist = min(axis_px, ny - axis_px)
    cropped = arr[axis_px - dist : axis_px + dist, :]
    return cropped, cropped.shape[0] / ny


def to_target_grid(arr: np.ndarray, grid_size: int, resize: bool) -> np.ndarray:
    """Resize or pad/crop a 2D array onto `(grid_size, grid_size)`."""
    if resize:
        return resize_2d(arr, (grid_size, grid_size), order=1)
    return fit_to_grid(arr, grid_size, fill_value=0.0)


# Backward-compatible private aliases
_crop_around_axis = crop_around_axis
_to_target_grid = to_target_grid


def align_density_to_grid(density_raw: np.ndarray, prep_cfg: PreprocessConfig) -> np.ndarray:
    """Apply identical Step 1 geometry (axis crop, flip_lr, pad/resize, axis_shift_px) to a pre-loaded density."""
    d_arr, _ = crop_around_axis(density_raw, prep_cfg.axis_px)
    if prep_cfg.flip_lr:
        d_arr = np.fliplr(d_arr)
    d_grid = to_target_grid(d_arr, prep_cfg.grid_size, prep_cfg.resize_to_grid)
    if prep_cfg.axis_shift_px != 0:
        d_grid = shift_vertical_zero_pad(d_grid, prep_cfg.axis_shift_px)
    return np.maximum(np.nan_to_num(d_grid, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def step_build_grid_and_phase(
    ref_raw: np.ndarray,
    phys_cfg: PhysicsConfig,
    prep_cfg: PreprocessConfig,
    *,
    phase_raw: np.ndarray | None = None,
    x_1d: np.ndarray | None = None,
    y_1d: np.ndarray | None = None,
) -> tuple[Grid2D, np.ndarray | None, np.ndarray | None]:
    """Step 1: crop around `axis_px`, build physical Grid2D, and preprocess phase (if provided)."""
    cropped_ref, y_ratio = crop_around_axis(ref_raw, prep_cfg.axis_px)
    phys_eff = phys_cfg
    if y_ratio != 1.0 and phys_cfg.scale_y_um is not None:
        phys_eff = replace(phys_cfg, scale_y_um=phys_cfg.scale_y_um * y_ratio)

    grid = build_grid(
        raw_shape=cropped_ref.shape,
        target_shape=(prep_cfg.grid_size, prep_cfg.grid_size),
        physics=phys_eff,
        x_1d=x_1d,
        y_1d=y_1d,
        resized=prep_cfg.resize_to_grid,
    )

    phase_grid: np.ndarray | None = None
    phase_sym: np.ndarray | None = None
    if phase_raw is not None:
        p_crop, _ = crop_around_axis(phase_raw, prep_cfg.axis_px)
        if prep_cfg.flip_lr:
            p_crop = np.fliplr(p_crop)
        phase_grid = to_target_grid(p_crop, prep_cfg.grid_size, prep_cfg.resize_to_grid)
        phase_sym = preprocess_phase(phase_grid, prep_cfg, already_flipped=True)

    return grid, phase_grid, phase_sym


def step_reconstruct_density(
    mode: ModeType,
    phase_sym: np.ndarray | None,
    grid: Grid2D,
    constants: PhysicsConstants,
    phys_cfg: PhysicsConfig,
    abel_cfg: AbelConfig,
    *,
    density_override_raw: np.ndarray | None = None,
    prep_cfg: PreprocessConfig | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float | None, float | None, float | None]:
    """Step 2: reconstruct plasma or neutral gas density (or align pre-loaded DM onto grid)."""
    if density_override_raw is not None and mode == "plasma_magnetic":
        assert prep_cfg is not None
        density = align_density_to_grid(density_override_raw, prep_cfg)
    else:
        assert phase_sym is not None, "phase_sym is required when density_override_raw is not provided."
        if mode == "gas_jet":
            assert phys_cfg.gladstone_dale_cm3 is not None
            density, _ = reconstruct_density_gas(
                phase_sym,
                grid=grid,
                wavelength_nm=phys_cfg.wavelength_nm,
                gladstone_dale_cm3=phys_cfg.gladstone_dale_cm3,
                abel_cfg=abel_cfg,
            )
        else:
            density, _ = reconstruct_density_plasma(
                phase_sym,
                grid=grid,
                constants=constants,
                abel_cfg=abel_cfg,
            )

    lin_d: np.ndarray | None = None
    n_tot = n_bef = n_aft = None
    if mode != "gas_jet":
        lin_d = compute_linear_density(density, grid)
        n_tot, n_bef, n_aft = compute_particle_counts(lin_d, grid)
    return density, lin_d, n_tot, n_bef, n_aft


def step_faraday_fft(
    shot_img: np.ndarray,
    ref_img: np.ndarray,
    faraday_cfg: FaradayConfig,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Step 3a: normalize brightness, 2D FFT low-pass filter, Malus inversion -> native angle."""
    if faraday_cfg.brightness_roi is not None:
        shot_norm, scale = normalize_brightness(shot_img, ref_img, roi=faraday_cfg.brightness_roi)
    else:
        shot_norm, scale = np.asarray(shot_img, dtype=np.float64), 1.0

    gamma = extract_gamma(
        shot_norm,
        ref_img,
        window_y=faraday_cfg.fft_window_y,
        window_z=faraday_cfg.fft_window_z,
        border_px=faraday_cfg.fft_border_px,
        border_mode=faraday_cfg.fft_border_mode,
        window_shape=faraday_cfg.fft_window_shape,
    )
    clipped_pct = 100.0 * float(np.mean(gamma <= 0.0))
    assert faraday_cfg.init_angle_deg is not None
    angle_native = gamma_to_angle(
        gamma,
        init_angle_deg=faraday_cfg.init_angle_deg,
        convention=faraday_cfg.analyzer_convention,
    )
    return shot_norm, gamma, scale, angle_native, clipped_pct


def step_align_angle(
    angle_native: np.ndarray,
    prep_cfg: PreprocessConfig,
    faraday_cfg: FaradayConfig,
    *,
    ref_height: int | None = None,
    apply_axis_crop: bool = True,
) -> tuple[np.ndarray, str | None]:
    """Step 3b: align angle array with Step 1 geometry (axis crop, flip_lr, grid, shift, sign)."""
    arr = np.asarray(angle_native, dtype=np.float64)
    warning: str | None = None

    if apply_axis_crop and prep_cfg.axis_px is not None:
        if (ref_height is None or arr.shape[0] == ref_height) and (0 < prep_cfg.axis_px < arr.shape[0]):
            arr, _ = crop_around_axis(arr, prep_cfg.axis_px)
        else:
            warning = (
                f"Faraday image height ({arr.shape[0]} px) differs from Step 1 reference height "
                f"({ref_height if ref_height is not None else 'N/A'} px) or axis_px={prep_cfg.axis_px} is out of bounds, "
                "so axis_px crop was skipped for the angle channel. Verify vertical alignment in Step 4."
            )

    if prep_cfg.flip_lr:
        arr = np.fliplr(arr)

    angle_raw = to_target_grid(arr, prep_cfg.grid_size, prep_cfg.resize_to_grid)
    if prep_cfg.axis_shift_px != 0:
        angle_raw = shift_vertical_zero_pad(angle_raw, prep_cfg.axis_shift_px)
    if faraday_cfg.z_shift_px != 0:
        angle_raw = shift_horizontal_zero_pad(angle_raw, faraday_cfg.z_shift_px)
    if faraday_cfg.invert_angle_sign:
        angle_raw = -angle_raw
    if faraday_cfg.clamp_positive_angle:
        angle_raw = np.maximum(angle_raw, 0.0)
    angle_raw = np.nan_to_num(angle_raw, nan=0.0, posinf=0.0, neginf=0.0)
    return angle_raw, warning


def step_faraday_prepare(
    angle_raw: np.ndarray,
    density_cm3: np.ndarray,
    faraday_cfg: FaradayConfig,
    density_threshold_cm3: float,
) -> tuple[np.ndarray, np.ndarray, PreparedAngle]:
    """Step 4: compute plasma mask/contour and prepare axis-corrected normalized Faraday angle."""
    plasma_mask = density_cm3 > density_threshold_cm3
    contour_mask = extract_mask_contour(plasma_mask)
    prepared = prepare_angle_for_abel(
        angle_raw,
        cfg=faraday_cfg,
        contour_mask=contour_mask,
        func_shift=density_cm3,
    )
    return plasma_mask, contour_mask, prepared


def step_reconstruct_bfield(
    prepared: PreparedAngle,
    density_cm3: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
    abel_cfg: AbelConfig,
    mag_cfg: MagneticConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 5: reconstruct azimuthal magnetic field B_φ [MG] with consistent radial normalization."""
    return reconstruct_bfield(
        prepared.angle_normalized,
        density_cm3=density_cm3,
        grid=grid,
        constants=constants,
        abel_cfg=abel_cfg,
        mag_cfg=mag_cfg,
        r_norm_px=prepared.r_norm_px,
    )


def step_compute_currents(
    b_field_mg: np.ndarray,
    density_cm3: np.ndarray,
    grid: Grid2D,
    constants: PhysicsConstants,
    mag_cfg: MagneticConfig,
    cur_cfg: CurrentsConfig,
) -> CurrentsResult:
    """Step 6: compute current densities, integral currents, magnetic energy, and Ampère check."""
    return compute_currents(
        b_field_mg=b_field_mg,
        density_cm3=density_cm3,
        grid=grid,
        constants=constants,
        mag_cfg=mag_cfg,
        cur_cfg=cur_cfg,
    )


def run_density_stage(
    cfg: PipelineConfig,
    phase_input: np.ndarray | None = None,
    density_input: np.ndarray | None = None,
    x_1d: np.ndarray | None = None,
    y_1d: np.ndarray | None = None,
) -> tuple[Grid2D, np.ndarray | None, np.ndarray | None, np.ndarray, dict[str, DensityVariantResult]]:
    """Run grid construction, phase preprocessing, and density reconstruction.

    Accepts either in-memory arrays (for synthetic benchmarks / GUI) or loads
    from `cfg.inputs`.
    """
    constants = PhysicsConstants(
        wavelength_nm=cfg.physics.wavelength_nm,
        use_legacy_constants=cfg.physics.use_legacy_constants,
    )
    grid_size = cfg.preprocess.grid_size

    if density_input is None and cfg.inputs.density_file and cfg.mode == "plasma_magnetic":
        loaded_d = load_array(cfg.inputs.resolve(cfg.inputs.density_file), fmt=cfg.inputs.density_format)
        density_input = loaded_d.data
        x_1d = loaded_d.x_1d
        y_1d = loaded_d.y_1d

    if phase_input is None and cfg.inputs.phase_file:
        loaded_p = load_array(cfg.inputs.resolve(cfg.inputs.phase_file), fmt=cfg.inputs.phase_format)
        phase_input = loaded_p.data
        if x_1d is None:
            x_1d = loaded_p.x_1d
            y_1d = loaded_p.y_1d

    ref_raw = phase_input if phase_input is not None else density_input
    assert ref_raw is not None, "Either phase or density input must be provided."

    raw_ny, raw_nz = ref_raw.shape
    cropped_ref, y_ratio = _crop_around_axis(ref_raw, cfg.preprocess.axis_px)

    # Adjust effective physics scale if cropped vertically around axis_px
    phys_eff = cfg.physics
    if y_ratio != 1.0 and cfg.physics.scale_y_um is not None:
        from dataclasses import replace

        phys_eff = replace(cfg.physics, scale_y_um=cfg.physics.scale_y_um * y_ratio)

    grid = build_grid(
        raw_shape=cropped_ref.shape,
        target_shape=(grid_size, grid_size),
        physics=phys_eff,
        x_1d=x_1d,
        y_1d=y_1d,
        resized=cfg.preprocess.resize_to_grid,
    )

    # If pre-reconstructed density was explicitly provided (plasma_magnetic mode)
    if density_input is not None:
        density_grid = align_density_to_grid(density_input, cfg.preprocess)
        phase_grid = None
        phase_sym = None
        if phase_input is not None:
            p_crop, _ = _crop_around_axis(phase_input, cfg.preprocess.axis_px)
            if cfg.preprocess.flip_lr:
                p_crop = np.fliplr(p_crop)
            phase_grid = _to_target_grid(p_crop, grid_size, cfg.preprocess.resize_to_grid)
            phase_sym = preprocess_phase(phase_grid, cfg.preprocess, already_flipped=True)
        return grid, phase_grid, phase_sym, density_grid, {}

    # Otherwise reconstruct density from IDEA phase
    assert phase_input is not None
    p_crop, _ = _crop_around_axis(phase_input, cfg.preprocess.axis_px)
    if cfg.preprocess.flip_lr:
        p_crop = np.fliplr(p_crop)
    phase_grid = _to_target_grid(p_crop, grid_size, cfg.preprocess.resize_to_grid)

    halves = list(cfg.preprocess.compute_halves) if cfg.preprocess.compute_halves else [cfg.preprocess.symmetry_half]
    variants: dict[str, DensityVariantResult] = {}

    for half_mode in halves:
        p_sym = preprocess_phase(phase_grid, cfg.preprocess, symmetry_override=half_mode, already_flipped=True)
        if cfg.mode == "gas_jet":
            assert cfg.physics.gladstone_dale_cm3 is not None
            dens, _ = reconstruct_density_gas(
                p_sym,
                grid=grid,
                wavelength_nm=cfg.physics.wavelength_nm,
                gladstone_dale_cm3=cfg.physics.gladstone_dale_cm3,
                abel_cfg=cfg.abel,
            )
            variants[half_mode] = DensityVariantResult(half=half_mode, phase_sym=p_sym, density_cm3=dens)
        else:
            dens, _ = reconstruct_density_plasma(p_sym, grid=grid, constants=constants, abel_cfg=cfg.abel)
            lin_d = compute_linear_density(dens, grid)
            n_tot, n_bef, n_aft = compute_particle_counts(lin_d, grid)
            variants[half_mode] = DensityVariantResult(
                half=half_mode,
                phase_sym=p_sym,
                density_cm3=dens,
                linear_density_cm1=lin_d,
                total_particles=n_tot,
                particles_before_tcc=n_bef,
                particles_after_tcc=n_aft,
            )

    primary_key = cfg.preprocess.symmetry_half if cfg.preprocess.symmetry_half in variants else halves[0]
    primary = variants[primary_key]
    return grid, phase_grid, primary.phase_sym, primary.density_cm3, variants


def run_pipeline(
    cfg: PipelineConfig,
    *,
    phase_override: np.ndarray | None = None,
    density_override: np.ndarray | None = None,
    shot_image_override: np.ndarray | None = None,
    ref_image_override: np.ndarray | None = None,
    angle_override: np.ndarray | None = None,
) -> PipelineResult:
    """Execute the full configured pipeline and return a structured `PipelineResult`.

    Optional `*_override` arrays allow programmatic, synthetic-benchmark, and GUI
    callers to pass in-memory NumPy arrays directly without touching disk.
    """
    has_overrides = any(
        x is not None
        for x in (phase_override, density_override, shot_image_override, ref_image_override, angle_override)
    )
    cfg.validate(has_in_memory_inputs=has_overrides)
    constants = PhysicsConstants(
        wavelength_nm=cfg.physics.wavelength_nm,
        use_legacy_constants=cfg.physics.use_legacy_constants,
    )

    grid, phase_raw, phase_sym, density, variants = run_density_stage(
        cfg,
        phase_input=phase_override,
        density_input=density_override,
    )

    lin_d = None
    n_tot = n_bef = n_aft = None
    if cfg.mode != "gas_jet":
        lin_d = compute_linear_density(density, grid)
        n_tot, n_bef, n_aft = compute_particle_counts(lin_d, grid)

    result = PipelineResult(
        config=cfg,
        grid=grid,
        constants=constants,
        phase_raw=phase_raw,
        phase_sym=phase_sym,
        density_cm3=density,
        linear_density_cm1=lin_d,
        total_particles=n_tot,
        particles_before_tcc=n_bef,
        particles_after_tcc=n_aft,
        density_variants=variants,
    )

    if cfg.mode in ("plasma_density", "gas_jet"):
        return result

    # --- plasma_magnetic stage: Faraday angle -> B-field -> Currents ---
    grid_size = cfg.preprocess.grid_size
    ref_height = (
        phase_override.shape[0]
        if phase_override is not None
        else (density_override.shape[0] if density_override is not None else None)
    )
    align_warning: str | None = None

    if angle_override is not None:
        angle_raw, align_warning = step_align_angle(
            angle_override,
            cfg.preprocess,
            cfg.faraday,
            ref_height=ref_height,
            apply_axis_crop=False,
        )
    elif cfg.inputs.angle_source == "interferogram":
        shot_img = (
            shot_image_override
            if shot_image_override is not None
            else load_image(cfg.inputs.resolve(cfg.inputs.shot_image))
        )
        ref_img = (
            ref_image_override
            if ref_image_override is not None
            else load_image(cfg.inputs.resolve(cfg.inputs.ref_image))
        )
        shot_norm, gamma, scale, angle_native, clipped_pct = step_faraday_fft(shot_img, ref_img, cfg.faraday)
        angle_raw, align_warning = step_align_angle(
            angle_native,
            cfg.preprocess,
            cfg.faraday,
            ref_height=ref_height,
            apply_axis_crop=True,
        )
        result.shot_image = shot_norm
        result.ref_image = ref_img
        result.brightness_scale = scale
        result.gamma = to_target_grid(gamma, grid_size, cfg.preprocess.resize_to_grid)
        result.gamma_clipped_pct = clipped_pct
    else:
        loaded_a = load_array(cfg.inputs.resolve(cfg.inputs.angle_file), fmt=cfg.inputs.angle_format)
        angle_raw, align_warning = step_align_angle(
            loaded_a.data,
            cfg.preprocess,
            cfg.faraday,
            ref_height=ref_height,
            apply_axis_crop=False,
        )

    faraday_eff = cfg.faraday
    if faraday_eff.antisymmetric_input is None:
        faraday_eff = replace(
            faraday_eff,
            antisymmetric_input=(cfg.inputs.angle_source == "interferogram"),
        )

    plasma_mask, contour_mask, prepared = step_faraday_prepare(
        angle_raw,
        density_cm3=density,
        faraday_cfg=faraday_eff,
        density_threshold_cm3=cfg.magnetic.density_threshold_cm3,
    )

    b_masked, b_unmasked, ang_abel = step_reconstruct_bfield(
        prepared,
        density_cm3=density,
        grid=grid,
        constants=constants,
        abel_cfg=cfg.abel,
        mag_cfg=cfg.magnetic,
    )

    result.angle_raw = angle_raw
    result.angle_alignment_warning = align_warning
    result.prepared_angle = prepared
    result.angle_abel_like_dens = ang_abel
    result.plasma_mask = plasma_mask
    result.contour_mask = contour_mask
    result.b_field_mg = b_masked
    result.b_field_unmasked_mg = b_unmasked

    if cfg.currents.enabled:
        result.currents = step_compute_currents(
            b_field_mg=b_masked,
            density_cm3=density,
            grid=grid,
            constants=constants,
            mag_cfg=cfg.magnetic,
            cur_cfg=cfg.currents,
        )

    return result


def export_results(result: PipelineResult, output_dir: str | Path | None = None) -> list[Path]:
    """Save numeric arrays (`.npz` and optionally legacy 3-column `.dat`) to disk."""
    cfg = result.config
    out_dir = Path(output_dir or cfg.outputs.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = cfg.shot.label if cfg.shot.shot_id else cfg.name
    written: list[Path] = []

    if cfg.outputs.save_npz:
        payload: dict[str, np.ndarray] = {
            "z_um": result.grid.z_um,
            "r_um": result.grid.r_um,
            "r_pos_um": result.grid.r_pos_um,
        }
        if result.phase_sym is not None:
            payload["phase_sym"] = result.phase_sym
        if result.density_cm3 is not None:
            payload["density_cm3"] = result.density_cm3
        if result.linear_density_cm1 is not None:
            payload["linear_density_cm1"] = result.linear_density_cm1
        if result.angle_raw is not None:
            payload["angle_raw"] = result.angle_raw
        if result.prepared_angle is not None:
            payload["angle_modified"] = result.prepared_angle.angle_modified
            payload["angle_normalized"] = result.prepared_angle.angle_normalized
        if result.b_field_mg is not None:
            payload["b_field_mg"] = result.b_field_mg
        if result.currents is not None:
            payload["jz"] = result.currents.jz_masked
            payload["jr"] = result.currents.jr_masked
            payload["i_z_dir"] = result.currents.i_z_dir
            payload["i_z_ret"] = result.currents.i_z_ret
            payload["i_r_dir"] = result.currents.i_r_dir
            payload["i_r_ret"] = result.currents.i_r_ret
            payload["energy_slices_j"] = result.currents.energy_slices_j
            if result.currents.b_from_current_mg is not None:
                payload["b_from_current_mg"] = result.currents.b_from_current_mg
        for key, var in result.density_variants.items():
            payload[f"density_{key}_cm3"] = var.density_cm3
        npz_path = out_dir / f"{prefix}_results.npz"
        np.savez_compressed(npz_path, **payload)
        written.append(npz_path)

    if cfg.outputs.save_xyz_dat:
        z_um, r_um = result.grid.z_um, result.grid.r_um
        if result.density_cm3 is not None:
            written.append(save_xyz_dat(out_dir / f"{prefix}_Density.dat", result.density_cm3, z_um, r_um))
        if result.b_field_mg is not None:
            written.append(save_xyz_dat(out_dir / f"{prefix}_Field.dat", result.b_field_mg, z_um, r_um))
        if result.currents is not None:
            written.append(save_xyz_dat(out_dir / f"{prefix}_CurrDens_Z.dat", result.currents.jz_masked, z_um, r_um))
            written.append(save_xyz_dat(out_dir / f"{prefix}_CurrDens_R.dat", result.currents.jr_masked, z_um, r_um))

    return written
