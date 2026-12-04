"""Typed configuration schema with strict mode-aware validation.

Supports three explicit diagnostic modes so every run clearly defines what
inputs are expected and what physical outputs will be produced:
  - "plasma_magnetic": full complex interferometry (n_e, φ, B_φ, j_z, j_r, I, E_B)
  - "plasma_density":  plasma electron density interferometry (n_e, N_e, electron count)
  - "gas_jet":         neutral gas-jet interferometry via Gladstone-Dale constant
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal
import yaml


ModeType = Literal["plasma_magnetic", "plasma_density", "gas_jet"]
ArrayFormatType = Literal["auto", "2d_txt", "xyz_dat"]
AngleSourceType = Literal["interferogram", "file"]
AnalyzerConventionType = Literal["crossed_plus", "crossed_minus", "parallel"]
SymmetryHalfType = Literal["up", "down", "mean", "none"]
AbelMethodType = Literal["step", "linear_mod", "gegenbauer", "gradient"]
AxisCorrectionType = Literal[
    "none", "uniform", "exponential", "gauss", "smooth_rectangle", "line_zero", "phase_power"
]
ScaleType = Literal["log", "lin"]


@dataclass
class ShotMetaConfig:
    """Optional shot metadata (can be populated automatically from pals_shots.yaml)."""

    shot_id: str = ""
    frame: int | None = None
    catalog_path: str | None = None
    delay_ps: float | None = None
    energy_j: float | None = None
    year: int | None = None

    @property
    def label(self) -> str:
        if self.shot_id and self.frame is not None:
            return f"{self.shot_id}_{self.frame}"
        return self.shot_id or "run"


@dataclass
class InputsConfig:
    """Explicit specification of input data files."""

    base_dir: str = "."
    # Phase from IDEA (required for plasma_density and gas_jet; optional for plasma_magnetic if density_file is given)
    phase_file: str | None = None
    phase_format: ArrayFormatType = "auto"

    # Optional pre-reconstructed density (e.g. 52991_1_DM.dat) for plasma_magnetic
    density_file: str | None = None
    density_format: ArrayFormatType = "auto"

    # Faraday rotation input (used only in plasma_magnetic mode)
    angle_source: AngleSourceType = "interferogram"
    shot_image: str | None = None
    ref_image: str | None = None
    angle_file: str | None = None
    angle_format: ArrayFormatType = "auto"

    def resolve(self, rel_or_abs: str | None) -> Path | None:
        if rel_or_abs is None:
            return None
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (Path(self.base_dir) / p).resolve()


@dataclass
class PhysicsConfig:
    """Physical setup parameters for a specific experiment."""

    wavelength_nm: float = 808.0
    # Spatial calibration: specify either pixel_size_um (square pixels) or pixel_size_y_um / pixel_size_z_um,
    # OR total frame extent scale_y_um / scale_z_um (used in VEGA/Salamanca shots).
    pixel_size_um: float | None = 3.66
    pixel_size_y_um: float | None = None
    pixel_size_z_um: float | None = None
    scale_y_um: float | None = None
    scale_z_um: float | None = None
    # Optional target-chamber-center offset along z (in original pixels, e.g. VEGA shot 134)
    tcc_z_px: int | None = None
    # Neutral gas Gladstone-Dale constant K_GD [cm^3] (required when mode == "gas_jet")
    # In legacy MSU gas-jet script: K_GD = 0.16 / (0.15e23) ≈ 1.0667e-23 cm^3
    gladstone_dale_cm3: float | None = None
    gas_species: str = ""
    use_legacy_constants: bool = False


@dataclass
class PreprocessConfig:
    """Phase and geometry preprocessing parameters."""

    grid_size: int = 1024
    # If True, resize input to (grid_size, grid_size); if False, pad/crop around axis
    resize_to_grid: bool = True
    # Flip horizontally if plasma expands right-to-left
    flip_lr: bool = False
    # Negate phase if IDEA exported negative fringe shifts
    invert_phase_sign: bool = False
    auto_flip_phase_sign: bool = False
    # Background ROI [y0, y1, z0, z1] in grid coordinates (or None to skip background subtraction)
    background_roi: list[int] | None = None
    # Clamp negative phase values to 0 after background subtraction
    clamp_negative_phase: bool = True
    phase_floor: float = 0.0
    # Zero out columns [:zero_z_before] or [zero_z_after:] and rows [:zero_y_before] or [zero_y_after:]
    zero_z_before: int | None = None
    zero_z_after: int | None = None
    zero_y_before: int | None = None
    zero_y_after: int | None = None
    # Box-blur kernel size (applied blur_passes times); 0 or 1 disables blurring
    blur_kernel: int = 0
    blur_passes: int = 1
    # Symmetry axis in original pixels (before resize) or shift in grid pixels
    axis_px: int | None = None
    axis_shift_px: int = 0
    # Which half(s) to symmetrize for density reconstruction:
    #   "up", "down", "mean", or "none" (already symmetrized)
    symmetry_half: SymmetryHalfType = "none"
    # For plasma_density / gas_jet: optionally evaluate multiple halves in one run
    compute_halves: list[SymmetryHalfType] = field(default_factory=list)
    # Deprecated: half-pixel vs integer-pixel alignment is now handled automatically inside abel_invert_2d.
    subpixel_align: bool = False


@dataclass
class FaradayConfig:
    """Faraday rotation extraction and preparation before Abel inversion."""

    init_angle_deg: float | None = None
    analyzer_convention: AnalyzerConventionType = "crossed_plus"
    # Background normalization ROI [y0, y1, z0, z1] for balancing shot vs ref brightness
    brightness_roi: list[int] | None = field(default_factory=lambda: [0, 100, 100, 150])
    # 2D FFT low-pass filter half-window sizes (in Fourier pixels)
    fft_window_y: int = 100
    fft_window_z: int = 40
    fft_window_shape: Literal["rect", "tukey", "hann", "gaussian"] = "rect"
    fft_border_px: int = 300
    fft_border_mode: Literal["zero", "mirror"] = "zero"
    # Sign & post-processing of angle array
    invert_angle_sign: bool = False
    clamp_positive_angle: bool = False
    # Horizontal Z shift [px] on the working grid (+z right, -z left) to align cropped Faraday maps with phase/density
    z_shift_px: int = 0
    # Symmetry half used to build S(y) = φ(y) / (y / R): "up" (Sleft) or "down" (Sright)
    part: Literal["up", "down", "both"] = "down"
    axis_correction: AxisCorrectionType = "exponential"
    exp_coeff: float = 50.0
    gauss_sigma_px: float = 5.0
    line_half_width_px: int = 10
    ignore_border: bool = True
    # If angle_file is already pre-corrected / symmetrized (e.g. _Angle_Modified.dat), skip axis shift
    already_symmetric: bool = False
    # True when input angle is antisymmetric across y=0 (standard for FFT-extracted interferograms);
    # None auto-selects True for angle_source="interferogram" and False for pre-mirrored angle_file.
    antisymmetric_input: bool | None = None


@dataclass
class AbelConfig:
    """Abel inversion settings."""

    method: AbelMethodType = "linear_mod"
    # Magnetic Abel inversion can optionally use a different scheme (e.g. "step" as in UsingAddSiftodd11)
    magnetic_method: AbelMethodType | None = None
    # Column range [z_start, z_end] in grid pixels (None -> full width)
    z_start: int = 0
    z_end: int | None = None
    # Radial boundary mode: "border" (full half-height) or "absolute" (threshold-based)
    boundary_mode: Literal["border", "absolute"] = "border"
    boundary_threshold: float = 0.1
    gegenbauer_order: int = 18
    auto_subpixel: bool = True
    density_blur_kernel: int = 0
    angle_abel_blur_kernel: int = 0


@dataclass
class MagneticConfig:
    """Magnetic field reconstruction and masking parameters."""

    density_threshold_cm3: float = 1.0e18
    ignore_border: bool = True
    negate_b_for_currents: bool = False
    # Filter non-positive B_φ values (as done for log-scale plots)
    clamp_positive_b: bool = False


@dataclass
class CurrentsConfig:
    """Current density, integral current, and magnetic energy settings."""

    enabled: bool = True
    # Flip sign to represent electron flow direction instead of conventional current
    electron_direction: bool = True
    # Apply physical relativistic current limit |j| < e * n_e * c
    apply_nec_limit: bool = True
    mask_density_threshold_cm3: float | None = None
    cylinder_diameters_um: list[float] = field(default_factory=lambda: [300.0, 500.0, 1000.0])
    verify_circulation: bool = True


@dataclass
class OutputsConfig:
    """Output directory, data export, and plotting options."""

    output_dir: str = "outputs/default"
    save_plots: bool = True
    save_npz: bool = True
    save_xyz_dat: bool = False
    plot_scale: ScaleType = "log"
    z_axis_limit_um: float | None = None
    r_axis_limit_um: float | None = None
    dpi: int = 300
    b_vmax_mg: float | None = None
    density_vmin_cm3: float = 1.0e16
    density_vmax_cm3: float | None = None


@dataclass
class PipelineConfig:
    """Top-level configuration for a single complex-interferometry run."""

    mode: ModeType = "plasma_magnetic"
    name: str = "experiment"
    shot: ShotMetaConfig = field(default_factory=ShotMetaConfig)
    inputs: InputsConfig = field(default_factory=InputsConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    faraday: FaradayConfig = field(default_factory=FaradayConfig)
    abel: AbelConfig = field(default_factory=AbelConfig)
    magnetic: MagneticConfig = field(default_factory=MagneticConfig)
    currents: CurrentsConfig = field(default_factory=CurrentsConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)

    def validate(self, *, has_in_memory_inputs: bool = False) -> list[str]:
        """Validate configuration strictly for the declared mode.

        Raises ValueError with clear, actionable diagnostics if required inputs
        or physical parameters are missing or inconsistent.
        Returns a list of non-fatal warnings.
        """
        errors: list[str] = []
        warnings: list[str] = []

        if self.mode not in ("plasma_magnetic", "plasma_density", "gas_jet"):
            errors.append(
                f"Unknown mode '{self.mode}'. Expected one of: plasma_magnetic, plasma_density, gas_jet."
            )

        if self.physics.wavelength_nm <= 0:
            errors.append(f"physics.wavelength_nm must be positive, got {self.physics.wavelength_nm}.")

        has_scale = any(
            v is not None
            for v in (
                self.physics.pixel_size_um,
                self.physics.pixel_size_y_um,
                self.physics.scale_y_um,
            )
        )
        if not has_scale:
            errors.append(
                "Spatial calibration is required: set physics.pixel_size_um, "
                "physics.pixel_size_y_um/z_um, or physics.scale_y_um/z_um."
            )

        if self.mode == "gas_jet":
            if self.physics.gladstone_dale_cm3 is None or self.physics.gladstone_dale_cm3 <= 0:
                errors.append(
                    "mode='gas_jet' requires a positive physics.gladstone_dale_cm3 "
                    "(Gladstone-Dale constant K_GD in cm^3, e.g. 1.0667e-23)."
                )
            if not has_in_memory_inputs and not self.inputs.phase_file:
                errors.append("mode='gas_jet' requires inputs.phase_file (unwrapped IDEA phase).")
            if self.inputs.angle_file or self.inputs.shot_image:
                warnings.append(
                    "mode='gas_jet' ignores Faraday/interferogram angle inputs and computes gas density only."
                )

        elif self.mode == "plasma_density":
            if not has_in_memory_inputs and not self.inputs.phase_file:
                errors.append("mode='plasma_density' requires inputs.phase_file (unwrapped IDEA phase).")

        elif self.mode == "plasma_magnetic":
            if not has_in_memory_inputs:
                if not self.inputs.phase_file and not self.inputs.density_file:
                    errors.append(
                        "mode='plasma_magnetic' requires either inputs.phase_file (from IDEA) "
                        "or inputs.density_file (pre-reconstructed electron density)."
                    )
                if self.inputs.angle_source == "interferogram":
                    if not self.inputs.shot_image or not self.inputs.ref_image:
                        errors.append(
                            "angle_source='interferogram' requires both inputs.shot_image and inputs.ref_image."
                        )
                    if self.faraday.init_angle_deg is None:
                        errors.append(
                            "angle_source='interferogram' requires faraday.init_angle_deg "
                            "(or shot catalog entry with initial analyzer angle)."
                        )
                elif self.inputs.angle_source == "file":
                    if not self.inputs.angle_file:
                        errors.append("angle_source='file' requires inputs.angle_file.")
                else:
                    errors.append(
                        f"Unknown inputs.angle_source '{self.inputs.angle_source}'. "
                        "Expected 'interferogram' or 'file'."
                    )

        if self.preprocess.grid_size < 32 or self.preprocess.grid_size % 2 != 0:
            errors.append(
                f"preprocess.grid_size must be an even integer >= 32, got {self.preprocess.grid_size}."
            )

        if errors:
            bullet_list = "\n  - ".join(errors)
            raise ValueError(f"Invalid configuration for mode='{self.mode}':\n  - {bullet_list}")

        return warnings

    def describe_contract(self) -> str:
        """Human-readable summary of inputs, physical parameters, and expected outputs."""
        lines = [
            f"Run: {self.name} | Mode: {self.mode}",
            f"  Physics: λ = {self.physics.wavelength_nm} nm, "
            f"pixel_size_um = {self.physics.pixel_size_um}, "
            f"scale_um = ({self.physics.scale_y_um}, {self.physics.scale_z_um})",
        ]
        if self.mode == "gas_jet":
            lines.append(
                f"  Gas: species='{self.physics.gas_species or 'unspecified'}', "
                f"K_GD = {self.physics.gladstone_dale_cm3:.4e} cm^3"
            )
            lines.append(f"  Inputs: phase='{self.inputs.phase_file}'")
            lines.append("  Outputs: neutral gas density n_gas(r, z) [cm^-3] + phase plots")
        elif self.mode == "plasma_density":
            lines.append(f"  Inputs: phase='{self.inputs.phase_file}'")
            lines.append("  Outputs: electron density n_e(r, z) [cm^-3], linear density N_e(z) [cm^-1], N_total")
        else:
            src_dens = (
                f"density='{self.inputs.density_file}'"
                if self.inputs.density_file
                else f"phase='{self.inputs.phase_file}'"
            )
            if self.inputs.angle_source == "interferogram":
                src_ang = (
                    f"interferograms=('{self.inputs.shot_image}', '{self.inputs.ref_image}'), "
                    f"φ0={self.faraday.init_angle_deg}°"
                )
            else:
                src_ang = f"angle_file='{self.inputs.angle_file}'"
            lines.append(f"  Inputs: {src_dens}; {src_ang}")
            out_desc = "n_e(r, z), φ(y, z), B_φ(r, z)"
            if self.currents.enabled:
                out_desc += ", j_z/j_r, I_z/I_r, E_B"
            lines.append(f"  Outputs: {out_desc}")
        lines.append(f"  Output dir: {self.outputs.output_dir}")
        return "\n".join(lines)


def _coerce_value(val: Any, type_str: str) -> Any:
    """Coerce YAML-1.1 scientific notation strings (e.g. '1e18') into numeric types."""
    if val is None:
        return None
    if isinstance(val, str):
        if "float" in type_str and "str" not in type_str:
            return float(val)
        if "int" in type_str and "str" not in type_str and "float" not in type_str:
            return int(val)
    if isinstance(val, list):
        if "list[float]" in type_str:
            return [float(x) for x in val]
        if "list[int]" in type_str:
            return [int(x) for x in val]
    return val


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    field_map = {f.name: str(f.type) for f in fields(cls)}
    unknown = set(data.keys()) - set(field_map.keys())
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    coerced = {k: _coerce_value(v, field_map[k]) for k, v in data.items()}
    return cls(**coerced)


def apply_shot_catalog(cfg: PipelineConfig, config_dir: Path | None = None) -> PipelineConfig:
    """Populate missing shot metadata / init_angle / z_limit from a PALS shot catalog YAML."""
    if not cfg.shot.catalog_path or not cfg.shot.shot_id:
        return cfg

    cat_path = Path(cfg.shot.catalog_path)
    if not cat_path.is_absolute() and config_dir is not None:
        cat_path = (config_dir / cat_path).resolve()
    if not cat_path.exists():
        raise FileNotFoundError(f"Shot catalog not found: {cat_path}")

    with cat_path.open("r", encoding="utf-8") as fh:
        catalog = yaml.safe_load(fh) or {}

    shots = catalog.get("shots", {})
    key = str(cfg.shot.shot_id)
    if key not in shots:
        raise KeyError(f"Shot '{key}' not found in catalog {cat_path}")

    entry = shots[key]
    year = int(entry["year"])
    year_delays = catalog.get("frame_delays_ps", {}).get(year, catalog.get("frame_delays_ps", {}).get(str(year), {}))
    d12 = float(year_delays.get("d12", 0.0))
    d23 = float(year_delays.get("d23", 0.0))

    if cfg.shot.year is None:
        cfg.shot.year = year
    if cfg.shot.energy_j is None and "energy_j" in entry:
        cfg.shot.energy_j = float(entry["energy_j"])

    frame = cfg.shot.frame or 1
    if cfg.shot.delay_ps is None and "delay_ps" in entry:
        base_delay = float(entry["delay_ps"])
        offset = {1: 0.0, 2: d12, 3: d12 + d23}.get(frame, 0.0)
        cfg.shot.delay_ps = base_delay + offset

    if cfg.faraday.init_angle_deg is None and "init_angles_deg" in entry:
        angles = entry["init_angles_deg"]
        if 1 <= frame <= len(angles):
            cfg.faraday.init_angle_deg = float(angles[frame - 1])

    if cfg.outputs.z_axis_limit_um is None and "z_limit_um" in entry:
        cfg.outputs.z_axis_limit_um = float(entry["z_limit_um"])

    return cfg


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a PipelineConfig from a YAML file."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    top_valid = {f.name for f in fields(PipelineConfig)}
    unknown = set(raw.keys()) - top_valid
    if unknown:
        raise ValueError(f"Unknown top-level config keys in {cfg_path}: {sorted(unknown)}")

    cfg = PipelineConfig(
        mode=raw.get("mode", "plasma_magnetic"),
        name=raw.get("name", cfg_path.stem),
        shot=_merge_dataclass(ShotMetaConfig, raw.get("shot")),
        inputs=_merge_dataclass(InputsConfig, raw.get("inputs")),
        physics=_merge_dataclass(PhysicsConfig, raw.get("physics")),
        preprocess=_merge_dataclass(PreprocessConfig, raw.get("preprocess")),
        faraday=_merge_dataclass(FaradayConfig, raw.get("faraday")),
        abel=_merge_dataclass(AbelConfig, raw.get("abel")),
        magnetic=_merge_dataclass(MagneticConfig, raw.get("magnetic")),
        currents=_merge_dataclass(CurrentsConfig, raw.get("currents")),
        outputs=_merge_dataclass(OutputsConfig, raw.get("outputs")),
    )
    apply_shot_catalog(cfg, config_dir=cfg_path.parent)
    cfg.validate()
    return cfg
