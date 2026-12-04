"""Interactive step-by-step Streamlit GUI for complex interferometry diagnostics.

Launch via:
    complex-interf gui
or:
    streamlit run src/complex_interf/gui.py

Auto-saving is disabled: figures, numeric arrays (.npz/.dat), and YAML configs
are exported only when the user explicitly clicks a download or save button.
"""

from __future__ import annotations

from dataclasses import asdict
import io
from pathlib import Path
import tempfile
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.figure import Figure
import numpy as np
import streamlit as st
import yaml

from complex_interf.config import (
    AbelConfig,
    CurrentsConfig,
    FaradayConfig,
    InputsConfig,
    MagneticConfig,
    OutputsConfig,
    PhysicsConfig,
    PipelineConfig,
    PreprocessConfig,
    ShotMetaConfig,
)
from complex_interf.constants import PhysicsConstants
from complex_interf.faraday import PreparedAngle, compute_fft_log_spectrum
from complex_interf.grid import Grid2D
from complex_interf.io import load_array, load_image
from complex_interf.physics import compute_linear_density, preprocess_phase
from complex_interf.pipeline import (
    PipelineResult,
    align_density_to_grid,
    export_results,
    step_align_angle,
    step_build_grid_and_phase,
    step_compute_currents,
    step_faraday_fft,
    step_faraday_prepare,
    step_reconstruct_bfield,
    step_reconstruct_density,
)
from complex_interf.plotting import (
    PLASMA_CMAP,
    plot_2d_field,
    plot_current_vectors,
    plot_currents_1d,
    save_all_plots,
)
from complex_interf.synthetic import compare_fields, generate_synthetic_benchmark


st.set_page_config(
    page_title="Complex Interferometry Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


ABEL_METHOD_LABELS = {
    "linear_mod": "linear_mod — Piecewise-linear / log-weighted (legacy #2)",
    "step": "step — Piecewise-constant annular shells (legacy #1)",
    "gegenbauer": "gegenbauer — Even Gegenbauer polynomial fit (legacy #3)",
    "gradient": "gradient — Direct dS/dy integral (legacy #4)",
}

ABEL_HELP = (
    "• linear_mod (legacy method=2): piecewise-linear radial shells with log weights; higher accuracy on smooth profiles.\n"
    "• step (legacy method=1): piecewise-constant annular shells; fast and numerically robust.\n"
    "• gegenbauer (legacy method=3): expands profile in even Gegenbauer polynomials; naturally smooths noisy data.\n"
    "• gradient (legacy method=4): direct numerical integration of the classical Abel formula "
    "f(r) = -(1/π) ∫ (dS/dy) / sqrt(y² - r²) dy."
)

AXIS_CORR_HELP = (
    "Removes spurious non-zero Faraday angle φ(y=0) ≠ 0 on the symmetry axis before dividing by |y|/R:\n"
    "• exponential: localized exponential decay around y=0 (recommended in Phys. Plasmas 28, 102110 for FFT ringing).\n"
    "• uniform: subtracts a global constant background across the whole frame.\n"
    "• gauss / smooth_rectangle: localized smooth subtraction near y=0.\n"
    "• line_zero: replaces the central band ±w with a linear ramp passing through 0 at y=0.\n"
    "• phase_power: scales subtraction by (n_e / n_e(0))^16.\n"
    "• none: no axis offset subtraction."
)


# ---------------------------------------------------------------------------
# Strictly bounded cached loaders & pipeline step wrappers
# (max_entries caps RAM across sequential runs; every upstream array/parameter
#  is passed explicitly so changing any earlier step invalidates downstream cache)
# ---------------------------------------------------------------------------

def _file_mtime(path_str: str) -> float:
    try:
        return Path(path_str).stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(max_entries=3, show_spinner="Loading array...")
def _load_array_from_path(path_str: str, mtime: float, fmt: str = "auto") -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    del mtime  # Included solely to invalidate cache if file changes on disk
    loaded = load_array(path_str, fmt=fmt)  # type: ignore[arg-type]
    return loaded.data, loaded.x_1d, loaded.y_1d


@st.cache_data(max_entries=3, show_spinner="Loading uploaded file...")
def _load_array_from_bytes(name: str, raw: bytes, fmt: str = "auto") -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    suffix = Path(name).suffix or ".dat"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{suffix}"
        tmp_path.write_bytes(raw)
        loaded = load_array(tmp_path, fmt=fmt)  # type: ignore[arg-type]
    return loaded.data, loaded.x_1d, loaded.y_1d


@st.cache_data(max_entries=3, show_spinner="Loading image...")
def _load_image_from_path(path_str: str, mtime: float) -> np.ndarray:
    del mtime
    return load_image(path_str)


@st.cache_data(max_entries=3, show_spinner="Loading uploaded image...")
def _load_image_from_bytes(name: str, raw: bytes) -> np.ndarray:
    suffix = Path(name).suffix or ".tif"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"upload{suffix}"
        tmp_path.write_bytes(raw)
        return load_image(tmp_path)


@st.cache_data(max_entries=2, show_spinner="Generating synthetic benchmark...")
def _make_synthetic(
    grid_size: int,
    wavelength_nm: float,
    pixel_size_um: float,
    ne_peak: float,
    b_peak: float,
    init_angle_deg: float,
    carrier_freq_z: float,
    noise_level: float,
    convention: str,
):
    return generate_synthetic_benchmark(
        grid_size=grid_size,
        wavelength_nm=wavelength_nm,
        pixel_size_um=pixel_size_um,
        ne_peak_cm3=ne_peak,
        b_peak_mg=b_peak,
        init_angle_deg=init_angle_deg,
        carrier_freq_z=carrier_freq_z,
        noise_level=noise_level,
        convention=convention,
    )


@st.cache_data(max_entries=2, show_spinner=False)
def _load_pals_catalog(path_str: str, mtime: float) -> dict[str, Any]:
    del mtime
    p = Path(path_str)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@st.cache_data(max_entries=3, show_spinner="Reconstructing density (Abel)...")
def _cached_density(
    mode: str,
    phase_sym: np.ndarray | None,
    grid_tuple: tuple[int, int, float, float, float],
    wavelength_nm: float,
    gladstone_dale_cm3: float | None,
    abel_tuple: tuple[str, str, float, int, int, bool],
    density_override_raw: np.ndarray | None,
    prep_geom_tuple: tuple[int | None, int, bool, bool, int],
) -> tuple[np.ndarray, np.ndarray | None, float | None, float | None, float | None]:
    grid = Grid2D(*grid_tuple)
    constants = PhysicsConstants(wavelength_nm=wavelength_nm)
    phys_cfg = PhysicsConfig(wavelength_nm=wavelength_nm, gladstone_dale_cm3=gladstone_dale_cm3)
    abel_cfg = AbelConfig(
        method=abel_tuple[0],  # type: ignore[arg-type]
        boundary_mode=abel_tuple[1],  # type: ignore[arg-type]
        boundary_threshold=abel_tuple[2],
        gegenbauer_order=abel_tuple[3],
        density_blur_kernel=abel_tuple[4],
        auto_subpixel=abel_tuple[5],
    )
    prep_cfg = PreprocessConfig(
        axis_px=prep_geom_tuple[0],
        grid_size=prep_geom_tuple[1],
        resize_to_grid=prep_geom_tuple[2],
        flip_lr=prep_geom_tuple[3],
        axis_shift_px=prep_geom_tuple[4],
    )
    return step_reconstruct_density(
        mode=mode,  # type: ignore[arg-type]
        phase_sym=phase_sym,
        grid=grid,
        constants=constants,
        phys_cfg=phys_cfg,
        abel_cfg=abel_cfg,
        density_override_raw=density_override_raw,
        prep_cfg=prep_cfg,
    )


@st.cache_data(max_entries=2, show_spinner="Running 2D FFT Faraday extraction...")
def _cached_faraday_fft(
    shot_img: np.ndarray,
    ref_img: np.ndarray,
    init_angle_deg: float,
    convention: str,
    bright_roi_tuple: tuple[int, int, int, int] | None,
    fft_wy: int,
    fft_wz: int,
    fft_window_shape: str,
    fft_border_px: int,
    fft_border_mode: str,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    fcfg = FaradayConfig(
        init_angle_deg=init_angle_deg,
        analyzer_convention=convention,  # type: ignore[arg-type]
        brightness_roi=list(bright_roi_tuple) if bright_roi_tuple is not None else None,
        fft_window_y=fft_wy,
        fft_window_z=fft_wz,
        fft_window_shape=fft_window_shape,  # type: ignore[arg-type]
        fft_border_px=fft_border_px,
        fft_border_mode=fft_border_mode,  # type: ignore[arg-type]
    )
    return step_faraday_fft(shot_img, ref_img, fcfg)


@st.cache_data(max_entries=2, show_spinner=False)
def _cached_fft_spectrum(shot_norm: np.ndarray, border_px: int, border_mode: str) -> np.ndarray:
    return compute_fft_log_spectrum(shot_norm, border_px=border_px, border_mode=border_mode)


@st.cache_data(max_entries=3, show_spinner="Reconstructing magnetic field B_φ...")
def _cached_bfield(
    angle_normalized: np.ndarray,
    r_norm_px: np.ndarray | None,
    density_cm3: np.ndarray,
    grid_tuple: tuple[int, int, float, float, float],
    wavelength_nm: float,
    mag_method: str,
    boundary_mode: str,
    boundary_threshold: float,
    gegenbauer_order: int,
    angle_abel_blur_kernel: int,
    density_threshold_cm3: float,
    ignore_border: bool,
    clamp_positive_b: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = Grid2D(*grid_tuple)
    constants = PhysicsConstants(wavelength_nm=wavelength_nm)
    abel_cfg = AbelConfig(
        method=mag_method,  # type: ignore[arg-type]
        magnetic_method=mag_method,  # type: ignore[arg-type]
        boundary_mode=boundary_mode,  # type: ignore[arg-type]
        boundary_threshold=boundary_threshold,
        gegenbauer_order=gegenbauer_order,
        angle_abel_blur_kernel=angle_abel_blur_kernel,
    )
    mag_cfg = MagneticConfig(
        density_threshold_cm3=density_threshold_cm3,
        ignore_border=ignore_border,
        clamp_positive_b=clamp_positive_b,
    )
    dummy_prep = PreparedAngle(
        angle_modified=angle_normalized,
        angle_normalized=angle_normalized,
        s_up=angle_normalized,
        s_up_norm=angle_normalized,
        s_down=angle_normalized,
        s_down_norm=angle_normalized,
        r_norm_px=r_norm_px,
    )
    return step_reconstruct_bfield(dummy_prep, density_cm3, grid, constants, abel_cfg, mag_cfg)


@st.cache_data(max_entries=3, show_spinner="Computing currents & magnetic energy...")
def _cached_currents(
    b_masked: np.ndarray,
    density_cm3: np.ndarray,
    grid_tuple: tuple[int, int, float, float, float],
    wavelength_nm: float,
    density_threshold_cm3: float,
    cur_mask_threshold_cm3: float | None,
    negate_b_for_currents: bool,
    electron_direction: bool,
    apply_nec_limit: bool,
    cyl_diams_tuple: tuple[float, ...],
    verify_circulation: bool,
):
    grid = Grid2D(*grid_tuple)
    constants = PhysicsConstants(wavelength_nm=wavelength_nm)
    mag_cfg = MagneticConfig(
        density_threshold_cm3=density_threshold_cm3,
        negate_b_for_currents=negate_b_for_currents,
    )
    cur_cfg = CurrentsConfig(
        enabled=True,
        electron_direction=electron_direction,
        apply_nec_limit=apply_nec_limit,
        mask_density_threshold_cm3=cur_mask_threshold_cm3,
        cylinder_diameters_um=list(cyl_diams_tuple),
        verify_circulation=verify_circulation,
    )
    return step_compute_currents(b_masked, density_cm3, grid, constants, mag_cfg, cur_cfg)


def _fig_to_bytes(fig: Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _download_fig_button(fig: Figure, filename_stem: str, key: str, dpi: int = 300) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download PNG",
            data=_fig_to_bytes(fig, "png", dpi=dpi),
            file_name=f"{filename_stem}.png",
            mime="image/png",
            key=f"{key}_png",
        )
    with c2:
        st.download_button(
            "Download PDF",
            data=_fig_to_bytes(fig, "pdf", dpi=dpi),
            file_name=f"{filename_stem}.pdf",
            mime="application/pdf",
            key=f"{key}_pdf",
        )


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("Complex Interferometry Studio")
    st.caption(
        "Interactive step-by-step diagnostics: Phase → Density (Abel) → FFT / Faraday Rotation → "
        "Magnetic Field B_φ → Currents & Magnetic Energy. Auto-saving is disabled."
    )

    with st.sidebar:
        st.header("1. Task & Inputs")
        mode_labels = {
            "plasma_magnetic": "Plasma + Magnetic Field (n_e, B_φ, j)",
            "plasma_density": "Plasma Electron Density (n_e, N_e)",
            "gas_jet": "Neutral Gas Jet (n_gas, K_GD)",
        }
        mode = st.selectbox(
            "Diagnostic mode",
            options=list(mode_labels.keys()),
            format_func=lambda k: mode_labels[k],
            help="Selects required inputs, physical constants, and output tabs.",
        )

        source_options = ["Drag & Drop files", "Local path / preset"]
        if mode == "plasma_magnetic":
            source_options.append("Synthetic benchmark (Phys. Plasmas 28, 102110)")
        data_source = st.radio("Data source", source_options)

        raw_phase: np.ndarray | None = None
        raw_density: np.ndarray | None = None
        raw_angle: np.ndarray | None = None
        raw_shot_img: np.ndarray | None = None
        raw_ref_img: np.ndarray | None = None
        x_1d: np.ndarray | None = None
        y_1d: np.ndarray | None = None
        synth_truth = None
        angle_source = "interferogram"
        preset_defaults: dict[str, Any] = {}
        resolved_inputs = InputsConfig(angle_source="interferogram")

        if data_source == "Synthetic benchmark (Phys. Plasmas 28, 102110)":
            st.subheader("Synthetic parameters")
            syn_grid = st.select_slider("Synthetic grid size", options=[256, 512], value=512)
            syn_wl = st.number_input("Probe wavelength λ [nm]", value=808.0, min_value=100.0, max_value=2000.0, step=10.0)
            syn_px = st.number_input("Pixel size [μm/px]", value=3.66, min_value=0.1, max_value=50.0, step=0.1)
            syn_ne = st.number_input("Peak n_e [10¹⁹ cm⁻³]", value=2.0, min_value=0.1, max_value=50.0, step=0.2) * 1e19
            syn_b = st.number_input("Peak B_φ [MG]", value=0.5, min_value=0.05, max_value=10.0, step=0.1)
            syn_phi0 = st.number_input("Initial analyzer angle φ₀ [°]", value=5.0, min_value=0.5, max_value=45.0, step=0.5)
            syn_freq = st.slider("Carrier fringe frequency ν_z [cycles/px]", 0.06, 0.35, 0.22, 0.02)
            syn_noise = st.slider("Gaussian noise (std fraction)", 0.0, 0.05, 0.0, 0.005)
            synth_truth = _make_synthetic(syn_grid, syn_wl, syn_px, syn_ne, syn_b, syn_phi0, syn_freq, syn_noise, "crossed_plus")
            raw_phase = synth_truth.phase_fringes
            raw_shot_img = synth_truth.shot_interferogram
            raw_ref_img = synth_truth.ref_interferogram
            angle_source = "interferogram"
            preset_defaults = {
                "name": f"synthetic_{syn_wl:g}nm",
                "wavelength_nm": syn_wl,
                "pixel_size_um": syn_px,
                "grid_size": syn_grid,
                "resize": False,
                "init_angle_deg": syn_phi0,
                "fft_wy": 45,
                "fft_wz": 25,
                "fft_border": 128,
                "fft_border_mode": "mirror",
                "fft_window_shape": "tukey",
                "symmetry_half": "none",
                "axis_correction": "exponential",
                "antisymmetric_input": True,
            }

        elif data_source == "Local path / preset":
            presets = ["Custom path"]
            if Path("examples/shot_interferogram.png").exists() and Path("examples/plasma_phase.txt").exists():
                presets.insert(0, "Synthetic example (examples/ folder)")
            if Path("52991/1_1/52991_1_DM.dat").exists() and mode == "plasma_magnetic":
                presets.insert(0, "PALS 52991/1_1 (local folder)")
            if Path("134/Phase_134.txt").exists() and mode in ("plasma_density", "gas_jet"):
                presets.insert(0, "VEGA 134 (local folder)")
            chosen_preset = st.selectbox("Preset", presets, key=f"preset_{mode}")

            if chosen_preset == "Synthetic example (examples/ folder)":
                use_ex_dens = False
                if mode == "plasma_magnetic" and Path("examples/plasma_density.dat").exists():
                    use_ex_dens = st.checkbox(
                        "Use pre-reconstructed plasma_density.dat (skip density Abel)",
                        value=False,
                    )
                if use_ex_dens:
                    raw_density, x_1d, y_1d = _load_array_from_path(
                        "examples/plasma_density.dat", _file_mtime("examples/plasma_density.dat"), "xyz_dat"
                    )
                raw_phase, px_x, px_y = _load_array_from_path(
                    "examples/plasma_phase.txt", _file_mtime("examples/plasma_phase.txt"), "2d_txt"
                )
                if x_1d is None:
                    x_1d, y_1d = px_x, px_y
                if mode == "plasma_magnetic":
                    raw_shot_img = _load_image_from_path(
                        "examples/shot_interferogram.png", _file_mtime("examples/shot_interferogram.png")
                    )
                    raw_ref_img = _load_image_from_path(
                        "examples/ref_interferogram.png", _file_mtime("examples/ref_interferogram.png")
                    )
                    angle_source = "interferogram"
                resolved_inputs = InputsConfig(
                    base_dir="examples",
                    phase_file="plasma_phase.txt",
                    phase_format="2d_txt",
                    density_file="plasma_density.dat" if use_ex_dens else None,
                    density_format="xyz_dat",
                    angle_source="interferogram",
                    shot_image="shot_interferogram.png" if mode == "plasma_magnetic" else None,
                    ref_image="ref_interferogram.png" if mode == "plasma_magnetic" else None,
                )
                preset_defaults = {
                    "name": "synthetic_example",
                    "wavelength_nm": 808.0,
                    "pixel_size_um": 3.66,
                    "grid_size": 256,
                    "resize": False,
                    "symmetry_half": "none",
                    "init_angle_deg": 5.0,
                    "fft_wy": 16,
                    "fft_wz": 10,
                    "fft_border": 64,
                    "fft_border_mode": "mirror",
                    "fft_window_shape": "tukey",
                    "axis_correction": "exponential",
                    "antisymmetric_input": True,
                    "negate_b_for_currents": False,
                    "clamp_positive_b": True,
                }
            elif chosen_preset == "PALS 52991/1_1 (local folder)":
                use_dm_directly = st.checkbox(
                    "Use pre-reconstructed 52991_1_DM.dat (skip density Abel)",
                    value=False,
                    help="When checked, Step 2 loads the pre-computed DM.dat directly instead of Abel-inverting 52991_1_Phase.dat.",
                )
                if use_dm_directly:
                    raw_density, x_1d, y_1d = _load_array_from_path("52991/1_1/52991_1_DM.dat", _file_mtime("52991/1_1/52991_1_DM.dat"), "xyz_dat")
                raw_phase, px_x, px_y = _load_array_from_path("52991/1_1/52991_1_Phase.dat", _file_mtime("52991/1_1/52991_1_Phase.dat"), "xyz_dat")
                if x_1d is None:
                    x_1d, y_1d = px_x, px_y
                raw_angle, _, _ = _load_array_from_path("52991/1_1/52991_1Angle.txt", _file_mtime("52991/1_1/52991_1Angle.txt"), "xyz_dat")
                angle_source = "file"
                resolved_inputs = InputsConfig(
                    base_dir="52991/1_1",
                    phase_file="52991_1_Phase.dat",
                    phase_format="xyz_dat",
                    density_file="52991_1_DM.dat" if use_dm_directly else None,
                    density_format="xyz_dat",
                    angle_source="file",
                    angle_file="52991_1Angle.txt",
                    angle_format="xyz_dat",
                )
                preset_defaults = {
                    "name": "52991_1",
                    "wavelength_nm": 808.0,
                    "pixel_size_um": 3.6666667,
                    "grid_size": 1024,
                    "resize": False,
                    "symmetry_half": "none",
                    "init_angle_deg": -2.0,
                    "axis_correction": "exponential",
                    "antisymmetric_input": False,
                    "negate_b_for_currents": True,
                    "clamp_positive_b": True,
                    "cur_mask_threshold_cm3": 2.0e18,
                    "z_lim": 1500.0,
                    "r_lim": 1200.0,
                    "shot_id": "52991",
                    "frame": 1,
                }
            elif chosen_preset == "VEGA 134 (local folder)":
                raw_phase, x_1d, y_1d = _load_array_from_path("134/Phase_134.txt", _file_mtime("134/Phase_134.txt"), "2d_txt")
                resolved_inputs = InputsConfig(
                    base_dir="134",
                    phase_file="Phase_134.txt",
                    phase_format="2d_txt",
                )
                preset_defaults = {
                    "name": "vega_134",
                    "wavelength_nm": 808.0,
                    "use_frame_scale": True,
                    "scale_y_um": 1670.0,
                    "scale_z_um": 2250.0,
                    "tcc_z_px": 2592,
                    "grid_size": 1024,
                    "resize": True,
                    "axis_px": 1650,
                    "bg_roi": [200, 500, 800, 980],
                    "phase_floor": 0.05,
                    "zero_z_before": 200,
                    "zero_y_before": 130,
                    "zero_y_after": 894,
                    "symmetry_half": "mean",
                    "abel_method": "step",
                    "plot_scale": "lin",
                }
            else:
                ph_path = st.text_input("IDEA phase file path (.txt / .dat)", value="")
                if ph_path and Path(ph_path).exists():
                    raw_phase, x_1d, y_1d = _load_array_from_path(ph_path, _file_mtime(ph_path))
                    resolved_inputs.phase_file = ph_path
                if mode == "plasma_magnetic":
                    dm_path = st.text_input("Optional: pre-reconstructed density (.dat)", value="")
                    if dm_path and Path(dm_path).exists():
                        raw_density, x_1d, y_1d = _load_array_from_path(dm_path, _file_mtime(dm_path))
                        resolved_inputs.density_file = dm_path
                    angle_source = st.radio(
                        "Faraday angle source",
                        ["interferogram", "file"],
                        format_func=lambda x: "Interferogram pair (shot + ref)" if x == "interferogram" else "Pre-extracted angle file",
                        horizontal=True,
                    )
                    resolved_inputs.angle_source = angle_source  # type: ignore[assignment]
                    if angle_source == "interferogram":
                        s_path = st.text_input("Plasma interferogram (.tif/.bmp/.png)", value="")
                        r_path = st.text_input("Reference interferogram (.tif/.bmp/.png)", value="")
                        if s_path and Path(s_path).exists():
                            raw_shot_img = _load_image_from_path(s_path, _file_mtime(s_path))
                            resolved_inputs.shot_image = s_path
                        if r_path and Path(r_path).exists():
                            raw_ref_img = _load_image_from_path(r_path, _file_mtime(r_path))
                            resolved_inputs.ref_image = r_path
                    else:
                        a_path = st.text_input("Faraday angle file (.txt/.dat)", value="")
                        if a_path and Path(a_path).exists():
                            raw_angle, _, _ = _load_array_from_path(a_path, _file_mtime(a_path))
                            resolved_inputs.angle_file = a_path

        else:  # Drag & Drop
            up_phase = st.file_uploader(
                "Unwrapped phase from IDEA (Phase.txt or 3-col .dat)",
                type=["txt", "dat"],
                key="up_phase",
            )
            if up_phase is not None:
                raw_phase, x_1d, y_1d = _load_array_from_bytes(up_phase.name, up_phase.getvalue())
                resolved_inputs.phase_file = up_phase.name

            if mode == "plasma_magnetic":
                up_dens = st.file_uploader(
                    "Optional: pre-reconstructed density (e.g. _DM.dat — skips density Abel)",
                    type=["txt", "dat"],
                    key="up_dens",
                )
                if up_dens is not None:
                    raw_density, x_1d, y_1d = _load_array_from_bytes(up_dens.name, up_dens.getvalue())
                    resolved_inputs.density_file = up_dens.name

                angle_source = st.radio(
                    "Faraday angle source",
                    options=["interferogram", "file"],
                    format_func=lambda x: "Interferogram pair (shot + ref)" if x == "interferogram" else "Pre-extracted angle file (.txt/.dat)",
                )
                resolved_inputs.angle_source = angle_source  # type: ignore[assignment]
                if angle_source == "interferogram":
                    up_shot = st.file_uploader("Plasma interferogram (.tif / .bmp / .png)", type=["tif", "tiff", "bmp", "png"])
                    up_ref = st.file_uploader("Reference interferogram (.tif / .bmp / .png)", type=["tif", "tiff", "bmp", "png"])
                    if up_shot is not None:
                        raw_shot_img = _load_image_from_bytes(up_shot.name, up_shot.getvalue())
                        resolved_inputs.shot_image = up_shot.name
                    if up_ref is not None:
                        raw_ref_img = _load_image_from_bytes(up_ref.name, up_ref.getvalue())
                        resolved_inputs.ref_image = up_ref.name
                else:
                    up_ang = st.file_uploader("Faraday angle file (.txt / .dat)", type=["txt", "dat"])
                    if up_ang is not None:
                        raw_angle, _, _ = _load_array_from_bytes(up_ang.name, up_ang.getvalue())
                        resolved_inputs.angle_file = up_ang.name

        st.divider()
        st.header("2. Physics & Scale")

        catalog = _load_pals_catalog("configs/pals_shots.yaml", _file_mtime("configs/pals_shots.yaml"))
        shot_id = preset_defaults.get("shot_id", "")
        frame_num = preset_defaults.get("frame", 1)
        delay_ps = None
        energy_j = None
        cat_phi0 = preset_defaults.get("init_angle_deg", 2.0)

        if catalog and mode == "plasma_magnetic" and data_source != "Synthetic benchmark (Phys. Plasmas 28, 102110)":
            shot_choices = ["(manual)"] + sorted(catalog.get("shots", {}).keys())
            default_idx = shot_choices.index(shot_id) if shot_id in shot_choices else 0
            sel_shot = st.selectbox("PALS shot catalog (optional)", shot_choices, index=default_idx)
            if sel_shot != "(manual)":
                shot_id = sel_shot
                frame_num = st.selectbox("Frame number", [1, 2, 3], index=int(frame_num) - 1)
                entry = catalog["shots"][sel_shot]
                yr = int(entry["year"])
                yd = catalog.get("frame_delays_ps", {}).get(yr, {})
                delay_ps = float(entry["delay_ps"]) + {
                    1: 0.0,
                    2: float(yd.get("d12", 0)),
                    3: float(yd.get("d12", 0)) + float(yd.get("d23", 0)),
                }[frame_num]
                energy_j = float(entry["energy_j"])
                cat_phi0 = float(entry["init_angles_deg"][frame_num - 1])
                st.caption(f"PALS {shot_id}_{frame_num}: t={delay_ps:g} ps, E_L={energy_j:g} J, φ₀={cat_phi0:g}°")

        run_name = st.text_input("Run name", value=preset_defaults.get("name", shot_id or mode))
        wavelength_nm = st.number_input(
            "Probe laser wavelength λ [nm]",
            value=float(preset_defaults.get("wavelength_nm", 800.0 if mode == "gas_jet" else 808.0)),
            min_value=100.0,
            max_value=3000.0,
            step=1.0,
        )

        dat_dr_um: float | None = None
        dat_dz_um: float | None = None
        if x_1d is not None and y_1d is not None and len(x_1d) > 1 and len(y_1d) > 1:
            dx_c = float(abs(x_1d[1] - x_1d[0]))
            dy_c = float(abs(y_1d[1] - y_1d[0]))
            if dx_c > 0 and dy_c > 0 and (abs(dx_c - 1.0) > 1e-3 or abs(dy_c - 1.0) > 1e-3):
                dat_dz_um, dat_dr_um = dx_c, dy_c
                st.caption(f"Detected in `.dat` coordinates: dr (Y) = **{dat_dr_um:.4f} μm/px**, dz (Z) = **{dat_dz_um:.4f} μm/px**")

        scale_modes = [
            "Square pixels [μm/px]",
            "Separate Y / Z pixel sizes [μm/px]",
            "Full frame extent Y × Z [μm]",
        ]
        default_scale_mode = (
            "Full frame extent Y × Z [μm]"
            if preset_defaults.get("use_frame_scale", False)
            else "Square pixels [μm/px]"
        )
        scale_mode = st.selectbox(
            "Spatial calibration mode",
            scale_modes,
            index=scale_modes.index(default_scale_mode),
            help=(
                "• Square pixels: same μm/px along Y (r) and Z.\n"
                "• Separate Y / Z: use when density/phase was cropped and stretched anisotropically (e.g. to 1024×1024).\n"
                "• Full frame extent: total physical frame height Y and width Z in μm."
            ),
        )
        pixel_size_um: float | None = None
        pixel_size_y_um: float | None = None
        pixel_size_z_um: float | None = None
        scale_y_um: float | None = None
        scale_z_um: float | None = None

        if scale_mode == "Full frame extent Y × Z [μm]":
            c1, c2 = st.columns(2)
            scale_y_um = c1.number_input("Frame height Y [μm]", value=float(preset_defaults.get("scale_y_um", 1670.0)), min_value=1.0)
            scale_z_um = c2.number_input("Frame width Z [μm]", value=float(preset_defaults.get("scale_z_um", 2250.0)), min_value=1.0)
        elif scale_mode == "Separate Y / Z pixel sizes [μm/px]":
            c1, c2 = st.columns(2)
            def_px = float(preset_defaults.get("pixel_size_um", 1.2 if mode == "gas_jet" else 3.66))
            pixel_size_y_um = c1.number_input(
                "Y / r pixel size [μm/px]",
                value=float(dat_dr_um if dat_dr_um is not None else def_px),
                min_value=0.01,
                max_value=100.0,
                step=0.01,
                format="%.4f",
            )
            pixel_size_z_um = c2.number_input(
                "Z pixel size [μm/px]",
                value=float(dat_dz_um if dat_dz_um is not None else def_px),
                min_value=0.01,
                max_value=100.0,
                step=0.01,
                format="%.4f",
            )
        else:
            pixel_size_um = st.number_input(
                "Pixel size [μm/px]",
                value=float(preset_defaults.get("pixel_size_um", 1.2 if mode == "gas_jet" else 3.66)),
                min_value=0.05,
                max_value=100.0,
                step=0.01,
                format="%.4f",
            )

        tcc_z_px: int | None = None
        if mode == "plasma_density":
            use_tcc = st.checkbox(
                "Set TCC position along Z (optional)",
                value=preset_defaults.get("tcc_z_px") is not None,
                help="TCC = Target Chamber Center (z = 0 reference position along the laser axis, used to split electron count into before/after target).",
            )
            if use_tcc:
                tcc_z_px = int(st.number_input("TCC_z [raw image px]", value=int(preset_defaults.get("tcc_z_px", 0)), min_value=0))

        gladstone_dale_cm3: float | None = None
        gas_species = ""
        if mode == "gas_jet":
            gas_species = st.text_input("Gas species (plot label)", value="Ar / N2")
            k_gd_mantissa = st.number_input(
                "Gladstone-Dale K_GD (×10⁻²³ cm³)",
                value=1.0667,
                min_value=0.01,
                max_value=100.0,
                format="%.4f",
                help="Neutral gas refractive index proportionality Δn = K_GD · n_gas. Legacy MSU value: 0.16 / 0.15e23 ≈ 1.0667e-23 cm³.",
            )
            gladstone_dale_cm3 = k_gd_mantissa * 1e-23
            st.caption(f"K_GD = {gladstone_dale_cm3:.4e} cm³")

        grid_options = [256, 512, 1024]
        default_grid = int(preset_defaults.get("grid_size", 1024))
        grid_size = st.select_slider("Working grid size", options=grid_options, value=default_grid if default_grid in grid_options else 1024)
        default_resize = bool(preset_defaults.get("resize", mode != "plasma_magnetic"))
        resize_to_grid = st.checkbox(
            "Resize input to working grid (instead of pad/crop)",
            value=default_resize,
            help=(
                "OFF (Pad/Crop): preserves 1:1 native pixel scale by padding with zeros — use when density/phase and "
                "interferograms share the same camera μm/px even if cropped to different sizes.\n"
                "ON (Resize): stretches/shrinks each array to the working grid and rescales dr, dz proportionally."
            ),
        )
        ref_check_arr = raw_phase if raw_phase is not None else raw_density
        if (
            mode == "plasma_magnetic"
            and ref_check_arr is not None
            and raw_shot_img is not None
            and ref_check_arr.shape != raw_shot_img.shape
        ):
            rh, rw = ref_check_arr.shape
            sh, sw = raw_shot_img.shape
            if resize_to_grid and scale_mode == "Square pixels [μm/px]" and pixel_size_um is not None:
                sugg_dy = pixel_size_um * sh / grid_size
                sugg_dz = pixel_size_um * sw / grid_size
                st.warning(
                    f"Shape mismatch: density/phase is {rh}×{rw}, interferogram is {sh}×{sw} with Resize=ON. "
                    f"If density was stretched from the {sh}×{sw} interferogram, switch calibration to "
                    f"**Separate Y / Z** (dr ≈ {sugg_dy:.3f}, dz ≈ {sugg_dz:.3f} μm/px) or **Full frame extent** "
                    f"({sh * pixel_size_um:.0f} × {sw * pixel_size_um:.0f} μm). "
                    "If density was zero-padded at native camera scale, uncheck **Resize**."
                )
            elif not resize_to_grid:
                st.caption(
                    f"Pad/Crop active: density/phase ({rh}×{rw}) and interferogram ({sh}×{sw}) keep 1:1 pixel scale inside {grid_size}×{grid_size}."
                )
        if st.button("Clear cache", help="Immediately free cached arrays in memory (caches are already capped at 2–3 entries)."):
            st.cache_data.clear()
            st.toast("Cache cleared.")
        st.divider()
        st.caption("© Iurii Kochetkov\nLicensed under CC BY-NC-SA 4.0 (non-commercial use).")

    has_phase_or_dens = (raw_phase is not None) or (mode == "plasma_magnetic" and raw_density is not None)
    if not has_phase_or_dens:
        st.info(
            "Upload input files in the left sidebar (Drag & Drop), select a local preset (`PALS 52991/1_1`, `VEGA 134`), "
            "or choose **Synthetic benchmark** to start."
        )
        return

    constants = PhysicsConstants(wavelength_nm=wavelength_nm)
    phys_cfg = PhysicsConfig(
        wavelength_nm=wavelength_nm,
        pixel_size_um=pixel_size_um,
        pixel_size_y_um=pixel_size_y_um,
        pixel_size_z_um=pixel_size_z_um,
        scale_y_um=scale_y_um,
        scale_z_um=scale_z_um,
        tcc_z_px=tcc_z_px,
        gladstone_dale_cm3=gladstone_dale_cm3,
        gas_species=gas_species,
    )

    if mode == "plasma_magnetic":
        tab_names = [
            "1. Phase & Axis",
            "2. Density (Abel)",
            "3. FFT & Faraday Angle",
            "4. Angle Axis Correction",
            "5. Magnetic Field B_φ",
            "6. Currents & Energy",
            "7. Export / Config",
        ]
    else:
        tab_names = [
            "1. Phase & Axis",
            "2. Density (Abel)",
            "3. Export / Config",
        ]
    tabs = st.tabs(tab_names)

    # =======================================================================
    # STEP 1: Phase preprocessing, flip_lr, axis alignment, background ROI
    # =======================================================================
    ref_raw = raw_phase if raw_phase is not None else raw_density
    assert ref_raw is not None
    raw_ny, _ = ref_raw.shape

    with tabs[0]:
        st.subheader("Step 1. Geometry, Symmetry Axis & Phase Preprocessing")
        ctrl, view = st.columns([1, 2.2])

        with ctrl:
            use_axis_crop = st.checkbox(
                "Crop symmetrically around raw axis (axis_px)",
                value=preset_defaults.get("axis_px") is not None,
                help="Use when the plasma/jet axis is off-center in the raw image (e.g. y = 1650 px in 3840-px VEGA frames).",
            )
            axis_px: int | None = None
            if use_axis_crop:
                axis_px = int(
                    st.slider(
                        "Raw symmetry axis y [px]",
                        min_value=10,
                        max_value=max(11, raw_ny - 10),
                        value=int(preset_defaults.get("axis_px", raw_ny // 2)),
                    )
                )

            axis_shift_px = int(
                st.slider(
                    "Fine vertical axis shift (on working grid) [px]",
                    -grid_size // 4,
                    grid_size // 4,
                    0,
                    help="Shifts phase (and Faraday angle) vertically to align the plasma axis with the midline y = 0.",
                )
            )
            flip_lr = st.checkbox(
                "Flip horizontally (move target from right to left)",
                value=False,
                help="Mirrors the image left-to-right so the target surface sits at z = 0 on the left.",
            )
            invert_phase_sign = st.checkbox("Invert phase sign (-phase)", value=False)

            sym_options = ["none", "mean", "up", "down"]
            sym_default = preset_defaults.get("symmetry_half", "mean" if mode != "plasma_magnetic" else "none")
            symmetry_half = st.selectbox(
                "Phase symmetrization",
                options=sym_options,
                index=sym_options.index(sym_default) if sym_default in sym_options else 0,
                format_func=lambda x: {
                    "none": "None (already symmetric)",
                    "mean": "Average upper + lower halves (mean)",
                    "up": "Mirror upper half (up)",
                    "down": "Mirror lower half (down)",
                }[x],
            )

            with st.expander("Background ROI & Artifact Masking", expanded=preset_defaults.get("bg_roi") is not None):
                use_bg = st.checkbox("Subtract background mean from ROI", value=preset_defaults.get("bg_roi") is not None)
                bg_roi: list[int] | None = None
                if use_bg:
                    bg_def = preset_defaults.get("bg_roi", [0, min(100, grid_size // 4), max(0, grid_size - 200), grid_size - 10])
                    by0, by1 = st.slider("Background Y [px]", 0, grid_size, (int(bg_def[0]), int(bg_def[1])))
                    bz0, bz1 = st.slider("Background Z [px]", 0, grid_size, (int(bg_def[2]), int(bg_def[3])))
                    bg_roi = [by0, by1, bz0, bz1]

                clamp_neg = st.checkbox("Clamp negative phase to 0", value=True)
                phase_floor = st.number_input("Phase floor threshold", value=float(preset_defaults.get("phase_floor", 0.0)), min_value=0.0, step=0.01)
                z_before = st.slider("Mask left Z < [px]", 0, grid_size // 2, int(preset_defaults.get("zero_z_before", 0)))
                z_after = st.slider("Mask right Z > [px]", grid_size // 2, grid_size, grid_size)
                y_before = st.slider("Mask top Y < [px]", 0, grid_size // 2, int(preset_defaults.get("zero_y_before", 0)))
                y_after = st.slider("Mask bottom Y > [px]", grid_size // 2, grid_size, int(preset_defaults.get("zero_y_after", grid_size)))
                blur_kernel = st.slider("Box-blur kernel [px] (0/1 = off)", 0, 21, 0)
                blur_passes = st.slider("Blur passes", 1, 3, 1)

        prep_cfg = PreprocessConfig(
            grid_size=grid_size,
            resize_to_grid=resize_to_grid,
            flip_lr=flip_lr,
            invert_phase_sign=invert_phase_sign,
            background_roi=bg_roi,
            clamp_negative_phase=clamp_neg,
            phase_floor=phase_floor,
            zero_z_before=z_before if z_before > 0 else None,
            zero_z_after=z_after if z_after < grid_size else None,
            zero_y_before=y_before if y_before > 0 else None,
            zero_y_after=y_after if y_after < grid_size else None,
            blur_kernel=blur_kernel,
            blur_passes=blur_passes,
            axis_px=axis_px,
            axis_shift_px=axis_shift_px,
            symmetry_half=symmetry_half,  # type: ignore[arg-type]
        )

        grid, phase_grid, phase_sym = step_build_grid_and_phase(
            ref_raw=ref_raw,
            phys_cfg=phys_cfg,
            prep_cfg=prep_cfg,
            phase_raw=raw_phase,
            x_1d=x_1d,
            y_1d=y_1d,
        )
        grid_tuple = (grid.ny, grid.nz, grid.dr_um, grid.dz_um, grid.z_offset_um)

        with view:
            st.caption(
                f"Working grid: **{grid.ny} × {grid.nz}** | "
                f"Effective scale: **dr = {grid.dr_um:.4f} μm/px**, **dz = {grid.dz_um:.4f} μm/px** | "
                f"Extent: {grid.ny * grid.dr_um:.1f} × {grid.nz * grid.dz_um:.1f} μm"
            )
            if phase_grid is not None and phase_sym is not None:
                fig_p_raw = Figure(figsize=(8.2, 4.2))
                ax_r = fig_p_raw.add_subplot(121)
                im0 = ax_r.imshow(phase_grid, aspect="auto", cmap=PLASMA_CMAP)
                ax_r.axhline(grid_size / 2 - 0.5 - axis_shift_px, color="red", ls="--", lw=1.2)
                if bg_roi is not None:
                    rect = patches.Rectangle(
                        (bg_roi[2], bg_roi[0]), bg_roi[3] - bg_roi[2], bg_roi[1] - bg_roi[0],
                        linewidth=1.5, edgecolor="lime", facecolor="none",
                    )
                    ax_r.add_patch(rect)
                if z_before > 0:
                    ax_r.axvline(z_before, color="orange", ls=":", lw=1.2)
                if z_after < grid_size:
                    ax_r.axvline(z_after, color="orange", ls=":", lw=1.2)
                if y_before > 0:
                    ax_r.axhline(y_before, color="cyan", ls=":", lw=1.0)
                if y_after < grid_size:
                    ax_r.axhline(y_after, color="cyan", ls=":", lw=1.0)
                ax_r.set_title("Phase on grid (axis / bg ROI / masks)")
                fig_p_raw.colorbar(im0, ax=ax_r, fraction=0.046)

                ax_s = fig_p_raw.add_subplot(122)
                im1 = ax_s.imshow(phase_sym, extent=grid.extent_um, aspect="auto", cmap=PLASMA_CMAP)
                ax_s.axhline(0.0, color="red", ls="--", lw=1.0)
                ax_s.set_title(f"Preprocessed phase ({symmetry_half})")
                ax_s.set_xlabel("z [μm]")
                ax_s.set_ylabel("y [μm]")
                fig_p_raw.colorbar(im1, ax=ax_s, fraction=0.046)
                fig_p_raw.tight_layout()
                st.pyplot(fig_p_raw)

                z_slice_px = st.slider(
                    "Z slice for symmetry check [px]", 0, grid_size - 1, min(grid_size // 4, grid_size - 1), key="slice_p"
                )
                p_no_sym = preprocess_phase(phase_grid, prep_cfg, symmetry_override="none", already_flipped=True)
                half = grid_size // 2
                fig_sl = Figure(figsize=(8.0, 2.8))
                ax_sl = fig_sl.add_subplot(111)
                ax_sl.plot(grid.r_pos_um, p_no_sym[:half, z_slice_px][::-1], label="Upper half (up)", lw=1.8)
                ax_sl.plot(grid.r_pos_um, p_no_sym[half:, z_slice_px], label="Lower half (down)", lw=1.8, ls="--")
                ax_sl.plot(grid.r_pos_um, phase_sym[half:, z_slice_px], label="Output (symmetrized)", lw=1.5, color="black", alpha=0.7)
                ax_sl.set_xlabel("r [μm]")
                ax_sl.set_ylabel("δ [rad / 2π]")
                ax_sl.set_title(f"Axis symmetry check at z = {grid.z_um[z_slice_px]:.1f} μm")
                ax_sl.grid(True, alpha=0.3)
                ax_sl.legend()
                fig_sl.tight_layout()
                st.pyplot(fig_sl)
            elif raw_density is not None:
                # Show pre-loaded density aligned with axis_px / flip_lr / axis_shift_px so the user can align the axis visually
                d_preview = align_density_to_grid(raw_density, prep_cfg)
                fig_d1 = Figure(figsize=(8.2, 3.8))
                ax_d1 = fig_d1.add_subplot(111)
                im_d1 = ax_d1.imshow(d_preview, extent=grid.extent_um, aspect="auto", cmap=PLASMA_CMAP)
                ax_d1.axhline(0.0, color="red", ls="--", lw=1.2, label="Axis y = 0")
                ax_d1.set_title(f"Pre-loaded density after axis alignment (shift = {axis_shift_px:+d} px)")
                ax_d1.set_xlabel("z [μm]")
                ax_d1.set_ylabel("r [μm]")
                ax_d1.legend(loc="upper right", fontsize=9)
                fig_d1.colorbar(im_d1, ax=ax_d1, fraction=0.046, label=r"$n_e$ [cm$^{-3}$]")
                fig_d1.tight_layout()
                st.pyplot(fig_d1)

                z_slice_px = st.slider(
                    "Z slice for axis alignment check [px]", 0, grid_size - 1, min(grid_size // 4, grid_size - 1), key="slice_d1"
                )
                half = grid_size // 2
                fig_dsl = Figure(figsize=(8.0, 2.6))
                ax_dsl = fig_dsl.add_subplot(111)
                ax_dsl.plot(grid.r_pos_um, d_preview[:half, z_slice_px][::-1], label="Upper half (up)", lw=1.8)
                ax_dsl.plot(grid.r_pos_um, d_preview[half:, z_slice_px], label="Lower half (down)", lw=1.8, ls="--")
                ax_dsl.set_xlabel("r [μm]")
                ax_dsl.set_ylabel(r"$n_e$ [cm$^{-3}$]")
                ax_dsl.set_title(f"Density axis symmetry check at z = {grid.z_um[z_slice_px]:.1f} μm")
                ax_dsl.grid(True, alpha=0.3)
                ax_dsl.legend()
                fig_dsl.tight_layout()
                st.pyplot(fig_dsl)
            else:
                st.info("Pre-reconstructed density matrix loaded (no phase file). Proceed to Step 2.")

    # =======================================================================
    # STEP 2: Abel inversion & Density (n_e or n_gas)
    # =======================================================================
    using_preloaded_density = raw_density is not None and mode == "plasma_magnetic"

    with tabs[1]:
        st.subheader("Step 2. Abel Inversion & Density Reconstruction")
        if using_preloaded_density:
            st.info(
                "A pre-reconstructed density file is loaded (e.g. `_DM.dat`) — density Abel inversion is bypassed. "
                "To test different Abel methods on Phase, uncheck 'Use pre-reconstructed DM.dat' in the sidebar."
            )

        c_ctrl, c_view = st.columns([1, 2.2])
        with c_ctrl:
            abel_methods = ["linear_mod", "step", "gegenbauer", "gradient"]
            def_abel = preset_defaults.get("abel_method", "linear_mod")
            abel_method = st.selectbox(
                "Abel inversion method",
                abel_methods,
                index=abel_methods.index(def_abel),
                format_func=lambda k: ABEL_METHOD_LABELS[k],
                disabled=using_preloaded_density,
                help=ABEL_HELP,
            )
            geg_order = 18
            if abel_method == "gegenbauer" and not using_preloaded_density:
                geg_order = st.slider("Gegenbauer polynomial order", 4, 24, 18)
            boundary_mode = st.selectbox(
                "Radial boundary mode",
                ["border", "absolute"],
                disabled=using_preloaded_density,
                help="'border' inverts out to the frame edge; 'absolute' stops at the phase threshold per column.",
            )
            boundary_thresh = 0.1
            if boundary_mode == "absolute" and not using_preloaded_density:
                boundary_thresh = st.number_input("Boundary phase threshold", value=0.1, min_value=0.001, step=0.02)
            dens_blur = st.slider("Post-Abel density blur [px]", 0, 15, 0, disabled=using_preloaded_density)
            dens_scale = st.radio(
                "Density color scale",
                ["log", "lin"],
                index=1 if (mode == "gas_jet" or preset_defaults.get("plot_scale") == "lin") else 0,
                horizontal=True,
            )
            dens_vmin = st.number_input("vmin [cm⁻³]", value=0.0 if dens_scale == "lin" else 1e16, format="%.2e")
            use_dvmax = st.checkbox("Set custom vmax", value=False)
            dens_vmax = st.number_input("vmax [cm⁻³]", value=5e19, format="%.2e") if use_dvmax else None

            compare_halves = False
            if mode in ("plasma_density", "gas_jet") and raw_phase is not None:
                compare_halves = st.checkbox("Also compare up / down / mean halves", value=False)

        abel_cfg = AbelConfig(
            method=abel_method,  # type: ignore[arg-type]
            boundary_mode=boundary_mode,  # type: ignore[arg-type]
            boundary_threshold=boundary_thresh,
            gegenbauer_order=geg_order,
            density_blur_kernel=dens_blur,
        )

        abel_tuple = (
            abel_cfg.method,
            abel_cfg.boundary_mode,
            abel_cfg.boundary_threshold,
            abel_cfg.gegenbauer_order,
            abel_cfg.density_blur_kernel,
            abel_cfg.auto_subpixel,
        )
        prep_geom_tuple = (axis_px, grid_size, resize_to_grid, flip_lr, axis_shift_px)
        density, lin_dens, n_tot, n_bef, n_aft = _cached_density(
            mode,
            phase_sym,
            grid_tuple,
            wavelength_nm,
            gladstone_dale_cm3,
            abel_tuple,
            raw_density if using_preloaded_density else None,
            prep_geom_tuple,
        )
        density_variants = {}
        if not using_preloaded_density and compare_halves and phase_grid is not None:
            for h in ("up", "down", "mean"):
                ps = preprocess_phase(phase_grid, prep_cfg, symmetry_override=h, already_flipped=True)  # type: ignore[arg-type]
                d_h, _, _, _, _ = _cached_density(
                    mode, ps, grid_tuple, wavelength_nm, gladstone_dale_cm3, abel_tuple, None, prep_geom_tuple
                )
                density_variants[h] = d_h

        with c_view:
            if n_tot is not None and tcc_z_px is not None:
                m1, m2, m3 = st.columns(3)
                m1.metric("Peak density [cm⁻³]", f"{density.max():.3e}")
                m2.metric("Total electrons N_e", f"{n_tot:.3e}")
                m3.metric(
                    "Before / After TCC",
                    f"{n_bef:.2e} / {n_aft:.2e}",
                    help="TCC = Target Chamber Center (z = 0 reference plane set in sidebar).",
                )
            elif n_tot is not None:
                m1, m2 = st.columns(2)
                m1.metric("Peak density [cm⁻³]", f"{density.max():.3e}")
                m2.metric("Total electrons N_e", f"{n_tot:.3e}")
            else:
                st.metric("Peak gas density [cm⁻³]", f"{density.max():.3e}")

            if synth_truth is not None:
                m_ne = compare_fields(density, synth_truth.density_cm3, mask=synth_truth.density_cm3 > 1e18)
                st.success(f"Ground-truth n_e check: rel_L2 = {m_ne.rel_l2_pct:.2f}% | r = {m_ne.pearson_r:.5f} | SSIM = {m_ne.ssim:.5f}")

            dens_title = f"Neutral gas density ({gas_species})" if mode == "gas_jet" else "Plasma electron density n_e"
            dens_cbar = r"$n_{\mathrm{gas}}$ [cm$^{-3}$]" if mode == "gas_jet" else r"$n_e$ [cm$^{-3}$]"
            fig_dens = plot_2d_field(
                density,
                grid,
                dens_title,
                dens_cbar,
                scale=dens_scale,
                vmin=dens_vmin if dens_scale == "lin" or dens_vmin > 0 else 1e16,
                vmax=dens_vmax,
                cmap=PLASMA_CMAP,
            )
            st.pyplot(fig_dens)
            _download_fig_button(fig_dens, f"{run_name}_density", key="dl_dens")

            if lin_dens is not None:
                fig_ld = Figure(figsize=(8.0, 3.0))
                ax_ld = fig_ld.add_subplot(111)
                ax_ld.plot(grid.z_um, lin_dens, lw=2.0, label=f"primary ({symmetry_half})")
                for h, d_h in density_variants.items():
                    ax_ld.plot(grid.z_um, compute_linear_density(d_h, grid), lw=1.4, ls="--", label=h)
                ax_ld.set_xlabel("z [μm]")
                ax_ld.set_ylabel(r"$N_e$ [cm$^{-1}$]")
                ax_ld.set_title("Linear electron density N_e(z)")
                ax_ld.grid(True, alpha=0.3)
                ax_ld.legend()
                fig_ld.tight_layout()
                st.pyplot(fig_ld)

    outputs_cfg = OutputsConfig(
        output_dir=f"outputs/{run_name}",
        save_plots=False,
        save_npz=True,
        plot_scale=dens_scale,  # type: ignore[arg-type]
    )
    faraday_cfg = FaradayConfig(init_angle_deg=float(cat_phi0))
    mag_cfg = MagneticConfig()
    cur_cfg = CurrentsConfig(enabled=(mode == "plasma_magnetic"))

    angle_raw = None
    prepared_angle = None
    b_masked = None
    b_unmasked = None
    currents_res = None

    # =======================================================================
    # STEPS 3-6 (plasma_magnetic mode only)
    # =======================================================================
    if mode == "plasma_magnetic":
        # --- STEP 3: FFT Spectrum & Faraday angle extraction ---
        with tabs[2]:
            st.subheader("Step 3. Faraday Rotation Extraction (Interactive 2D FFT Spectrum)")
            if angle_source == "interferogram":
                if raw_shot_img is None or raw_ref_img is None:
                    st.warning("Upload both the plasma interferogram and the reference (`ref`) interferogram in the sidebar.")
                    return

                c_f, c_v = st.columns([1, 2.2])
                with c_f:
                    init_angle_deg = st.number_input(
                        "Initial analyzer angle φ₀ [°]",
                        value=float(preset_defaults.get("init_angle_deg", cat_phi0)),
                        min_value=-89.0,
                        max_value=89.0,
                        step=0.5,
                        help="Decrossing angle of the polarizer/analyzer relative to crossed (90°) or parallel (0°) extinction.",
                    )
                    convention = st.selectbox(
                        "Malus law convention",
                        ["crossed_plus", "crossed_minus", "parallel"],
                        format_func=lambda x: {
                            "crossed_plus": "Crossed (+): arccos(γ cos(π/2+φ₀)) - (π/2+φ₀)",
                            "crossed_minus": "Crossed (-): -arccos(γ cos(-π/2-φ₀)) + (π/2+φ₀)",
                            "parallel": "Parallel: arcsin(γ sin φ₀) - φ₀",
                        }[x],
                    )
                    fft_window_shape = st.selectbox(
                        "FFT window shape",
                        ["tukey", "rect", "hann", "gaussian"],
                        index=["tukey", "rect", "hann", "gaussian"].index(preset_defaults.get("fft_window_shape", "tukey")),
                        help="Apodized windows (tukey/hann/gaussian) strongly suppress Gibbs ringing at image borders compared to hard rectangular windows.",
                    )
                    fft_border_px = st.slider("FFT padding border [px]", 0, 400, int(preset_defaults.get("fft_border", 128)), step=4)
                    fft_border_mode = st.radio(
                        "Padding mode",
                        ["mirror", "zero"],
                        index=0 if preset_defaults.get("fft_border_mode", "mirror") == "mirror" else 1,
                        horizontal=True,
                        help="'mirror' avoids artificial step edges at z = 0; 'zero' matches legacy Anglefft.",
                    )
                    pad_h = raw_shot_img.shape[0] + 2 * fft_border_px
                    pad_w = raw_shot_img.shape[1] + 2 * fft_border_px
                    fft_wy = st.slider("FFT half-window Y (k_y) [px]", 4, pad_h // 2, min(int(preset_defaults.get("fft_wy", 45)), pad_h // 2))
                    fft_wz = st.slider("FFT half-window Z (k_z) [px]", 4, pad_w // 2, min(int(preset_defaults.get("fft_wz", 25)), pad_w // 2))

                    use_bright_roi = st.checkbox(
                        "Normalize shot brightness to ref using ROI",
                        value=True,
                        help="Balances shot-to-shot laser probe energy fluctuations using a plasma-free background region.",
                    )
                    bright_roi = None
                    if use_bright_roi:
                        ih, iw = raw_shot_img.shape
                        by0, by1 = st.slider("Brightness ROI Y [px]", 0, ih, (0, min(100, ih // 4)), key="br_y")
                        bz0, bz1 = st.slider("Brightness ROI Z [px]", 0, iw, (min(100, iw // 4), min(200, iw // 2)), key="br_z")
                        bright_roi = [by0, by1, bz0, bz1]

                    invert_angle_sign = st.checkbox("Invert angle sign (-φ)", value=False)
                    angle_z_shift_px = int(
                        st.slider(
                            "Horizontal Z shift (angle vs density) [px]",
                            -grid_size // 4,
                            grid_size // 4,
                            0,
                            help=(
                                "Shifts the Faraday angle horizontally along z (+ shifts right away from target, "
                                "− shifts left toward target, zero-padded) to align cropped interferograms with phase/density."
                            ),
                            key="ang_z_shift_interf",
                        )
                    )
                    overlay_plasma_contour = st.checkbox(
                        "Overlay plasma boundary (n_e > 10¹⁸) for alignment",
                        value=angle_z_shift_px != 0,
                        key="ang_contour_interf",
                    )
                    clamp_pos_angle = st.checkbox(
                        "Clamp negative angle to 0 (φ > 0)",
                        value=False,
                        help=(
                            "Sets φ < 0 to 0 before Step 4. Caution: raw interferogram Faraday angles are "
                            "antisymmetric (+φ on one side of y = 0, -φ on the other), so enabling this erases "
                            "the negative half-plane and automatically disables antisymmetric-input mode on Step 4."
                        ),
                    )
                    if clamp_pos_angle:
                        st.warning(
                            "Clamping φ < 0 to 0 zeroes out the negative half-plane of an antisymmetric interferogram "
                            "Faraday map. On Step 4, select the non-zero half-plane (`down` or `up`); leave this "
                            "unchecked to average both halves."
                        )

                bright_roi_tuple = tuple(bright_roi) if bright_roi is not None else None
                shot_norm, gamma, b_scale, ang_native, clipped_pct = _cached_faraday_fft(
                    raw_shot_img,
                    raw_ref_img,
                    init_angle_deg,
                    convention,
                    bright_roi_tuple,  # type: ignore[arg-type]
                    fft_wy,
                    fft_wz,
                    fft_window_shape,
                    fft_border_px,
                    fft_border_mode,
                )
                faraday_cfg = FaradayConfig(
                    init_angle_deg=init_angle_deg,
                    analyzer_convention=convention,  # type: ignore[arg-type]
                    brightness_roi=bright_roi,
                    fft_window_y=fft_wy,
                    fft_window_z=fft_wz,
                    fft_window_shape=fft_window_shape,  # type: ignore[arg-type]
                    fft_border_px=fft_border_px,
                    fft_border_mode=fft_border_mode,  # type: ignore[arg-type]
                    invert_angle_sign=invert_angle_sign,
                    clamp_positive_angle=clamp_pos_angle,
                    z_shift_px=angle_z_shift_px,
                    antisymmetric_input=not clamp_pos_angle,
                )
                angle_raw, align_warning = step_align_angle(
                    ang_native,
                    prep_cfg,
                    faraday_cfg,
                    ref_height=ref_raw.shape[0],
                    apply_axis_crop=True,
                )

                with c_v:
                    if align_warning:
                        st.warning(align_warning)
                    if clipped_pct > 0.1:
                        st.warning(
                            f"{clipped_pct:.2f}% of pixels reached or exceeded Malus extinction / absorption "
                            "(γ clamped to 0.0 instead of jumping to φ = 0). Consider checking brightness ROI or |φ₀|."
                        )
                    log_spec = _cached_fft_spectrum(shot_norm, fft_border_px, fft_border_mode)
                    cy, cz = log_spec.shape[0] // 2, log_spec.shape[1] // 2
                    fig_fft = Figure(figsize=(8.5, 4.0))
                    ax_sp = fig_fft.add_subplot(121)
                    ax_sp.imshow(log_spec, cmap="inferno", aspect="auto")
                    rect_fft = patches.Rectangle(
                        (cz - fft_wz, cy - fft_wy), 2 * fft_wz, 2 * fft_wy,
                        linewidth=2.0, edgecolor="cyan", facecolor="none",
                    )
                    ax_sp.add_patch(rect_fft)
                    zoom_r = max(fft_wy * 3, fft_wz * 3, 120)
                    ax_sp.set_xlim(max(0, cz - zoom_r), min(log_spec.shape[1], cz + zoom_r))
                    ax_sp.set_ylim(min(log_spec.shape[0], cy + zoom_r), max(0, cy - zoom_r))
                    ax_sp.set_title(f"2D FFT spectrum (window {fft_wy}×{fft_wz}, {fft_window_shape})")

                    ax_g = fig_fft.add_subplot(122)
                    im_g = ax_g.imshow(gamma, cmap="viridis", aspect="auto")
                    ax_g.set_title(f"Amplitude ratio γ (brightness ×{b_scale:.3f})")
                    fig_fft.colorbar(im_g, ax=ax_g, fraction=0.046)
                    fig_fft.tight_layout()
                    st.pyplot(fig_fft)

                    fig_angle_raw = plot_2d_field(
                        angle_raw,
                        grid,
                        "Extracted Faraday rotation angle φ(y, z)" + (f" (Δz = {angle_z_shift_px:+d} px)" if angle_z_shift_px else ""),
                        r"$\varphi$ [rad]",
                        scale="lin",
                        y_label=r"y [$\mu$m]",
                    )
                    if overlay_plasma_contour and density is not None:
                        ax_ang = fig_angle_raw.axes[0]
                        ax_ang.contour(
                            grid.z_um,
                            grid.r_um[::-1],
                            (density > 1e18).astype(float),
                            levels=[0.5],
                            colors="black",
                            linewidths=1.2,
                            linestyles="--",
                        )
                    st.pyplot(fig_angle_raw)
                    if synth_truth is not None:
                        m_a = compare_fields(angle_raw, synth_truth.angle_rad, mask=synth_truth.density_cm3 > 1e18)
                        st.success(f"Ground-truth φ check: rel_L2 = {m_a.rel_l2_pct:.2f}% | r = {m_a.pearson_r:.5f} | SSIM = {m_a.ssim:.5f}")
                    _download_fig_button(fig_angle_raw, f"{run_name}_angle_raw", key="dl_ang_raw")
            else:
                if raw_angle is None:
                    st.warning("Upload a Faraday angle file (.txt / .dat) in the sidebar.")
                    return
                c_f, c_v = st.columns([1, 2.2])
                with c_f:
                    invert_angle_sign = st.checkbox("Invert angle sign (-φ)", value=False)
                    angle_z_shift_px = int(
                        st.slider(
                            "Horizontal Z shift (angle vs density) [px]",
                            -grid_size // 4,
                            grid_size // 4,
                            0,
                            help="Shifts the loaded Faraday angle horizontally along z (zero-padded) to align with phase/density.",
                            key="ang_z_shift_file",
                        )
                    )
                    overlay_plasma_contour = st.checkbox(
                        "Overlay plasma boundary (n_e > 10¹⁸) for alignment",
                        value=angle_z_shift_px != 0,
                        key="ang_contour_file",
                    )
                    clamp_pos_angle = st.checkbox("Clamp negative angle to 0", value=False)
                faraday_cfg = FaradayConfig(
                    init_angle_deg=float(cat_phi0),
                    invert_angle_sign=invert_angle_sign,
                    clamp_positive_angle=clamp_pos_angle,
                    z_shift_px=angle_z_shift_px,
                    antisymmetric_input=bool(preset_defaults.get("antisymmetric_input", False)) and not clamp_pos_angle,
                )
                angle_raw, align_warning = step_align_angle(
                    raw_angle,
                    prep_cfg,
                    faraday_cfg,
                    ref_height=ref_raw.shape[0],
                    apply_axis_crop=False,
                )
                with c_v:
                    fig_angle_raw = plot_2d_field(
                        angle_raw,
                        grid,
                        "Loaded Faraday rotation angle φ(y, z)" + (f" (Δz = {angle_z_shift_px:+d} px)" if angle_z_shift_px else ""),
                        r"$\varphi$ [rad]",
                        scale="lin",
                        y_label=r"y [$\mu$m]",
                    )
                    if overlay_plasma_contour and density is not None:
                        ax_ang = fig_angle_raw.axes[0]
                        ax_ang.contour(
                            grid.z_um,
                            grid.r_um[::-1],
                            (density > 1e18).astype(float),
                            levels=[0.5],
                            colors="black",
                            linewidths=1.2,
                            linestyles="--",
                        )
                    st.pyplot(fig_angle_raw)
                    _download_fig_button(fig_angle_raw, f"{run_name}_angle_raw", key="dl_ang_file")

        # --- STEP 4: Faraday axis correction & normalization ---
        with tabs[3]:
            st.subheader("Step 4. On-Axis Offset Correction & Normalization φ / (|y|/R)")
            c_c4, c_v4 = st.columns([1, 2.2])
            with c_c4:
                corr_methods = ["exponential", "uniform", "gauss", "line_zero", "smooth_rectangle", "phase_power", "none"]
                def_corr = preset_defaults.get("axis_correction", "exponential")
                axis_corr = st.selectbox(
                    "Axis offset correction method",
                    corr_methods,
                    index=corr_methods.index(def_corr),
                    help=AXIS_CORR_HELP,
                )
                exp_coeff = (
                    st.slider("Exponential decay rate (exp_coeff)", 2.0, 150.0, 50.0, 2.0, help="Higher = narrower correction localized near y=0.")
                    if axis_corr == "exponential"
                    else 50.0
                )
                gauss_sigma = (
                    st.slider("Gaussian sigma [px]", 1.0, 60.0, 10.0, 1.0)
                    if axis_corr == "gauss"
                    else 5.0
                )
                line_hw = (
                    st.slider("Central band half-width [px]", 2, 50, 10)
                    if axis_corr in ("line_zero", "smooth_rectangle")
                    else 10
                )
                part = st.radio(
                    "Half-plane used for Abel inversion",
                    ["down", "up", "both"],
                    format_func=lambda x: {"down": "Lower half (down / Sright)", "up": "Upper half (up / Sleft)", "both": "Average both halves (both)"}[x],
                )
                antisym_in = st.checkbox(
                    "Input angle is antisymmetric across y = 0",
                    value=bool(faraday_cfg.antisymmetric_input),
                    key=f"antisym_in_{angle_source}_{clamp_pos_angle}",
                    help="Enable for raw FFT-extracted interferogram angles (top and bottom halves have opposite sign) so 'up' and 'both' match the sign of 'down'. Disable for pre-mirrored files like 52991_1Angle.txt or when φ < 0 is clamped to 0.",
                )
                ignore_border_f = st.checkbox(
                    "Normalize radius R to frame edge (ignore plasma contour)",
                    value=True,
                )
                dens_thresh_exp = st.slider("Plasma mask threshold log10(n_e) [cm⁻³]", 16.0, 19.5, 18.0, 0.1)
                dens_thresh = 10.0**dens_thresh_exp
                zoom_axis = st.checkbox("Zoom 1D plot near axis", value=True)
                zoom_r_um = st.slider("Axis zoom range ±r [μm]", 50.0, float(grid.r_pos_um[-1]), min(350.0, float(grid.r_pos_um[-1]))) if zoom_axis else float(grid.r_pos_um[-1])

            faraday_cfg.axis_correction = axis_corr  # type: ignore[assignment]
            faraday_cfg.exp_coeff = exp_coeff
            faraday_cfg.gauss_sigma_px = gauss_sigma
            faraday_cfg.line_half_width_px = line_hw
            faraday_cfg.part = part  # type: ignore[assignment]
            faraday_cfg.antisymmetric_input = antisym_in
            faraday_cfg.ignore_border = ignore_border_f

            plasma_mask, contour_mask, prepared_angle = step_faraday_prepare(
                angle_raw,
                density_cm3=density,
                faraday_cfg=faraday_cfg,
                density_threshold_cm3=dens_thresh,
            )

            with c_v4:
                z_sl4 = st.slider("Z slice for axis correction inspection [px]", 0, grid_size - 1, min(100, grid_size - 1), key="slice_ang")
                if antisym_in:
                    raw_mid = 0.5 * float(angle_raw[grid.half_ny - 1, z_sl4] + angle_raw[grid.half_ny, z_sl4])
                    corr_mid = 0.5 * float(
                        prepared_angle.s_down[grid.half_ny, z_sl4] - prepared_angle.s_up[grid.half_ny - 1, z_sl4]
                    )
                    corr_half = float(prepared_angle.angle_modified[grid.half_ny, z_sl4])
                    st.caption(
                        f"Slice z = {grid.z_um[z_sl4]:.1f} μm | "
                        f"Axis offset at y = 0 before: **{raw_mid:+.6f} rad** → after ({axis_corr}): **{corr_mid:+.6f} rad** "
                        f"(linear value at y = ±0.5 px: {corr_half:+.6f} rad)"
                    )
                else:
                    raw_ax_val = float(angle_raw[grid.half_ny, z_sl4])
                    corr_ax_val = float(prepared_angle.angle_modified[grid.half_ny, z_sl4])
                    st.caption(
                        f"Slice z = {grid.z_um[z_sl4]:.1f} μm | "
                        f"On-axis value before: **{raw_ax_val:+.6f} rad** → after ({axis_corr}): **{corr_ax_val:+.6f} rad**"
                    )

                fig_cmp4 = Figure(figsize=(8.6, 3.4))
                ax1 = fig_cmp4.add_subplot(121)
                if part == "down":
                    ax1.axvspan(-zoom_r_um, 0.0, color="grey", alpha=0.08, zorder=0)
                elif part == "up":
                    ax1.axvspan(0.0, zoom_r_um, color="grey", alpha=0.08, zorder=0)
                ax1.plot(
                    grid.r_um,
                    prepared_angle.angle_modified[:, z_sl4],
                    label=f"After ({axis_corr}, {part})",
                    color="#ff7f0e",
                    lw=2.6,
                    alpha=0.85,
                    zorder=2,
                )
                ax1.plot(
                    grid.r_um,
                    angle_raw[:, z_sl4],
                    label="Before correction",
                    color="#1f77b4",
                    lw=1.4,
                    alpha=0.95,
                    zorder=4,
                )
                ax1.axhline(0, color="grey", lw=0.9, zorder=1)
                ax1.axvline(0, color="grey", lw=0.9, ls="--", zorder=1)
                ax1.set_xlim(-zoom_r_um, zoom_r_um)
                ax1.set_title(f"Faraday angle φ(y) at z={grid.z_um[z_sl4]:.0f} μm")
                ax1.set_xlabel("y [μm]  (< 0: up | > 0: down)")
                ax1.set_ylabel("φ [rad]")
                ax1.legend(fontsize=8.5)
                ax1.grid(True, alpha=0.3)

                ax2 = fig_cmp4.add_subplot(122)
                ax2.plot(grid.r_um, prepared_angle.angle_normalized[:, z_sl4], color="purple", lw=1.8)
                ax2.axhline(0, color="grey", lw=0.9)
                ax2.axvline(0, color="grey", lw=0.9, ls="--")
                ax2.set_xlim(-zoom_r_um, zoom_r_um)
                ax2.set_title("Normalized φ / (|y|/R)")
                ax2.set_xlabel("y [μm]")
                ax2.grid(True, alpha=0.3)
                fig_cmp4.tight_layout()
                st.pyplot(fig_cmp4)

                fig_angle_mod = plot_2d_field(
                    prepared_angle.angle_modified * plasma_mask,
                    grid,
                    "Corrected Faraday angle (masked to plasma)",
                    r"$\varphi$ [rad]",
                    scale="lin",
                    y_label=r"y [$\mu$m]",
                )
                st.pyplot(fig_angle_mod)
                _download_fig_button(fig_angle_mod, f"{run_name}_angle_modified", key="dl_ang_mod")

        # --- STEP 5: Magnetic field B_phi ---
        with tabs[4]:
            st.subheader("Step 5. Azimuthal Magnetic Field Reconstruction B_φ")
            c_c5, c_v5 = st.columns([1, 2.2])
            with c_c5:
                mag_abel_method = st.selectbox(
                    "Abel method for Faraday channel",
                    ["linear_mod", "step", "gegenbauer", "gradient"],
                    format_func=lambda k: ABEL_METHOD_LABELS[k],
                    help=ABEL_HELP,
                )
                ang_abel_blur = st.slider("Smooth Abel-inverted angle [px]", 0, 15, 0)
                clamp_pos_b = st.checkbox("Clamp negative B_φ to 0 (for log scale)", value=bool(preset_defaults.get("clamp_positive_b", True)))
                b_scale = st.radio("B_φ color scale", ["log", "lin"], horizontal=True)
                b_vmax = st.number_input("vmax B_φ [MG]", value=20.0 if b_scale == "log" else 3.0, min_value=0.05)
                z_lim_um = st.slider(
                    "Z-axis display limit [μm]",
                    100.0,
                    float(max(grid.z_um[-1], 200.0)),
                    min(float(preset_defaults.get("z_lim", grid.z_um[-1])), float(grid.z_um[-1])),
                )
                r_lim_um = st.slider(
                    "R-axis display limit [μm]",
                    100.0,
                    float(max(grid.r_pos_um[-1], 200.0)),
                    min(float(preset_defaults.get("r_lim", grid.r_pos_um[-1])), float(grid.r_pos_um[-1])),
                )

            abel_cfg.magnetic_method = mag_abel_method  # type: ignore[assignment]
            abel_cfg.angle_abel_blur_kernel = ang_abel_blur
            mag_cfg = MagneticConfig(
                density_threshold_cm3=dens_thresh,
                ignore_border=ignore_border_f,
                negate_b_for_currents=bool(preset_defaults.get("negate_b_for_currents", True)),
                clamp_positive_b=clamp_pos_b,
            )
            outputs_cfg.z_axis_limit_um = z_lim_um
            outputs_cfg.r_axis_limit_um = r_lim_um
            outputs_cfg.plot_scale = b_scale  # type: ignore[arg-type]
            outputs_cfg.b_vmax_mg = b_vmax

            b_masked, b_unmasked, _ = _cached_bfield(
                prepared_angle.angle_normalized,
                prepared_angle.r_norm_px,
                density,
                grid_tuple,
                wavelength_nm,
                mag_abel_method,
                abel_cfg.boundary_mode,
                abel_cfg.boundary_threshold,
                abel_cfg.gegenbauer_order,
                ang_abel_blur,
                dens_thresh,
                ignore_border_f,
                clamp_pos_b,
            )

            with c_v5:
                k1, k2 = st.columns(2)
                k1.metric("Peak B_φ [MG]", f"{b_masked.max():.3f}")
                k2.metric("Min B_φ [MG]", f"{b_masked.min():.3f}")
                if synth_truth is not None:
                    m_b = compare_fields(b_masked, synth_truth.b_field_mg, mask=synth_truth.density_cm3 > dens_thresh)
                    st.success(f"Ground-truth B_φ check: rel_L2 = {m_b.rel_l2_pct:.2f}% | peak_diff = {m_b.max_val_diff_pct:.2f}% | r = {m_b.pearson_r:.5f} | SSIM = {m_b.ssim:.5f}")

                fig_bfield = plot_2d_field(
                    b_masked,
                    grid,
                    r"Azimuthal Magnetic Field $B_\varphi$",
                    r"$B_\varphi$ [MG]",
                    scale=b_scale,
                    vmin=0.01 if b_scale == "log" else -b_vmax,
                    vmax=b_vmax,
                    z_limit_um=z_lim_um,
                    r_limit_um=r_lim_um,
                )
                st.pyplot(fig_bfield)
                _download_fig_button(fig_bfield, f"{run_name}_bfield", key="dl_bfield")

                z_sl5 = st.slider("Z slice for radial B_φ(r) profile [px]", 0, grid_size - 1, min(100, grid_size - 1), key="slice_b")
                fig_bsl = Figure(figsize=(8.0, 2.8))
                ax_bsl = fig_bsl.add_subplot(111)
                ax_bsl.plot(grid.r_um, b_masked[:, z_sl5], lw=2.0, label="Reconstructed B_φ")
                if synth_truth is not None:
                    ax_bsl.plot(grid.r_um, synth_truth.b_field_mg[:, z_sl5], lw=1.8, ls="--", color="red", label="Ground truth B_φ")
                ax_bsl.set_xlim(-r_lim_um, r_lim_um)
                ax_bsl.set_xlabel("r [μm]")
                ax_bsl.set_ylabel("B_φ [MG]")
                ax_bsl.set_title(f"Radial profile B_φ(r) at z = {grid.z_um[z_sl5]:.1f} μm")
                ax_bsl.grid(True, alpha=0.3)
                ax_bsl.legend()
                fig_bsl.tight_layout()
                st.pyplot(fig_bsl)

        # --- STEP 6: Currents, Magnetic Energy, Circulation Check ---
        with tabs[5]:
            st.subheader("Step 6. Current Densities, Integral Currents & Magnetic Energy")
            c_c6, c_v6 = st.columns([1, 2.2])
            with c_c6:
                negate_b = st.checkbox(
                    "Flip B_φ sign when computing curl (∇ × B)",
                    value=mag_cfg.negate_b_for_currents,
                    help=(
                        "Computes j = (1/μ₀) ∇ × (-B_φ). Enable when the B_φ map is stored as positive magnitudes "
                        "but physically points in the -φ direction (matches legacy PALS `curDens_virt(-field11)`)."
                    ),
                )
                elec_dir = st.checkbox(
                    "Show electron flow direction (-j)",
                    value=True,
                    help=(
                        "Conventional electric current j points opposite to electron velocity. "
                        "Enable to plot electron flow (-j) so 'direct' corresponds to fast electrons streaming away from the target (+z)."
                    ),
                )
                apply_nec = st.checkbox(
                    "Cap non-physical currents (|j| < e·n_e·c)",
                    value=True,
                    help=(
                        "Masks pixels where numerical differentiation of B_φ yields |j| exceeding the maximum physically "
                        "possible electron current density j_max = e·n_e·c (all local electrons moving at the speed of light c)."
                    ),
                )
                verify_circ = st.checkbox(
                    "Ampère circulation check (j_z → B_φ)",
                    value=True,
                    help=(
                        "Integrates the reconstructed j_z back via Ampère's law B_φ(r) = (μ₀ / 2πr) ∫ 2π r' j_z dr' "
                        "to verify self-consistency between the current density map and the magnetic field."
                    ),
                )
                use_cur_mask = st.checkbox(
                    "Use separate density threshold for currents",
                    value=preset_defaults.get("cur_mask_threshold_cm3") is not None,
                    help=(
                        "Optional stricter plasma density threshold for current maps & integrals I_z, I_r. "
                        "Legacy PALS calculations used 1×10¹⁸ cm⁻³ for B_φ and 2×10¹⁸ cm⁻³ for currents to exclude noisy outer rims."
                    ),
                )
                cur_mask_thresh: float | None = None
                if use_cur_mask:
                    def_cur_th = float(preset_defaults.get("cur_mask_threshold_cm3", 2.0e18)) / 1e18
                    cur_mask_val = st.number_input(
                        "Current density mask threshold n_e [10¹⁸ cm⁻³]",
                        min_value=0.05,
                        max_value=100.0,
                        value=def_cur_th,
                        step=0.5,
                        format="%.2f",
                    )
                    cur_mask_thresh = cur_mask_val * 1e18

                st.caption("Cylinder integration diameters [μm] (0 = disabled):")
                cd1, cd2, cd3 = st.columns(3)
                d1 = cd1.number_input("Ø 1", min_value=0.0, max_value=10000.0, value=300.0, step=50.0, format="%.0f")
                d2 = cd2.number_input("Ø 2", min_value=0.0, max_value=10000.0, value=500.0, step=50.0, format="%.0f")
                d3 = cd3.number_input("Ø 3", min_value=0.0, max_value=10000.0, value=1000.0, step=50.0, format="%.0f")
                cyl_diams = [d for d in (d1, d2, d3) if d > 0.0]

                j_scale = st.radio("Current density color scale", ["log", "lin"], horizontal=True, key="j_scale")
                j_vmin_exp = st.slider("Min |j| floor log10 [A/m²]", 6.0, 12.0, 9.0, 0.5, key="j_vmin") if j_scale == "log" else 0.0
                j_vmin = 10.0**j_vmin_exp if j_scale == "log" else 0.0

            mag_cfg.negate_b_for_currents = negate_b
            cur_cfg = CurrentsConfig(
                enabled=True,
                electron_direction=elec_dir,
                apply_nec_limit=apply_nec,
                mask_density_threshold_cm3=cur_mask_thresh,
                cylinder_diameters_um=cyl_diams,
                verify_circulation=verify_circ,
            )
            currents_res = _cached_currents(
                b_masked,
                density,
                grid_tuple,
                wavelength_nm,
                dens_thresh,
                cur_mask_thresh,
                negate_b,
                elec_dir,
                apply_nec,
                tuple(cyl_diams),
                verify_circ,
            )

            temp_result = PipelineResult(
                config=PipelineConfig(
                    mode=mode,  # type: ignore[arg-type]
                    name=run_name,
                    shot=ShotMetaConfig(shot_id=shot_id, frame=frame_num, delay_ps=delay_ps, energy_j=energy_j),
                    physics=phys_cfg,
                    preprocess=prep_cfg,
                    faraday=faraday_cfg,
                    abel=abel_cfg,
                    magnetic=mag_cfg,
                    currents=cur_cfg,
                    outputs=outputs_cfg,
                ),
                grid=grid,
                constants=constants,
                phase_raw=phase_grid,
                phase_sym=phase_sym,
                density_cm3=density,
                linear_density_cm1=lin_dens,
                total_particles=n_tot,
                particles_before_tcc=n_bef,
                particles_after_tcc=n_aft,
                angle_raw=angle_raw,
                prepared_angle=prepared_angle,
                plasma_mask=plasma_mask,
                contour_mask=contour_mask,
                b_field_mg=b_masked,
                b_field_unmasked_mg=b_unmasked,
                currents=currents_res,
            )

            with c_v6:
                m1, m2, m3 = st.columns(3)
                m1.metric("Peak direct I_z [MA]", f"{currents_res.i_z_dir.max() / 1e6:.3f}")
                m2.metric("Peak return I_z [MA]", f"{currents_res.i_z_ret.min() / 1e6:.3f}")
                m3.metric("Total magnetic energy E_B [J]", f"{currents_res.total_energy_j:.4f}")

                fig_cur_z, fig_cur_r, fig_energy = plot_currents_1d(temp_result)
                st.pyplot(fig_cur_z)
                _download_fig_button(fig_cur_z, f"{run_name}_currents_z", key="dl_cz")

                st.pyplot(fig_cur_r)
                _download_fig_button(fig_cur_r, f"{run_name}_currents_r", key="dl_cr")

                st.pyplot(fig_energy)
                _download_fig_button(fig_energy, f"{run_name}_energy", key="dl_en")

                c_jz1, c_jz2 = st.columns(2)
                with c_jz1:
                    fig_jz_dir = plot_2d_field(
                        np.maximum(currents_res.jz_masked, 0.0),
                        grid,
                        r"Direct axial current density $j_z > 0$",
                        r"$j_z$ [A/m$^2$]",
                        scale=j_scale,
                        vmin=j_vmin,
                        cmap=PLASMA_CMAP,
                        z_limit_um=z_lim_um,
                        r_limit_um=r_lim_um,
                    )
                    st.pyplot(fig_jz_dir)
                    _download_fig_button(fig_jz_dir, f"{run_name}_jz_direct", key="dl_jz_dir")
                with c_jz2:
                    fig_jz_ret = plot_2d_field(
                        np.maximum(-currents_res.jz_masked, 0.0),
                        grid,
                        r"Return axial current density $j_z < 0$",
                        r"$|j_z|$ [A/m$^2$]",
                        scale=j_scale,
                        vmin=j_vmin,
                        cmap=PLASMA_CMAP,
                        z_limit_um=z_lim_um,
                        r_limit_um=r_lim_um,
                    )
                    st.pyplot(fig_jz_ret)
                    _download_fig_button(fig_jz_ret, f"{run_name}_jz_return", key="dl_jz_ret")

                c_jr1, c_jr2 = st.columns(2)
                with c_jr1:
                    fig_jr_away = plot_2d_field(
                        np.maximum(currents_res.jr_masked, 0.0),
                        grid,
                        r"Away radial current density $j_r > 0$",
                        r"$j_r$ [A/m$^2$]",
                        scale=j_scale,
                        vmin=j_vmin,
                        cmap=PLASMA_CMAP,
                        z_limit_um=z_lim_um,
                        r_limit_um=r_lim_um,
                    )
                    st.pyplot(fig_jr_away)
                    _download_fig_button(fig_jr_away, f"{run_name}_jr_away", key="dl_jr_away")
                with c_jr2:
                    fig_jr_ret = plot_2d_field(
                        np.maximum(-currents_res.jr_masked, 0.0),
                        grid,
                        r"Return radial current density $j_r < 0$",
                        r"$|j_r|$ [A/m$^2$]",
                        scale=j_scale,
                        vmin=j_vmin,
                        cmap=PLASMA_CMAP,
                        z_limit_um=z_lim_um,
                        r_limit_um=r_lim_um,
                    )
                    st.pyplot(fig_jr_ret)
                    _download_fig_button(fig_jr_ret, f"{run_name}_jr_return", key="dl_jr_ret")

                fig_vec = plot_current_vectors(temp_result)
                st.pyplot(fig_vec)
                _download_fig_button(fig_vec, f"{run_name}_vectors_rz", key="dl_vec")

                if currents_res.b_from_current_mg is not None:
                    fig_chk = Figure(figsize=(8.0, 2.8))
                    ax_c = fig_chk.add_subplot(111)
                    z_sl6 = st.slider("Z slice for Ampère check j_z → B_φ [px]", 0, grid_size - 1, min(100, grid_size - 1), key="slice_chk")
                    ax_c.plot(grid.r_um, b_masked[:, z_sl6], lw=2.0, label="Original B_φ")
                    ax_c.plot(grid.r_um, currents_res.b_from_current_mg[:, z_sl6], lw=1.8, ls="--", label="Reconstructed from j_z (Ampère)")
                    ax_c.set_xlim(-r_lim_um, r_lim_um)
                    ax_c.set_xlabel("r [μm]")
                    ax_c.set_ylabel("B_φ [MG]")
                    ax_c.set_title("Ampère circulation self-consistency check")
                    ax_c.grid(True, alpha=0.3)
                    ax_c.legend()
                    fig_chk.tight_layout()
                    st.pyplot(fig_chk)

    # =======================================================================
    # FINAL TAB: Manual Export & YAML Config Download (ZERO auto-saving!)
    # =======================================================================
    resolved_inputs.angle_source = angle_source  # type: ignore[assignment]
    final_cfg = PipelineConfig(
        mode=mode,  # type: ignore[arg-type]
        name=run_name,
        shot=ShotMetaConfig(shot_id=shot_id, frame=frame_num, delay_ps=delay_ps, energy_j=energy_j),
        inputs=resolved_inputs,
        physics=phys_cfg,
        preprocess=prep_cfg,
        faraday=faraday_cfg,
        abel=abel_cfg,
        magnetic=mag_cfg,
        currents=cur_cfg,
        outputs=outputs_cfg,
    )
    full_result = PipelineResult(
        config=final_cfg,
        grid=grid,
        constants=constants,
        phase_raw=phase_grid,
        phase_sym=phase_sym,
        density_cm3=density,
        linear_density_cm1=lin_dens,
        total_particles=n_tot,
        particles_before_tcc=n_bef,
        particles_after_tcc=n_aft,
        angle_raw=angle_raw,
        prepared_angle=prepared_angle,
        b_field_mg=b_masked,
        b_field_unmasked_mg=b_unmasked,
        currents=currents_res,
    )

    with tabs[-1]:
        st.subheader("Manual Export & YAML Config")
        st.info("Auto-saving is disabled. Download individual plots above, or export selected files below.")

        yaml_text = yaml.safe_dump(asdict(final_cfg), sort_keys=False, allow_unicode=True)
        st.download_button(
            "Download YAML config (reproducible CLI run)",
            data=yaml_text.encode("utf-8"),
            file_name=f"{run_name}.yaml",
            mime="text/yaml",
        )

        with st.expander("Preview YAML config"):
            st.code(yaml_text, language="yaml")

        st.divider()
        save_dir = st.text_input("Output folder on disk", value=f"outputs/{run_name}_gui")
        c_s1, c_s2, c_s3 = st.columns(3)
        do_save_plots = c_s1.checkbox("Plots (.png)", value=True)
        do_save_npz = c_s2.checkbox("Arrays (.npz)", value=True)
        do_save_dat = c_s3.checkbox("3-column .dat (Origin)", value=False)
        save_dpi = st.select_slider("Plot DPI", options=[150, 300, 500], value=300)

        if st.button("Save selected artifacts to disk", type="primary"):
            final_cfg.outputs.output_dir = save_dir
            final_cfg.outputs.save_plots = do_save_plots
            final_cfg.outputs.save_npz = do_save_npz
            final_cfg.outputs.save_xyz_dat = do_save_dat
            final_cfg.outputs.dpi = int(save_dpi)
            written = export_results(full_result, output_dir=save_dir)
            if do_save_plots:
                written.extend(save_all_plots(full_result, output_dir=save_dir))
            st.success(f"Saved {len(written)} file(s) to {Path(save_dir).resolve()}")
            for p in written:
                st.text(f"  • {p.name}")

    st.divider()
    st.caption(
        "© Iurii Kochetkov · Complex Interferometry Studio · "
        "Based on [Phys. Plasmas 28, 102110 (2021)](https://pubs.aip.org/aip/pop/article/28/10/102110/107633/Complex-interferometry-of-magnetized-plasma) · Licensed under CC BY-NC-SA 4.0 (non-commercial use)."
    )


if __name__ == "__main__":
    main()
