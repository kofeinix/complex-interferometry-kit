"""Command-line interface for running pipelines and synthetic benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import matplotlib

matplotlib.use("Agg")

from complex_interf.config import (
    AbelConfig,
    CurrentsConfig,
    FaradayConfig,
    MagneticConfig,
    OutputsConfig,
    PhysicsConfig,
    PipelineConfig,
    PreprocessConfig,
    load_config,
)
from complex_interf.pipeline import export_results, run_pipeline
from complex_interf.plotting import save_all_plots
from complex_interf.synthetic import compare_fields, generate_synthetic_benchmark


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.output_dir:
        cfg.outputs.output_dir = args.output_dir
    if args.no_plots:
        cfg.outputs.save_plots = False

    print("=" * 68)
    print(cfg.describe_contract())
    print("=" * 68)

    result = run_pipeline(cfg)
    written = export_results(result)
    if cfg.outputs.save_plots:
        written.extend(save_all_plots(result))

    print("\nSummary:")
    if result.density_cm3 is not None:
        print(f"  Max density: {result.density_cm3.max():.3e} cm^-3")
    if result.total_particles is not None:
        if cfg.physics.tcc_z_px is not None:
            print(
                f"  Total electrons: {result.total_particles:.3e} "
                f"(before TCC: {result.particles_before_tcc:.3e}, after TCC: {result.particles_after_tcc:.3e})"
            )
        else:
            print(f"  Total electrons: {result.total_particles:.3e}")
    if result.b_field_mg is not None:
        print(f"  B_phi range: [{result.b_field_mg.min():.3f}, {result.b_field_mg.max():.3f}] MG")
    if result.currents is not None:
        print(
            f"  Max |I_z|: dir={result.currents.i_z_dir.max()/1e6:.3f} MA, "
            f"ret={result.currents.i_z_ret.min()/1e6:.3f} MA"
        )
        print(f"  Total magnetic energy: {result.currents.total_energy_j:.4f} J")
    print(f"  Saved {len(written)} artifact(s) to {Path(cfg.outputs.output_dir).resolve()}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    truth = generate_synthetic_benchmark(
        grid_size=args.grid_size,
        wavelength_nm=args.wavelength_nm,
        pixel_size_um=args.pixel_size_um,
        b_peak_mg=args.b_peak_mg,
        init_angle_deg=args.init_angle_deg,
        carrier_freq_z=args.carrier_freq_z,
        noise_level=args.noise,
    )
    cfg = PipelineConfig(
        mode="plasma_magnetic",
        name=f"synthetic_{args.wavelength_nm:g}nm",
        physics=PhysicsConfig(
            wavelength_nm=args.wavelength_nm,
            pixel_size_um=args.pixel_size_um,
        ),
        preprocess=PreprocessConfig(
            grid_size=args.grid_size,
            resize_to_grid=False,
            clamp_negative_phase=True,
            symmetry_half="none",
        ),
        faraday=FaradayConfig(
            init_angle_deg=args.init_angle_deg,
            analyzer_convention="crossed_plus",
            fft_window_y=args.fft_window_y,
            fft_window_z=args.fft_window_z,
            fft_window_shape=args.fft_window_shape,
            fft_border_px=128,
            fft_border_mode="mirror",
            part="down",
            axis_correction="none",
            ignore_border=True,
        ),
        abel=AbelConfig(method=args.abel_method, boundary_mode="border"),
        magnetic=MagneticConfig(density_threshold_cm3=1.0e18, ignore_border=True),
        currents=CurrentsConfig(enabled=True, apply_nec_limit=False, verify_circulation=True),
        outputs=OutputsConfig(output_dir=args.output_dir, save_plots=not args.no_plots, save_npz=True),
    )

    print("=" * 68)
    print(f"Synthetic round-trip benchmark (Phys. Plasmas 28, 102110) | grid={args.grid_size}, λ={args.wavelength_nm} nm")
    print("=" * 68)

    # 1. Exact-angle round-trip (isolates Abel + B_phi accuracy)
    res_exact = run_pipeline(
        cfg,
        phase_override=truth.phase_fringes,
        angle_override=truth.angle_rad,
    )
    # 2. Full interferogram FFT round-trip (uses exponential on-axis correction as in Phys. Plasmas 28, 102110)
    cfg.faraday.axis_correction = "exponential"
    cfg.faraday.fft_border_mode = "mirror"
    res_full = run_pipeline(
        cfg,
        phase_override=truth.phase_fringes,
        shot_image_override=truth.shot_interferogram,
        ref_image_override=truth.ref_interferogram,
    )

    mask = truth.density_cm3 > cfg.magnetic.density_threshold_cm3
    m_ne = compare_fields(res_exact.density_cm3, truth.density_cm3, mask=mask)
    m_b_exact = compare_fields(res_exact.b_field_mg, truth.b_field_mg, mask=mask)
    m_ang_fft = compare_fields(res_full.angle_raw, truth.angle_rad, mask=mask)
    m_b_fft = compare_fields(res_full.b_field_mg, truth.b_field_mg, mask=mask)
    m_circ = compare_fields(res_exact.currents.b_from_current_mg, res_exact.b_field_mg, mask=mask)

    for label, m in [
        ("Density n_e (Abel)", m_ne),
        ("B_phi (exact angle -> Abel)", m_b_exact),
        ("Faraday angle (FFT + Malus)", m_ang_fft),
        ("B_phi (full FFT -> Abel)", m_b_fft),
        ("Circulation check (j_z -> B_phi)", m_circ),
    ]:
        print(
            f"  {label:34s} | rel_L2={m.rel_l2_pct:6.2f}% | "
            f"peak_diff={m.max_val_diff_pct:5.2f}% | r={m.pearson_r:.5f} | SSIM={m.ssim:.5f}"
        )

    if not args.no_plots:
        export_results(res_full)
        save_all_plots(res_full)
        print(f"\nSaved benchmark plots to {Path(args.output_dir).resolve()}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    gui_path = Path(__file__).with_name("gui.py")
    cmd = [sys.executable, "-m", "streamlit", "run", str(gui_path), "--server.port", str(args.port)]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="complex-interf",
        description="Complex interferometry pipeline for magnetized plasma and gas-jet diagnostics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run pipeline from a YAML configuration file.")
    p_run.add_argument("--config", "-c", required=True, help="Path to YAML config file.")
    p_run.add_argument("--output-dir", "-o", default=None, help="Override output directory.")
    p_run.add_argument("--no-plots", action="store_true", help="Skip PNG figure generation.")
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser("benchmark", help="Run synthetic round-trip benchmark (Phys. Plasmas 28, 102110).")
    p_bench.add_argument("--grid-size", type=int, default=512)
    p_bench.add_argument("--wavelength-nm", type=float, default=808.0)
    p_bench.add_argument("--pixel-size-um", type=float, default=3.66)
    p_bench.add_argument("--b-peak-mg", type=float, default=0.5)
    p_bench.add_argument("--init-angle-deg", type=float, default=5.0)
    p_bench.add_argument("--carrier-freq-z", type=float, default=0.22)
    p_bench.add_argument("--fft-window-y", type=int, default=45)
    p_bench.add_argument("--fft-window-z", type=int, default=25)
    p_bench.add_argument("--fft-window-shape", default="tukey", choices=["rect", "tukey", "hann", "gaussian"])
    p_bench.add_argument("--abel-method", default="step", choices=["step", "linear_mod", "gegenbauer", "gradient"])
    p_bench.add_argument("--noise", type=float, default=0.0, help="Gaussian noise std fraction (e.g. 0.02).")
    p_bench.add_argument("--output-dir", "-o", default="outputs/synthetic_benchmark")
    p_bench.add_argument("--no-plots", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_gui = sub.add_parser("gui", help="Launch interactive Streamlit GUI.")
    p_gui.add_argument("--port", type=int, default=8501, help="Local port for Streamlit server.")
    p_gui.set_defaults(func=_cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
