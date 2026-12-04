"""Faraday rotation angle extraction (2D FFT low-pass + Malus law) and Abel preparation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.ndimage import uniform_filter
from scipy.signal.windows import tukey

from complex_interf.config import FaradayConfig


def normalize_brightness(
    shot_image: np.ndarray,
    ref_image: np.ndarray,
    roi: list[int] | None = None,
) -> tuple[np.ndarray, float]:
    """Scale `shot_image` so its mean intensity in the background ROI matches `ref_image`."""
    shot = np.asarray(shot_image, dtype=np.float64)
    ref = np.asarray(ref_image, dtype=np.float64)
    if roi is not None and len(roi) == 4:
        y0, y1, z0, z1 = roi
        y0 = max(0, min(y0, shot.shape[0] - 1))
        y1 = max(y0 + 1, min(y1, shot.shape[0]))
        z0 = max(0, min(z0, shot.shape[1] - 1))
        z1 = max(z0 + 1, min(z1, shot.shape[1]))
        mean_shot = float(np.mean(shot[y0:y1, z0:z1]))
        mean_ref = float(np.mean(ref[y0:y1, z0:z1]))
    else:
        mean_shot = float(np.mean(shot))
        mean_ref = float(np.mean(ref))

    scale = mean_ref / mean_shot if abs(mean_shot) > 1e-12 else 1.0
    return shot * scale, scale


def _make_2d_window(h: int, w: int, shape: str) -> np.ndarray:
    """Build a 2D separable Fourier-domain low-pass window of size `(h, w)`."""
    if shape == "rect":
        return np.ones((h, w), dtype=np.float64)
    if shape == "tukey":
        wy = tukey(h, alpha=0.5)
        wz = tukey(w, alpha=0.5)
        return np.outer(wy, wz)
    if shape == "hann":
        return np.outer(np.hanning(h), np.hanning(w))
    if shape == "gaussian":
        yy = np.linspace(-2.2, 2.2, h)
        zz = np.linspace(-2.2, 2.2, w)
        return np.outer(np.exp(-0.5 * yy**2), np.exp(-0.5 * zz**2))
    raise ValueError(f"Unknown fft_window_shape '{shape}'. Expected rect, tukey, hann, or gaussian.")


def compute_fft_log_spectrum(
    image: np.ndarray,
    border_px: int = 300,
    border_mode: str = "zero",
) -> np.ndarray:
    """Return `log10(1 + |fftshift(fft2(padded))|)` for interactive FFT window selection."""
    arr = np.asarray(image, dtype=np.float64)
    if border_px > 0:
        pad_mode = "constant" if border_mode == "zero" else "reflect"
        padded = np.pad(arr, pad_width=border_px, mode=pad_mode)
    else:
        padded = arr
    spec = np.abs(fftshift(fft2(padded)))
    return np.log10(1.0 + spec)


def fft_lowpass_filter(
    image: np.ndarray,
    window_y: int,
    window_z: int,
    border_px: int = 300,
    border_mode: str = "zero",
    window_shape: str = "rect",
) -> np.ndarray:
    """Apply 2D FFT low-pass filter (replaces legacy `Anglefft.filterwindownp`)."""
    arr = np.asarray(image, dtype=np.float64)
    if border_px > 0:
        pad_mode = "constant" if border_mode == "zero" else "reflect"
        padded = np.pad(arr, pad_width=border_px, mode=pad_mode)
    else:
        padded = arr

    ny, nz = padded.shape
    cy, cz = ny // 2, nz // 2
    # Keep odd window (2*w + 1) strictly Hermitian-symmetric around DC (cy, cz) so ifft2 is purely real
    wy = max(1, min(window_y, cy, ny - 1 - cy))
    wz = max(1, min(window_z, cz, nz - 1 - cz))

    spectrum = fftshift(fft2(padded))
    filtered_spec = np.zeros_like(spectrum)
    win = _make_2d_window(2 * wy + 1, 2 * wz + 1, window_shape)
    filtered_spec[cy - wy : cy + wy + 1, cz - wz : cz + wz + 1] = (
        spectrum[cy - wy : cy + wy + 1, cz - wz : cz + wz + 1] * win
    )
    back = np.maximum(np.real(ifft2(ifftshift(filtered_spec))), 0.0)

    if border_px > 0:
        return back[border_px:-border_px, border_px:-border_px]
    return back


def extract_gamma(
    shot_image: np.ndarray,
    ref_image: np.ndarray,
    window_y: int = 100,
    window_z: int = 40,
    border_px: int = 300,
    border_mode: str = "zero",
    window_shape: str = "rect",
) -> np.ndarray:
    """Compute amplitude ratio `gamma = sqrt(2 * I_low / I_ref_low - 1)`."""
    img_low = fft_lowpass_filter(shot_image, window_y, window_z, border_px, border_mode, window_shape)
    ref_low = fft_lowpass_filter(ref_image, window_y, window_z, border_px, border_mode, window_shape)

    safe_ref = np.where(np.abs(ref_low) > 1e-15, ref_low, np.nan)
    inside = 2.0 * (img_low / safe_ref) - 1.0
    # Pixels with inside < 0 occur at/beyond Malus extinction (or strong refraction/absorption):
    # clamp to gamma = 0.0 (extinction boundary) rather than 1.0 (which caused artificial jumps to φ = 0).
    gamma = np.where(np.isfinite(inside), np.sqrt(np.maximum(inside, 0.0)), 1.0)
    gamma = np.nan_to_num(gamma, nan=1.0, posinf=1.0, neginf=0.0)
    return gamma


def gamma_to_angle(
    gamma: np.ndarray,
    init_angle_deg: float,
    convention: str = "crossed_plus",
) -> np.ndarray:
    """Invert Malus law to recover Faraday rotation angle φ(y, z) [rad].

    Conventions
    -----------
    - "crossed_plus":  φ0_rad = π/2 + init_angle_deg; φ = +arccos(γ cos φ0) - φ0
      (matches `UsingAddSiftodd11.py` / `for_cut_field.py`)
    - "crossed_minus": φ0_rad = -(π/2 + init_angle_deg); φ = -arccos(γ cos φ0) - φ0
      (matches early `MagneticFaraday.py`)
    - "parallel":      φ0_rad = init_angle_deg; φ = arcsin(γ sin φ0) - φ0
      (matches `reverse_interferogram.py` synthetic generator `sin(φ + φ0)`)
    """
    deg_rad = math.radians(init_angle_deg)
    if convention == "crossed_plus":
        phi0 = 0.5 * math.pi + deg_rad
        arg = np.clip(gamma * math.cos(phi0), -1.0, 1.0)
        angle = np.arccos(arg) - phi0
    elif convention == "crossed_minus":
        phi0 = -(0.5 * math.pi + deg_rad)
        arg = np.clip(gamma * math.cos(phi0), -1.0, 1.0)
        angle = -np.arccos(arg) - phi0
    elif convention == "parallel":
        phi0 = deg_rad
        arg = np.clip(gamma * math.sin(phi0), -1.0, 1.0)
        angle = np.arcsin(arg) - phi0
    else:
        raise ValueError(
            f"Unknown analyzer_convention '{convention}'. "
            "Expected 'crossed_plus', 'crossed_minus', or 'parallel'."
        )
    return np.nan_to_num(angle, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class PreparedAngle:
    """Result of Faraday angle symmetrization and y/R normalization before Abel inversion."""

    angle_modified: np.ndarray     # Axis-corrected, symmetrized φ(y, z)
    angle_normalized: np.ndarray   # φ(y, z) / (|y| / R) ready for scalar Abel inversion
    s_up: np.ndarray               # Upper half symmetrized
    s_up_norm: np.ndarray          # Upper half normalized
    s_down: np.ndarray             # Lower half symmetrized
    s_down_norm: np.ndarray        # Lower half normalized
    r_norm_px: np.ndarray | None = None  # Per-column normalization radius R [px] matching angle_normalized


def _apply_axis_correction(
    s: np.ndarray,
    cfg: FaradayConfig,
    func_shift: np.ndarray | None = None,
) -> np.ndarray:
    """Remove non-zero offset at the symmetry axis (`y = 0`) using the configured method.

    Every method zeroes BOTH innermost pixels (`half - 1` for upper half and `half`
    for lower half) symmetrically around the virtual axis `(ny - 1) / 2`, so neither
    `part='up'` nor `part='down'` leaves a residual on-axis offset that would diverge
    when dividing by `|y| / R`.
    """
    ny, _ = s.shape
    half = ny // 2
    axis_virt = 0.5 * (ny - 1)  # 511.5 for ny=1024
    out = s.copy()

    if cfg.axis_correction == "none":
        return out

    # Distance in pixels from the innermost pixel pair (d = 0 at rows `half-1` and `half`)
    d = np.maximum(np.abs(np.arange(ny, dtype=np.float64) - axis_virt) - 0.5, 0.0)

    # For antisymmetric signals φ(-y) = -φ(y) (interferogram FFTs), the continuous value at
    # the virtual axis y = 0 (halfway between rows `half-1` and `half`) is their midpoint:
    #   c = 0.5 * (out[half-1] + out[half]).
    # Subtracting c preserves the physical linear crossing ±ε at y = ±0.5 px while zeroing
    # φ(y = 0) = 0.5 * (out[half-1] + out[half]) == 0 exactly.
    # For pre-mirrored symmetric inputs φ(-y) = +φ(y) (legacy Angle.txt), subtract each
    # half's innermost pixel directly so both rows `half-1` and `half` become 0.
    is_antisym = bool(cfg.antisymmetric_input)
    if is_antisym:
        c = 0.5 * (out[half - 1, :] + out[half, :])[None, :]
        axis_offset = np.broadcast_to(c, out.shape)
    else:
        val_up = out[half - 1, :][None, :]
        val_down = out[half, :][None, :]
        axis_offset = np.empty_like(out)
        axis_offset[:half, :] = val_up
        axis_offset[half:, :] = val_down

    if cfg.axis_correction == "uniform":
        out -= axis_offset
    elif cfg.axis_correction == "exponential":
        # Smooth exponential decay equal to EXACTLY 1.0 at rows `half-1` and `half`
        profile = np.exp(-(d / max(half - 0.5, 1.0)) * cfg.exp_coeff)
        out -= axis_offset * profile[:, None]
    elif cfg.axis_correction == "gauss":
        sigma = max(cfg.gauss_sigma_px, 1e-6)
        profile = np.exp(-0.5 * (d / sigma) ** 2)
        out -= axis_offset * profile[:, None]
    elif cfg.axis_correction == "smooth_rectangle":
        a = max(1, cfg.line_half_width_px)
        rect = (d < a).astype(np.float64)
        g_idx = np.arange(-12, 13, dtype=np.float64)
        g = np.exp(-0.5 * (g_idx / 3.0) ** 2)
        g /= g.sum()
        conv = np.convolve(rect, g, mode="same")
        norm = max(conv[half], 1e-12)
        profile = np.clip(conv / norm, 0.0, 1.0)
        out -= axis_offset * profile[:, None]
    elif cfg.axis_correction == "line_zero":
        a = max(1, min(cfg.line_half_width_px, half - 1))
        if is_antisym:
            # Linear ramp through 0 at virtual axis y=0 (between half-1 and half)
            t_pos = (np.arange(0, a, dtype=np.float64)[:, None] + 0.5) / (a + 0.5)
            out[half : half + a, :] = out[half + a, :][None, :] * t_pos
            t_neg = (np.arange(a - 1, -1, -1, dtype=np.float64)[:, None] + 0.5) / (a + 0.5)
            out[half - a : half, :] = out[half - 1 - a, :][None, :] * t_neg
        else:
            # Linear ramp from 0 at `half` to `out[half + a]`, and from 0 at `half - 1` to `out[half - 1 - a]`
            t_pos = np.arange(0, a, dtype=np.float64)[:, None] / a
            out[half : half + a, :] = out[half + a, :][None, :] * t_pos
            t_neg = np.arange(a - 1, -1, -1, dtype=np.float64)[:, None] / a
            out[half - a : half, :] = out[half - 1 - a, :][None, :] * t_neg
    elif cfg.axis_correction == "phase_power":
        if func_shift is None:
            raise ValueError("axis_correction='phase_power' requires a reference density/phase field.")
        fs = uniform_filter(np.asarray(func_shift, dtype=np.float64), size=11)
        denom_up = np.where(np.abs(fs[half - 1, :]) > 1e-15, fs[half - 1, :], 1.0)
        denom_dn = np.where(np.abs(fs[half, :]) > 1e-15, fs[half, :], 1.0)
        ratio = np.zeros_like(fs)
        ratio[:half, :] = np.clip(fs[:half, :] / denom_up[None, :], 0.0, 2.0) ** 16
        ratio[half:, :] = np.clip(fs[half:, :] / denom_dn[None, :], 0.0, 2.0) ** 16
        # Guarantee exact zeroing even where density is zero
        ratio[half - 1, :] = 1.0
        ratio[half, :] = 1.0
        out -= axis_offset * ratio
    else:
        raise ValueError(f"Unknown axis_correction '{cfg.axis_correction}'")

    return out


def prepare_angle_for_abel(
    angle: np.ndarray,
    cfg: FaradayConfig,
    contour_mask: np.ndarray | None = None,
    func_shift: np.ndarray | None = None,
) -> PreparedAngle:
    """Symmetrize Faraday rotation angle φ(y, z) and normalize by |y|/R for Abel inversion.

    Vectorized equivalent of legacy `MagneticFaraday.findSknownaxis_virt` (for even grid N).
    """
    arr = np.asarray(angle, dtype=np.float64).copy()
    ny, nz = arr.shape
    half = ny // 2
    axis_virt = 0.5 * (ny - 1)  # 511.5 for ny=1024

    # Zero outermost 1-pixel border (matches legacy `S[1:-1, qwe] = angle1[1:-1, qwe]`)
    arr[0, :] = 0.0
    arr[-1, :] = 0.0

    # Axis offset correction (skip if input is already pre-corrected _Angle_Modified)
    if not cfg.already_symmetric:
        arr = _apply_axis_correction(arr, cfg, func_shift=func_shift)

    # Determine radial bounds per column (n_hi for lower half, n_lo for upper half)
    if cfg.ignore_border or contour_mask is None:
        n_hi = np.full(nz, ny - 2, dtype=np.int32)
        n_lo = np.full(nz, 1, dtype=np.int32)
    else:
        cm = np.asarray(contour_mask, dtype=bool)
        n_hi = np.full(nz, ny - 2, dtype=np.int32)
        n_lo = np.full(nz, 1, dtype=np.int32)
        for col in range(nz):
            pos_idx = np.flatnonzero(cm[half:, col])
            if len(pos_idx) > 0:
                n_hi[col] = half + int(pos_idx[-1])
            neg_idx = np.flatnonzero(cm[:half, col])
            if len(neg_idx) > 0:
                n_lo[col] = int(neg_idx[0])

    # Build lower-half (s_down, legacy Sright with sign flip in UsingAddSiftodd11)
    # and upper-half (s_up, legacy Sleft) symmetric arrays around virtual axis 511.5
    rows = np.arange(ny, dtype=np.float64)[:, None]
    dist_from_axis = np.abs(rows - axis_virt)  # >= 0.5 everywhere -> never divides by 0!

    s_down = np.zeros((ny, nz), dtype=np.float64)
    s_up = np.zeros((ny, nz), dtype=np.float64)

    up_sign = -1.0 if cfg.antisymmetric_input else 1.0
    for col in range(nz):
        hi = int(n_hi[col])
        lo = int(n_lo[col])
        # Lower half (rows >= half): preserve sign directly (matches legacy Sright = -Sright_raw)
        if hi > half:
            s_down[half:hi, col] = arr[half:hi, col]
            s_down[:half, col] = s_down[half:, col][::-1]
        # Upper half (rows < half): flip sign if input angle is antisymmetric across y=0
        if lo < half:
            s_up[lo:half, col] = up_sign * arr[lo:half, col]
            s_up[half:, col] = s_up[:half, col][::-1]

    r_down_1d = np.maximum(n_hi - (half - 1), 1).astype(np.float64)
    r_up_1d = np.maximum(half - n_lo, 1).astype(np.float64)

    s_down_norm = s_down / (dist_from_axis / r_down_1d[None, :])
    s_up_norm = s_up / (dist_from_axis / r_up_1d[None, :])

    if cfg.part == "down":
        ang_mod, ang_norm = s_down, s_down_norm
        r_used_1d = r_down_1d
    elif cfg.part == "up":
        ang_mod, ang_norm = s_up, s_up_norm
        r_used_1d = r_up_1d
    elif cfg.part == "both":
        # When averaging both halves, normalize both by a shared radius so R cancels cleanly in B_φ
        r_used_1d = np.maximum(r_down_1d, r_up_1d)
        ang_mod = 0.5 * (s_up + s_down)
        ang_norm = ang_mod / (dist_from_axis / r_used_1d[None, :])
    else:
        raise ValueError(f"Unknown faraday.part '{cfg.part}'. Expected 'up', 'down', or 'both'.")

    return PreparedAngle(
        angle_modified=ang_mod,
        angle_normalized=ang_norm,
        s_up=s_up,
        s_up_norm=s_up_norm,
        s_down=s_down,
        s_down_norm=s_down_norm,
        r_norm_px=r_used_1d,
    )
