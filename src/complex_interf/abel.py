"""Vectorized forward and inverse Abel transforms for axisymmetric diagnostics.

Supports four inverse methods matching (and vectorizing) the legacy pipeline:
  - "step":       piecewise-constant annular shells (legacy `linear_consideration`)
  - "linear_mod": piecewise-linear/log-weighted shells (legacy `linear_consideration_mod`)
  - "gegenbauer": even Gegenbauer polynomial expansion (legacy `Gegenberg_abel`)
  - "gradient":   direct numerical integral of dS/dy (legacy `method=4`)

All matrix-based methods construct their radial operator once and solve all
axial columns simultaneously via BLAS/LAPACK (`scipy.linalg.solve_triangular`),
giving ~1000x speedup over nested Python loops with machine-precision parity.
"""

from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.ndimage import shift as nd_shift
from scipy.special import binom, eval_gegenbauer

from complex_interf.config import AbelMethodType


@lru_cache(maxsize=512)
def _step_matrix(n_r: int) -> np.ndarray:
    """Upper-triangular chord-length matrix for piecewise-constant Abel inversion."""
    i = np.arange(n_r, dtype=np.float64)[:, None]
    k = np.arange(n_r, dtype=np.float64)[None, :]
    mask = k >= i
    m = np.zeros((n_r, n_r), dtype=np.float64)
    i_m = np.broadcast_to(i, (n_r, n_r))[mask]
    k_m = np.broadcast_to(k, (n_r, n_r))[mask]
    m[mask] = 2.0 * (np.sqrt((k_m + 1.0) ** 2 - i_m**2) - np.sqrt(np.maximum(k_m**2 - i_m**2, 0.0)))
    return m


def _b_term(i: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Helper B(i, k) for `linear_mod` Abel inversion (matching legacy `Post_IDEA.py`)."""
    s1 = np.sqrt(np.maximum((k + 1.0) ** 2 - i**2, 0.0))
    s0 = np.sqrt(np.maximum(k**2 - i**2, 0.0))
    term = (k + 1.0) * s1 - k * s0
    nonzero = i > 0
    if np.any(nonzero):
        num = (k[nonzero] + 1.0) + s1[nonzero]
        den = k[nonzero] + s0[nonzero]
        term[nonzero] -= (i[nonzero] ** 2) * np.log(num / den)
    return term


@lru_cache(maxsize=512)
def _linear_mod_matrix(n_r: int) -> np.ndarray:
    """Upper-triangular matrix for modified linear Abel inversion (`linear_consideration_mod`)."""
    i = np.arange(n_r, dtype=np.float64)[:, None]
    k = np.arange(n_r, dtype=np.float64)[None, :]
    m = np.zeros((n_r, n_r), dtype=np.float64)

    diag = k == i
    i_d = np.broadcast_to(i, (n_r, n_r))[diag]
    k_d = np.broadcast_to(k, (n_r, n_r))[diag]
    m[diag] = _b_term(i_d, k_d)

    above = k > i
    i_a = np.broadcast_to(i, (n_r, n_r))[above]
    k_a = np.broadcast_to(k, (n_r, n_r))[above]
    m[above] = _b_term(i_a, k_a) - _b_term(i_a, k_a - 1.0)
    return m


def _double_factorial(n: int) -> int:
    res = 1
    while n > 0:
        res *= n
        n -= 2
    return res


@lru_cache(maxsize=512)
def _gegenbauer_operator(n_full: int, order: int) -> np.ndarray:
    """Precompute linear operator mapping full symmetric profile S(y) -> Abel^-1[S](r).

    Exact vectorized equivalent of legacy `Gegenberg_approx` + `Gegenberg_abel`.
    """
    k = order
    x = 2.0 * np.arange(n_full, dtype=np.float64) / n_full - 1.0
    weight = np.sqrt(np.maximum(1.0 - x**2, 0.0))
    dx = 2.0 / n_full

    # Projection matrix P[j, i] such that B = P @ S
    p_mat = np.zeros((k + 1, n_full), dtype=np.float64)
    for j in range(k + 1):
        g = eval_gegenbauer(2 * j, 1.5, x)
        norm = (4 * j + 3) / (2.0 * (2 * j + 1) * (2 * j + 2))
        p_mat[j, :] = norm * g * weight * dx

    # Alpha table
    alpha = np.zeros((k + 1, k + 1), dtype=np.float64)
    for j in range(k + 1):
        for n in range(j + 1):
            alpha[n, j] = (
                ((-0.5) ** (j - n))
                * _double_factorial(2 * (j + n) + 1)
                / (math.factorial(2 * n) * math.factorial(j - n))
            )

    # Solve triangular system for matrix T such that gamma = T @ B
    t_mat = np.zeros((k + 1, k + 1), dtype=np.float64)
    for p in range(k, -1, -1):
        summa2 = sum(
            binom(p, n) * ((-1.0) ** (p - n)) / (p - n + 0.5)
            for n in range(p + 1)
        )
        rhs = alpha[p, :].copy()
        for l_idx in range(p + 1, k + 1):
            summa4 = sum(
                binom(l_idx, n) * binom(l_idx - n, l_idx - p) * ((-1.0) ** (2 * l_idx - n - p)) / (l_idx - n + 0.5)
                for n in range(l_idx + 1)
            )
            rhs -= summa4 * t_mat[l_idx, :]
        t_mat[p, :] = rhs / summa2

    # Vandermonde evaluation matrix V[R, l] = x[R]^(2*l)
    v_mat = np.column_stack([x ** (2 * l_idx) for l_idx in range(k + 1)])
    return v_mat @ t_mat @ p_mat


@lru_cache(maxsize=512)
def _gradient_kernel(n_r: int) -> np.ndarray:
    """Cached shell integral kernel of 1/sqrt(y^2 - r_i^2) over [y_k, y_{k+1}] for gradient Abel."""
    i_grid, k_grid = np.meshgrid(
        np.arange(n_r, dtype=np.float64) + 0.5,
        np.arange(n_r, dtype=np.float64),
        indexing="ij",
    )
    y_hi = k_grid + 1.0
    y_lo = np.maximum(k_grid, i_grid)
    kernel = np.zeros((n_r, n_r), dtype=np.float64)
    valid = y_hi > i_grid
    kernel[valid] = np.arccosh(y_hi[valid] / i_grid[valid]) - np.arccosh(
        np.maximum(y_lo[valid] / i_grid[valid], 1.0)
    )
    return kernel


def abel_invert_half(
    s_half: np.ndarray,
    method: AbelMethodType = "linear_mod",
    dr_cm: float = 1.0,
    gegenbauer_order: int = 18,
) -> np.ndarray:
    """Invert radial Abel profiles for the positive half `r >= 0`.

    Parameters
    ----------
    s_half:
        Array of shape `(n_r,)` or `(n_r, n_cols)` containing projected data
        from the symmetry axis (`i = 0`) to the outer boundary (`i = n_r - 1`).
    method:
        Inversion algorithm ("step", "linear_mod", "gegenbauer", "gradient").
    dr_cm:
        Radial pixel spacing [cm] (used only for "gradient" method; matrix
        methods return dimensionless f_norm such that physical f = f_norm / R_cm,
        matching legacy convention).

    Returns
    -------
    f_norm:
        Normalized Abel-inverted profile of same shape as `s_half`.
        Divide by `R_cm = n_r * dr_cm` to obtain physical Abel^-1[S](r) in `[S]/cm`
        (for `method="gradient"`, result is multiplied by `R_cm` so all 4 methods
        share the exact same normalization!).
    """
    is_1d = s_half.ndim == 1
    s_2d = s_half[:, None] if is_1d else np.asarray(s_half, dtype=np.float64)
    n_r, _ = s_2d.shape

    if method == "step":
        mat = _step_matrix(n_r)
        out = solve_triangular(mat, n_r * s_2d, lower=False, check_finite=False)
    elif method == "linear_mod":
        mat = _linear_mod_matrix(n_r)
        out = solve_triangular(mat, n_r * s_2d, lower=False, check_finite=False)
    elif method == "gegenbauer":
        # Build full symmetric profile [-R, +R] of length 2*n_r
        s_full = np.vstack([s_2d[::-1, :], s_2d])
        op = _gegenbauer_operator(2 * n_r, gegenbauer_order)
        f_full = op @ s_full
        out = f_full[n_r:, :]
    elif method == "gradient":
        # Direct integral f(r) = -(1/π) ∫_r^R (dS/dy) / sqrt(y^2 - r^2) dy
        r_cm = n_r * dr_cm
        ds_dy = np.gradient(s_2d, dr_cm, axis=0)
        kernel = _gradient_kernel(n_r)
        # Convert physical [S]/cm back to normalized convention (* R_cm)
        out = (-(1.0 / math.pi) * (kernel @ ds_dy)) * r_cm
    else:
        raise ValueError(f"Unknown Abel method '{method}'. Expected step, linear_mod, gegenbauer, or gradient.")

    return out[:, 0] if is_1d else out


def _is_half_pixel_centered(arr: np.ndarray, z0: int, z1: int) -> bool:
    """Detect whether a 2D array's symmetry axis lies at `(ny - 1) / 2` (between `half - 1` and `half`)
    rather than on integer row `half`.
    """
    half = arr.shape[0] // 2
    if half < 2 or z1 <= z0:
        return False
    sl = slice(z0, z1)
    diff_even = float(np.linalg.norm(arr[half - 1, sl] - arr[half, sl]))
    diff_odd = float(np.linalg.norm(arr[half - 1, sl] - arr[half + 1, sl]))
    if diff_odd == 0.0:
        return diff_even == 0.0 and float(np.linalg.norm(arr[half, sl])) > 0.0
    return diff_even <= 0.1 * diff_odd


def _resample_int_to_half_1d_or_2d(f_int: np.ndarray) -> np.ndarray:
    """Resample radial half-profile `f(r = 0, 1, 2, ...)` onto half-integer nodes `r = 0.5, 1.5, 2.5, ...`."""
    is_1d = f_int.ndim == 1
    arr = f_int[:, None] if is_1d else f_int
    n_r = arr.shape[0]
    if n_r < 2:
        return f_int
    # Even-symmetric mirror around r = 0 so spline slope at r = 0 is zero
    ext = np.vstack([arr[1:][::-1, :], arr])  # row `n_r - 1` is r = 0
    shifted = nd_shift(ext, shift=(-0.5, 0.0), order=3, mode="nearest")
    out = shifted[n_r - 1 : 2 * n_r - 1, :]
    return out[:, 0] if is_1d else out


def abel_invert_2d(
    projected: np.ndarray,
    method: AbelMethodType = "linear_mod",
    dr_cm: float = 3.66e-4,
    z_start: int = 0,
    z_end: int | None = None,
    boundary_mode: str = "border",
    boundary_threshold: float = 0.1,
    gegenbauer_order: int = 18,
    auto_subpixel: bool = True,
    radii_override_px: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform axisymmetric inverse Abel transform on a symmetric 2D array `(ny, nz)`.

    When `auto_subpixel=True` (default), automatically detects if the input array is
    symmetric around the half-pixel midline `(ny - 1) / 2` (`row[half-1] ≈ row[half]`)
    and aligns input/output nodes for `step` (+0.5 px in) and `linear_mod` (+0.5 px in,
    -0.5 px out) so all methods return values on the exact same radial grid as the input.
    When `radii_override_px` is provided (length `nz`), each column is inverted out to
    its exact specified radius (grouped by equal radius for vectorized speed).

    Returns
    -------
    f_phys:
        Physical Abel-inverted array in `[projected] / cm`, symmetric around virtual axis `(ny-1)/2`.
    radii_px:
        1D integer array of length `nz` giving the effective outer radius (in pixels) used per column.
    """
    arr = np.asarray(projected, dtype=np.float64)
    ny, nz = arr.shape
    half = ny // 2
    z0 = max(0, z_start)
    z1 = nz if z_end is None else min(nz, z_end)

    f_phys = np.zeros((ny, nz), dtype=np.float64)
    radii_px = np.zeros(nz, dtype=np.int32)

    align_in = auto_subpixel and method in ("step", "linear_mod") and _is_half_pixel_centered(arr, z0, z1)
    align_out = align_in and method == "linear_mod"
    if align_in:
        work_slice = nd_shift(arr[:, z0:z1], shift=(0.5, 0.0), order=3, mode="nearest")
    else:
        work_slice = arr[:, z0:z1]

    def _solve_grouped(col_radii: np.ndarray) -> None:
        # Group columns sharing the same outer radius n_r for vectorized triangular solves
        unique_r = np.unique(col_radii)
        for n_r_val in unique_r:
            n_r = int(n_r_val)
            if n_r < 4:
                continue
            local_cols = np.flatnonzero(col_radii == n_r)
            s_grp = work_slice[half : half + n_r, local_cols]
            f_norm = abel_invert_half(s_grp, method=method, dr_cm=dr_cm, gegenbauer_order=gegenbauer_order)
            f_half = f_norm / (n_r * dr_cm)
            if align_out:
                f_half = _resample_int_to_half_1d_or_2d(f_half)
            abs_cols = z0 + local_cols
            f_phys[half : half + n_r, abs_cols] = f_half
            f_phys[half - n_r : half, abs_cols] = f_half[::-1, :]
            radii_px[abs_cols] = n_r

    if radii_override_px is not None:
        r_ov = np.clip(np.asarray(radii_override_px[z0:z1], dtype=np.int32), 0, half - 1)
        _solve_grouped(r_ov)
    elif boundary_mode == "border":
        n_r = half - 1
        s_half = work_slice[half : half + n_r, :]
        f_norm = abel_invert_half(s_half, method=method, dr_cm=dr_cm, gegenbauer_order=gegenbauer_order)
        r_cm = n_r * dr_cm
        f_half = f_norm / r_cm
        if align_out:
            f_half = _resample_int_to_half_1d_or_2d(f_half)
        f_phys[half : half + n_r, z0:z1] = f_half
        f_phys[half - n_r : half, z0:z1] = f_half[::-1, :]
        radii_px[z0:z1] = n_r
    elif boundary_mode == "absolute":
        col_radii = np.zeros(z1 - z0, dtype=np.int32)
        for local_idx in range(z1 - z0):
            above = np.flatnonzero(work_slice[half:, local_idx] >= boundary_threshold)
            if len(above) >= 4:
                col_radii[local_idx] = min(int(above[-1]) + 1, half - 1)
        _solve_grouped(col_radii)
    else:
        raise ValueError(f"Unknown boundary_mode '{boundary_mode}'. Expected 'border' or 'absolute'.")

    return f_phys, radii_px


def forward_abel_scalar(f_2d: np.ndarray, dr_cm: float) -> np.ndarray:
    """Forward scalar Abel transform of a symmetric 2D radial field `f(r, z)`.

    Computes `S(y, z) = 2 ∫_y^R f(r, z) * r / sqrt(r^2 - y^2) dr` on the virtual
    half-pixel grid `y_i = (i + 0.5) * dr_cm`, using exact shell chord integrals.
    """
    arr = np.asarray(f_2d, dtype=np.float64)
    ny, nz = arr.shape
    half = ny // 2
    f_half = arr[half:, :]

    # Exact chord integral 2 ∫_{r_k}^{r_{k+1}} r / sqrt(r^2 - y_i^2) dr
    # = 2 * [sqrt(r_{k+1}^2 - y_i^2) - sqrt(max(r_k^2 - y_i^2, 0))]
    # with y_i = (i + 0.5) and bin edges r_k = k, r_{k+1} = k + 1:
    i_grid, k_grid = np.meshgrid(
        np.arange(half, dtype=np.float64) + 0.5,
        np.arange(half, dtype=np.float64),
        indexing="ij",
    )
    r_hi = k_grid + 1.0
    r_lo = np.maximum(k_grid, i_grid)
    mat = np.zeros((half, half), dtype=np.float64)
    valid = r_hi > i_grid
    mat[valid] = 2.0 * (
        np.sqrt(r_hi[valid] ** 2 - i_grid[valid] ** 2)
        - np.sqrt(np.maximum(r_lo[valid] ** 2 - i_grid[valid] ** 2, 0.0))
    )

    s_half = (mat @ f_half) * dr_cm
    out = np.zeros((ny, nz), dtype=np.float64)
    out[half:, :] = s_half
    out[:half, :] = s_half[::-1, :]
    return out


def forward_abel_faraday_integral(ne_times_b_2d: np.ndarray, dr_cm: float) -> np.ndarray:
    """Forward toroidal Faraday integral of a symmetric 2D field `n_e(r, z) * B_φ(r, z)`.

    Computes `I_F(y, z) = y * ∫_y^R (n_e(r, z) B_φ(r, z)) / sqrt(r^2 - y^2) dr`
    (units: `[n_e * B] * cm`) using exact analytical `arccosh` shell integrals so
    the integrable `1 / sqrt(r^2 - y^2)` singularity is handled with zero truncation error.

    The output is antisymmetric around the axis: positive for `y > 0` (`row >= half`)
    and negative for `y < 0` (`row < half`).
    """
    arr = np.asarray(ne_times_b_2d, dtype=np.float64)
    ny, nz = arr.shape
    half = ny // 2
    g_half = arr[half:, :]

    # Impact parameters y_i = (i + 0.5) * dr_cm, radial shell edges r_k = k * dr_cm, r_{k+1} = (k+1) * dr_cm
    i_grid, k_grid = np.meshgrid(
        np.arange(half, dtype=np.float64) + 0.5,
        np.arange(half, dtype=np.float64),
        indexing="ij",
    )
    r_hi = k_grid + 1.0
    r_lo = np.maximum(k_grid, i_grid)
    mat = np.zeros((half, half), dtype=np.float64)
    valid = r_hi > i_grid
    # y_i * ∫ dr / sqrt(r^2 - y_i^2) = y_i * (arccosh(r_hi/y_i) - arccosh(r_lo/y_i))
    mat[valid] = i_grid[valid] * (
        np.arccosh(r_hi[valid] / i_grid[valid]) - np.arccosh(np.maximum(r_lo[valid] / i_grid[valid], 1.0))
    )

    int_half = (mat @ g_half) * dr_cm
    out = np.zeros((ny, nz), dtype=np.float64)
    out[half:, :] = int_half
    out[:half, :] = -int_half[::-1, :]
    return out
