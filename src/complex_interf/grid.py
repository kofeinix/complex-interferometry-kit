"""Coordinate grid construction and geometric resampling (replaces legacy xxyy.dat)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_erosion, zoom as nd_zoom

from complex_interf.config import PhysicsConfig


@dataclass(frozen=True)
class Grid2D:
    """Uniform 2D axisymmetric coordinate grid (r along axis 0, z along axis 1).

    For even height N (typically 1024), the symmetry axis lies at the virtual
    half-pixel coordinate `(N - 1) / 2` (i.e. 511.5 for N=1024), so row `N//2 - 1`
    and row `N//2` sit symmetrically at `-dr/2` and `+dr/2`.
    """

    ny: int
    nz: int
    dr_um: float
    dz_um: float
    z_offset_um: float = 0.0

    @property
    def axis_virtual(self) -> float:
        return 0.5 * (self.ny - 1)

    @property
    def half_ny(self) -> int:
        return self.ny // 2

    @property
    def r_um(self) -> np.ndarray:
        """Full vertical coordinate array [-R_max, +R_max] in micrometers (length ny)."""
        idx = np.arange(self.ny, dtype=np.float64) - self.axis_virtual
        return idx * self.dr_um

    @property
    def r_pos_um(self) -> np.ndarray:
        """Non-negative radial coordinates from virtual axis outward (length ny//2)."""
        return (np.arange(self.half_ny, dtype=np.float64) + 0.5) * self.dr_um

    @property
    def z_um(self) -> np.ndarray:
        """Axial coordinate array in micrometers (length nz)."""
        return np.arange(self.nz, dtype=np.float64) * self.dz_um - self.z_offset_um

    @property
    def dr_cm(self) -> float:
        return self.dr_um * 1e-4

    @property
    def dz_cm(self) -> float:
        return self.dz_um * 1e-4

    @property
    def dr_m(self) -> float:
        return self.dr_um * 1e-6

    @property
    def dz_m(self) -> float:
        return self.dz_um * 1e-6

    @property
    def extent_um(self) -> list[float]:
        """Matplotlib imshow extent `[z_min, z_max, r_min, r_max]` in micrometers."""
        return [float(self.z_um[0]), float(self.z_um[-1]), float(self.r_um[0]), float(self.r_um[-1])]


def build_grid(
    raw_shape: tuple[int, int],
    target_shape: tuple[int, int],
    physics: PhysicsConfig,
    x_1d: np.ndarray | None = None,
    y_1d: np.ndarray | None = None,
    resized: bool = True,
) -> Grid2D:
    """Build a physical Grid2D without needing any external `xxyy.dat` file.

    Priority for determining physical pixel spacing:
      1. Explicit `physics.scale_y_um` / `physics.scale_z_um` (full raw frame extent in um).
      2. Explicit `physics.pixel_size_y_um` / `physics.pixel_size_z_um` or `physics.pixel_size_um`.
      3. Coordinate arrays `x_1d`, `y_1d` from a 3-column `.dat` file if physical spans exist.
    """
    raw_ny, raw_nz = raw_shape
    tgt_ny, tgt_nz = target_shape

    if physics.scale_y_um is not None and physics.scale_z_um is not None:
        raw_dr_um = physics.scale_y_um / raw_ny
        raw_dz_um = physics.scale_z_um / raw_nz
    elif physics.pixel_size_y_um is not None or physics.pixel_size_z_um is not None:
        base = physics.pixel_size_um or physics.pixel_size_y_um or physics.pixel_size_z_um
        raw_dr_um = float(physics.pixel_size_y_um if physics.pixel_size_y_um is not None else base)
        raw_dz_um = float(physics.pixel_size_z_um if physics.pixel_size_z_um is not None else base)
    elif physics.pixel_size_um is not None:
        raw_dr_um = float(physics.pixel_size_um)
        raw_dz_um = float(physics.pixel_size_um)
    elif x_1d is not None and y_1d is not None and len(x_1d) > 1 and len(y_1d) > 1:
        raw_dz_um = float(abs(x_1d[1] - x_1d[0]))
        raw_dr_um = float(abs(y_1d[1] - y_1d[0]))
    else:
        raise ValueError("Cannot build Grid2D: no pixel size or scale provided.")

    if resized:
        dr_um = raw_dr_um * (raw_ny / tgt_ny)
        dz_um = raw_dz_um * (raw_nz / tgt_nz)
    else:
        dr_um = raw_dr_um
        dz_um = raw_dz_um

    z_offset_um = 0.0
    if physics.tcc_z_px is not None:
        z_offset_um = float(physics.tcc_z_px) * raw_dz_um

    return Grid2D(ny=tgt_ny, nz=tgt_nz, dr_um=dr_um, dz_um=dz_um, z_offset_um=z_offset_um)


def resize_2d(array: np.ndarray, target_shape: tuple[int, int], order: int = 1) -> np.ndarray:
    """Resize a 2D array to `target_shape` using bilinear (order=1) or cubic (order=3) interpolation."""
    if array.shape == target_shape:
        return array.astype(np.float64, copy=True)
    zoom_y = target_shape[0] / array.shape[0]
    zoom_x = target_shape[1] / array.shape[1]
    return nd_zoom(array.astype(np.float64, copy=False), (zoom_y, zoom_x), order=order)


def fit_to_grid(array: np.ndarray, target_size: int, fill_value: float = 0.0) -> np.ndarray:
    """Center-pad vertically and left-align horizontally to `(target_size, target_size)`."""
    arr = np.asarray(array, dtype=np.float64)
    ny, nz = arr.shape
    if ny % 2 == 1:
        arr = arr[1:, :]
        ny -= 1
    if nz % 2 == 1:
        arr = arr[:, 1:]
        nz -= 1

    out = np.full((target_size, target_size), fill_value, dtype=np.float64)
    if ny > target_size:
        crop = (ny - target_size) // 2
        arr = arr[crop : crop + target_size, :]
        ny = target_size
    if nz > target_size:
        arr = arr[:, :target_size]
        nz = target_size

    pad_y = (target_size - ny) // 2
    out[pad_y : pad_y + ny, :nz] = arr
    return out


def shift_vertical_zero_pad(array: np.ndarray, shift_px: int) -> np.ndarray:
    """Shift a 2D array vertically by `shift_px` rows, filling vacated borders with 0.0 (no wrap-around)."""
    if shift_px == 0:
        return np.asarray(array, dtype=np.float64).copy()
    arr = np.asarray(array, dtype=np.float64)
    ny = arr.shape[0]
    out = np.zeros_like(arr)
    if abs(shift_px) >= ny:
        return out
    if shift_px > 0:
        out[shift_px:, :] = arr[:-shift_px, :]
    else:
        out[:shift_px, :] = arr[-shift_px:, :]
    return out


def shift_horizontal_zero_pad(array: np.ndarray, shift_px: int) -> np.ndarray:
    """Shift a 2D array horizontally by `shift_px` columns (+z right, -z left), filling vacated borders with 0.0."""
    if shift_px == 0:
        return np.asarray(array, dtype=np.float64).copy()
    arr = np.asarray(array, dtype=np.float64)
    nz = arr.shape[1]
    out = np.zeros_like(arr)
    if abs(shift_px) >= nz:
        return out
    if shift_px > 0:
        out[:, shift_px:] = arr[:, :-shift_px]
    else:
        out[:, :shift_px] = arr[:, -shift_px:]
    return out


def extract_mask_contour(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel outer/inner boundary of a boolean plasma mask (vectorized)."""
    bmask = np.asarray(mask, dtype=bool)
    eroded = binary_erosion(bmask, border_value=False)
    return bmask ^ eroded
