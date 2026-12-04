"""File I/O utilities for IDEA phase files, 3-column .dat grids, and interferogram images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import numpy as np
from PIL import Image


ArrayFormat = Literal["auto", "2d_txt", "xyz_dat"]


@dataclass
class LoadedArray:
    """2D field loaded from disk, with optional coordinate vectors from 3-column .dat files."""

    data: np.ndarray
    x_1d: np.ndarray | None = None
    y_1d: np.ndarray | None = None
    source_format: str = "2d_txt"


def _detect_format(path: Path) -> Literal["2d_txt", "xyz_dat"]:
    """Inspect first non-empty lines to distinguish a 2D matrix from a 3-column (x, y, z) file."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        sample = []
        for line in fh:
            s = line.strip()
            if s and not s.startswith("#"):
                sample.append(s.split())
                if len(sample) >= 5:
                    break
    if not sample:
        raise ValueError(f"File is empty: {path}")
    col_counts = {len(row) for row in sample}
    if col_counts == {3}:
        return "xyz_dat"
    return "2d_txt"


def load_xyz_dat(path: str | Path) -> LoadedArray:
    """Load a 3-column (x, y, z) ASCII grid (Origin / IDEA / legacy .dat format).

    Rows iterate fastest along x (columns), matching legacy `ABEL1.readfile`.
    """
    p = Path(path)
    raw = np.loadtxt(p, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"Expected 3-column (x, y, z) file at {p}, got shape {raw.shape}")

    x = raw[:, 0]
    y = raw[:, 1]
    z = raw[:, 2]

    # Detect ordering: standard Origin/legacy has x varying fastest along rows (x[1] != x[0]);
    # column-major files have x constant along blocks and y varying fastest (x[1] == x[0], y[1] != y[0]).
    y_fastest = len(x) > 1 and (x[1] == x[0]) and (y[1] != y[0])
    if y_fastest:
        repeats = np.flatnonzero(y[1:] == y[0])
        if len(repeats) == 0:
            side = int(round(np.sqrt(len(z))))
            if side * side != len(z):
                raise ValueError(f"Cannot infer 2D grid dimensions for {p} (len={len(z)})")
            n_rows = side
        else:
            n_rows = int(repeats[0]) + 1
        if n_rows < 2 or len(z) % n_rows != 0:
            raise ValueError(f"Inconsistent column-major grid size in {p}: {len(z)} points, n_rows={n_rows}")
        n_cols = len(z) // n_rows
        arr = z.reshape((n_cols, n_rows)).T.copy()
        arr[~np.isfinite(arr)] = 0.0
        x_1d = x[::n_rows].copy()
        y_1d = y[:n_rows].copy()
        return LoadedArray(data=arr, x_1d=x_1d, y_1d=y_1d, source_format="xyz_dat")

    # Standard row-major: row width N = first index > 0 where x repeats x[0]
    repeats = np.flatnonzero(x[1:] == x[0])
    if len(repeats) == 0:
        side = int(round(np.sqrt(len(z))))
        if side * side != len(z):
            raise ValueError(f"Cannot infer 2D grid dimensions for {p} (len={len(z)})")
        n_cols = side
    else:
        n_cols = int(repeats[0]) + 1

    if n_cols < 2 or len(z) % n_cols != 0:
        raise ValueError(f"Inconsistent grid size in {p}: {len(z)} points not divisible by n_cols={n_cols}")
    n_rows = len(z) // n_cols

    arr = z.reshape((n_rows, n_cols)).copy()
    arr[~np.isfinite(arr)] = 0.0
    x_1d = x[:n_cols].copy()
    y_1d = y[::n_cols].copy()
    return LoadedArray(data=arr, x_1d=x_1d, y_1d=y_1d, source_format="xyz_dat")


def load_2d_txt(path: str | Path) -> LoadedArray:
    """Load a 2D whitespace-delimited matrix (e.g. IDEA Phase.txt)."""
    p = Path(path)
    arr = np.loadtxt(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix in {p}, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return LoadedArray(data=arr, x_1d=None, y_1d=None, source_format="2d_txt")


def load_array(path: str | Path, fmt: ArrayFormat = "auto") -> LoadedArray:
    """Load either a 2D matrix or a 3-column (x, y, z) ASCII file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input data file not found: {p}")
    resolved = _detect_format(p) if fmt == "auto" else fmt
    if resolved == "xyz_dat":
        return load_xyz_dat(p)
    if resolved == "2d_txt":
        return load_2d_txt(p)
    raise ValueError(f"Unsupported array format '{fmt}'")


def load_image(path: str | Path) -> np.ndarray:
    """Load an interferogram image (.tif, .bmp, .png) as a 2D float64 array."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as im:
        arr = np.asarray(im, dtype=np.float64)
    if arr.ndim == 3:
        # Convert RGB/RGBA to luminance grayscale
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D/RGB image at {p}, got shape {arr.shape}")
    return arr


def save_xyz_dat(
    path: str | Path,
    array: np.ndarray,
    z_um: np.ndarray,
    r_um: np.ndarray,
    fmt: str = "%.5e",
) -> Path:
    """Save a 2D field as a 3-column (z_um, r_um, value) ASCII .dat file compatible with Origin/legacy tools."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    zz, rr = np.meshgrid(z_um, r_um)
    out = np.column_stack((zz.ravel(), rr.ravel(), array.ravel()))
    np.savetxt(p, out, fmt=fmt)
    return p


def save_image_uint8(path: str | Path, array: np.ndarray) -> Path:
    """Save a 2D array scaled to [0, 255] uint8 image."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array, dtype=np.float64)
    amin, amax = float(np.nanmin(arr)), float(np.nanmax(arr))
    if amax > amin:
        scaled = 255.0 * (arr - amin) / (amax - amin)
    else:
        scaled = np.zeros_like(arr)
    Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8)).save(p)
    return p
