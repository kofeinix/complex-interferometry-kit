"""Reusable Matplotlib figure builders (GUI-embeddable and CLI-exportable)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from matplotlib import cm, colors
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure

from complex_interf.grid import Grid2D, resize_2d
from complex_interf.pipeline import PipelineResult


def make_plasma_colormap() -> ListedColormap:
    """Signature purple-blue-green-yellow-orange colormap with white zero floor (from legacy `newcm1`)."""
    base = LinearSegmentedColormap.from_list(
        "plasma_interferometry",
        [
            (141 / 255, 29 / 255, 126 / 255),
            (1 / 255, 124 / 255, 189 / 255),
            (0 / 255, 168 / 255, 120 / 255),
            (255 / 255, 238 / 255, 112 / 255),
            (252 / 255, 129 / 255, 0 / 255),
        ],
        N=256,
    )
    arr = base(np.linspace(0, 1, 256))
    arr[0, :] = np.array([1.0, 1.0, 1.0, 1.0])
    return ListedColormap(arr)


PLASMA_CMAP = make_plasma_colormap()


def _annotation_text(result: PipelineResult, include_angle: bool = False, extra: str = "") -> str:
    cfg = result.config
    parts = [cfg.shot.label if cfg.shot.shot_id else cfg.name]
    if include_angle and cfg.faraday.init_angle_deg is not None:
        parts.append(rf"$\varphi_0$={cfg.faraday.init_angle_deg:g}$^\circ$")
    if cfg.shot.delay_ps is not None:
        parts.append(f"t={cfg.shot.delay_ps:g} ps")
    if cfg.shot.energy_j is not None:
        parts.append(rf"$E_L$={cfg.shot.energy_j:g} J")
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def plot_2d_field(
    field: np.ndarray,
    grid: Grid2D,
    title: str,
    cbar_label: str,
    *,
    scale: str = "log",
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    z_limit_um: float | None = None,
    r_limit_um: float | None = None,
    y_label: str = r"r [$\mu$m]",
    annotation: str = "",
) -> Figure:
    """Create a clean 2D heatmap Figure for any reconstructed field."""
    fig = Figure(figsize=(8.5, 6.0))
    ax = fig.add_subplot(111)

    data = np.asarray(field, dtype=np.float64)
    norm = None
    if scale == "log":
        pos = data[data > 0]
        lo = vmin if (vmin is not None and vmin > 0) else (float(np.percentile(pos, 5)) if pos.size else 1e-6)
        hi = vmax if (vmax is not None and vmax > lo) else (float(np.max(pos)) if pos.size else lo * 10.0)
        if hi <= lo:
            hi = lo * 10.0
        norm = colors.LogNorm(vmin=lo, vmax=hi)
        im_vmin, im_vmax = None, None
        used_cmap = cmap if cmap is not None else PLASMA_CMAP
    else:
        used_cmap = cmap if cmap is not None else cm.seismic
        im_vmin, im_vmax = vmin, vmax
        # For diverging seismic maps (e.g. Faraday angle), keep 0.0 centered at pure white
        # so isolated border outliers do not shift the entire frame color.
        if used_cmap == cm.seismic and im_vmin is None and im_vmax is None:
            finite = np.abs(data[np.isfinite(data)])
            if finite.size:
                v = float(np.percentile(finite, 99.5))
                if v <= 1e-15:
                    v = float(np.max(finite))
                if v > 1e-15:
                    im_vmin, im_vmax = -v, v

    im = ax.imshow(
        data,
        extent=grid.extent_um,
        origin="upper",
        aspect="auto",
        cmap=used_cmap,
        norm=norm,
        vmin=im_vmin,
        vmax=im_vmax,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label, fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(r"z [$\mu$m]", fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)

    if z_limit_um is not None:
        ax.set_xlim(max(float(grid.z_um[0]), 0.0) if grid.z_um[0] >= 0 else float(grid.z_um[0]), z_limit_um)
    if r_limit_um is not None:
        ax.set_ylim(-r_limit_um, r_limit_um)

    if annotation:
        ax.text(
            0.96,
            0.04,
            annotation,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )
    fig.tight_layout()
    return fig


def plot_currents_1d(result: PipelineResult) -> tuple[Figure, Figure, Figure]:
    """Create 1D figures for axial current I_z(z), radial current I_r(r), and dE_B/dz."""
    assert result.currents is not None
    cur = result.currents
    grid = result.grid
    cfg = result.config
    z_lim = cfg.outputs.z_axis_limit_um or float(grid.z_um[-1])
    r_lim = cfg.outputs.r_axis_limit_um or float(grid.r_pos_um[-1])
    ann = _annotation_text(result)

    # 1. Axial currents I_z(z) [MA]
    fig_z = Figure(figsize=(8.5, 5.0))
    ax = fig_z.add_subplot(111)
    ax.axhline(0.0, color="darkgrey", lw=1.0)
    ax.plot(grid.z_um, cur.i_z_dir / 1e6, color="black", lw=2.0, label="direct (full)")
    ax.plot(grid.z_um, cur.i_z_ret / 1e6, color="firebrick", lw=2.0, label="return (full)")
    ax.plot(grid.z_um, (cur.i_z_dir + cur.i_z_ret) / 1e6, color="green", lw=1.6, ls="--", label="net (dir + ret)")
    for diam, (i_d, i_r) in sorted(cur.i_z_cylinders.items()):
        ax.plot(grid.z_um, i_d / 1e6, lw=1.2, alpha=0.75, label=f"dir (Ø{diam:g} μm)")
        ax.plot(grid.z_um, i_r / 1e6, lw=1.2, alpha=0.75, ls=":", label=f"ret (Ø{diam:g} μm)")
    ax.set_xlim(0.0, z_lim)
    ax.set_xlabel(r"z [$\mu$m]", fontsize=12)
    ax.set_ylabel(r"$I_z$ [MA]", fontsize=12, fontweight="bold")
    ax.set_title("Axial currents", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.text(0.02, 0.04, ann, transform=ax.transAxes, fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    fig_z.tight_layout()

    # 2. Radial currents I_r(r) [MA]
    fig_r = Figure(figsize=(8.5, 5.0))
    ax = fig_r.add_subplot(111)
    ax.axhline(0.0, color="darkgrey", lw=1.0)
    ax.plot(grid.r_pos_um, cur.i_r_dir / 1e6, color="blue", lw=2.0, label="outward")
    ax.plot(grid.r_pos_um, cur.i_r_ret / 1e6, color="red", lw=2.0, label="return")
    ax.set_xlim(0.0, r_lim)
    ax.set_xlabel(r"r [$\mu$m]", fontsize=12)
    ax.set_ylabel(r"$I_r$ [MA]", fontsize=12, fontweight="bold")
    ax.set_title("Radial currents", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=10)
    fig_r.tight_layout()

    # 3. Magnetic field energy per slice dE_B [J]
    fig_e = Figure(figsize=(8.5, 5.0))
    ax = fig_e.add_subplot(111)
    ax.plot(grid.z_um, cur.energy_slices_j, color="navy", lw=2.0)
    ax.set_xlim(0.0, z_lim)
    ax.set_xlabel(r"z [$\mu$m]", fontsize=12)
    ax.set_ylabel(r"$dE_B$ [J]", fontsize=12)
    ax.set_title("Differential magnetic field energy", fontsize=14)
    ax.grid(True, alpha=0.3)
    ann_e = _annotation_text(result, extra=rf"$E_B$={cur.total_energy_j:.3g} J")
    ax.text(0.96, 0.94, ann_e, transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9))
    fig_e.tight_layout()

    return fig_z, fig_r, fig_e


def plot_current_vectors(result: PipelineResult, grid_arrows: int = 34) -> Figure:
    """Create a publication-grade RZ vector quiver plot separating direct (red) and return (blue) currents."""
    assert result.currents is not None
    cur = result.currents
    grid = result.grid
    cfg = result.config

    z_min = float(grid.z_um[0]) if grid.z_um[0] < 0.0 else 0.0
    z_lim = cfg.outputs.z_axis_limit_um or float(grid.z_um[-1])
    r_lim = cfg.outputs.r_axis_limit_um or float(grid.r_pos_um[-1])

    z_mask = (grid.z_um >= z_min) & (grid.z_um <= z_lim)
    r_mask = np.abs(grid.r_um) <= r_lim
    if not np.any(z_mask):
        z_mask = np.ones(grid.nz, dtype=bool)
    if not np.any(r_mask):
        r_mask = np.ones(grid.ny, dtype=bool)

    # Convert outward radial scalar jr into Cartesian y-direction (r < 0 points downward)
    jr_cartesian = cur.jr_masked.copy()
    jr_cartesian[: grid.half_ny, :] *= -1.0
    jz_sub = cur.jz_masked[np.ix_(r_mask, z_mask)]
    jr_sub = jr_cartesian[np.ix_(r_mask, z_mask)]
    z_vals = grid.z_um[z_mask]
    r_vals = grid.r_um[r_mask]

    # Auto-crop view tightly around active current region (with 15% margin) so arrows aren't squashed into a corner
    full_mag = np.hypot(jz_sub, jr_sub)
    peak_mag = float(np.max(full_mag)) if full_mag.size else 0.0
    j_floor = max(1e8, peak_mag * 1e-4) if peak_mag > 0 else 1e8
    active = full_mag > j_floor
    if np.any(active):
        act_r = np.flatnonzero(np.any(active, axis=1))
        act_z = np.flatnonzero(np.any(active, axis=0))
        r_span_max = float(max(abs(r_vals[act_r[0]]), abs(r_vals[act_r[-1]])))
        r_view = min(r_lim, max(r_span_max * 1.18, 100.0))
        z_lo = float(z_vals[0])
        z_hi = min(float(z_vals[-1]), max(float(z_vals[act_z[-1]]) * 1.18, z_lo + 100.0))
        z_crop = (z_vals >= z_lo) & (z_vals <= z_hi)
        r_crop = np.abs(r_vals) <= r_view
        if np.sum(z_crop) >= 4 and np.sum(r_crop) >= 4:
            jz_sub = jz_sub[np.ix_(r_crop, z_crop)]
            jr_sub = jr_sub[np.ix_(r_crop, z_crop)]
            z_vals = z_vals[z_crop]
            r_vals = r_vals[r_crop]

    # Sample evenly across the cropped region (preserving aspect ratio for arrow grid density)
    z_extent = max(float(z_vals[-1] - z_vals[0]), 1.0)
    r_extent = max(float(r_vals[-1] - r_vals[0]), 1.0)
    nz_arr = max(12, min(grid_arrows, jz_sub.shape[1]))
    nr_arr = max(12, min(grid_arrows, jz_sub.shape[0]))

    jz_ds = resize_2d(jz_sub, (nr_arr, nz_arr), order=1)
    jr_ds = resize_2d(jr_sub, (nr_arr, nz_arr), order=1)
    mag = np.hypot(jz_ds, jr_ds)

    valid = mag > j_floor
    safe_mag = np.where(valid, mag, 1.0)
    uz = np.where(valid, jz_ds / safe_mag, 0.0)
    ur = np.where(valid, jr_ds / safe_mag, 0.0)

    z_grid = np.linspace(float(z_vals[0]), float(z_vals[-1]), nz_arr)
    r_grid = np.linspace(float(r_vals[0]), float(r_vals[-1]), nr_arr)
    zz, rr = np.meshgrid(z_grid, r_grid)

    # Physical cell size of the arrow grid; scale unit arrows to ~0.78 of cell step so they NEVER overshoot
    dz_step = z_extent / max(nz_arr - 1, 1)
    dr_step = r_extent / max(nr_arr - 1, 1)
    u_plot = uz * (0.78 * dz_step)
    v_plot = ur * (0.78 * dr_step)

    fig = Figure(figsize=(10.2, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[22, 0.8, 0.8], wspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    pos_mag = mag[valid]
    if pos_mag.size:
        vmax = float(np.max(pos_mag))
        vmin = max(j_floor, float(np.percentile(pos_mag, 5)), vmax * 1e-4)
        if vmax <= vmin:
            vmax = vmin * 10.0
    else:
        vmin, vmax = 1e9, 1e13
    norm = colors.LogNorm(vmin=vmin, vmax=vmax)

    # Truncate white bottom of Reds/Blues so low-magnitude arrows stay clearly visible on white background
    reds_vis = ListedColormap(cm.Reds(np.linspace(0.22, 1.0, 256)))
    blues_vis = ListedColormap(cm.Blues(np.linspace(0.22, 1.0, 256)))

    dir_m = valid & (jz_ds >= 0.0)
    ret_m = valid & (jz_ds < 0.0)
    quiver_kw = dict(
        angles="xy",
        scale_units="xy",
        scale=1.0,
        pivot="mid",
        width=0.0032,
        headwidth=3.6,
        headlength=4.2,
        headaxislength=3.7,
        norm=norm,
    )

    q_dir = None
    q_ret = None
    if np.any(dir_m):
        q_dir = ax.quiver(
            zz[dir_m], rr[dir_m], u_plot[dir_m], v_plot[dir_m], mag[dir_m], cmap=reds_vis, **quiver_kw
        )
    if np.any(ret_m):
        q_ret = ax.quiver(
            zz[ret_m], rr[ret_m], u_plot[ret_m], v_plot[ret_m], mag[ret_m], cmap=blues_vis, **quiver_kw
        )

    if q_dir is not None:
        cax1 = fig.add_subplot(gs[0, 1])
        cb1 = fig.colorbar(q_dir, cax=cax1)
        cb1.set_label(r"Direct $|j_{rz}|$ [A/m$^2$]", fontsize=10)
    if q_ret is not None:
        cax2 = fig.add_subplot(gs[0, 2 if q_dir is not None else 1])
        cb2 = fig.colorbar(q_ret, cax=cax2)
        cb2.set_label(r"Return $|j_{rz}|$ [A/m$^2$]", fontsize=10)

    ax.axhline(0.0, color="grey", lw=0.9, ls="--", alpha=0.55)
    ax.set_xlim(float(z_vals[0]) - 0.5 * dz_step, float(z_vals[-1]) + 0.5 * dz_step)
    ax.set_ylim(float(r_vals[0]) - 0.5 * dr_step, float(r_vals[-1]) + 0.5 * dr_step)
    ax.set_xlabel(r"z [$\mu$m]", fontsize=12)
    ax.set_ylabel(r"r [$\mu$m]", fontsize=12)
    ax.set_title("Vector current density (RZ)", fontsize=14)
    ax.grid(True, alpha=0.25)
    fig.subplots_adjust(left=0.09, right=0.92, top=0.92, bottom=0.11)
    return fig


def save_all_plots(result: PipelineResult, output_dir: str | Path | None = None) -> list[Path]:
    """Generate and save all relevant figures for the active pipeline mode."""
    cfg = result.config
    out_dir = Path(output_dir or cfg.outputs.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = cfg.shot.label if cfg.shot.shot_id else cfg.name
    dpi = cfg.outputs.dpi
    z_lim = cfg.outputs.z_axis_limit_um
    r_lim = cfg.outputs.r_axis_limit_um
    scale = cfg.outputs.plot_scale
    ann = _annotation_text(result)
    saved: list[Path] = []

    def _save(fig: Figure, name: str) -> None:
        p = out_dir / f"{prefix}_{name}.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        saved.append(p)

    if result.phase_sym is not None:
        _save(
            plot_2d_field(
                result.phase_sym,
                result.grid,
                "Phase shift",
                r"$\delta$ [rad / 2$\pi$]",
                scale="lin" if cfg.mode == "gas_jet" else scale,
                vmin=0.0 if cfg.mode == "gas_jet" else 0.01,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                y_label=r"y [$\mu$m]",
                annotation=ann,
            ),
            "phase",
        )

    if result.density_cm3 is not None:
        dens_title = f"Gas density ({cfg.physics.gas_species})" if cfg.mode == "gas_jet" else "Plasma electron density"
        dens_label = r"$n_{\mathrm{gas}}$ [cm$^{-3}$]" if cfg.mode == "gas_jet" else r"$n_e$ [cm$^{-3}$]"
        _save(
            plot_2d_field(
                result.density_cm3,
                result.grid,
                dens_title,
                dens_label,
                scale="lin" if cfg.mode == "gas_jet" else scale,
                vmin=0.0 if cfg.mode == "gas_jet" else cfg.outputs.density_vmin_cm3,
                vmax=cfg.outputs.density_vmax_cm3,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "density",
        )

    # Extra density variants (up / down / mean) for plasma_density or gas_jet
    if len(result.density_variants) > 1:
        for half_name, var in result.density_variants.items():
            _save(
                plot_2d_field(
                    var.density_cm3,
                    result.grid,
                    f"Density ({half_name})",
                    r"$n$ [cm$^{-3}$]",
                    scale="lin" if cfg.mode == "gas_jet" else scale,
                    vmin=0.0 if cfg.mode == "gas_jet" else cfg.outputs.density_vmin_cm3,
                    vmax=cfg.outputs.density_vmax_cm3,
                    cmap=PLASMA_CMAP,
                    z_limit_um=z_lim,
                    r_limit_um=r_lim,
                    annotation=ann,
                ),
                f"density_{half_name}",
            )

    if result.linear_density_cm1 is not None and cfg.mode == "plasma_density":
        fig_ld = Figure(figsize=(8.5, 4.8))
        ax = fig_ld.add_subplot(111)
        if result.density_variants:
            for half_name, var in result.density_variants.items():
                if var.linear_density_cm1 is not None:
                    ax.plot(result.grid.z_um, var.linear_density_cm1, lw=2.0, label=half_name)
            ax.legend()
        else:
            ax.plot(result.grid.z_um, result.linear_density_cm1, lw=2.0)
        ax.set_xlabel(r"z [$\mu$m]", fontsize=12)
        ax.set_ylabel(r"$N_e$ [cm$^{-1}$]", fontsize=12)
        ax.set_title("Linear electron density", fontsize=14)
        ax.grid(True, alpha=0.3)
        fig_ld.tight_layout()
        _save(fig_ld, "linear_density")

    if result.angle_raw is not None:
        _save(
            plot_2d_field(
                result.angle_raw,
                result.grid,
                "Faraday rotation angle (raw)",
                r"$\varphi$ [rad]",
                scale="lin",
                cmap=cm.seismic,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                y_label=r"y [$\mu$m]",
                annotation=_annotation_text(result, include_angle=True),
            ),
            "angle_raw",
        )

    if result.prepared_angle is not None:
        _save(
            plot_2d_field(
                result.prepared_angle.angle_modified,
                result.grid,
                "Faraday rotation angle (modified)",
                r"$\varphi$ [rad]",
                scale=scale,
                vmin=1e-4 if scale == "log" else None,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                y_label=r"y [$\mu$m]",
                annotation=_annotation_text(result, include_angle=True),
            ),
            "angle_modified",
        )

    if result.b_field_mg is not None:
        _save(
            plot_2d_field(
                result.b_field_mg,
                result.grid,
                r"Magnetic field $B_\varphi$",
                r"$B_\varphi$ [MG]",
                scale=scale,
                vmin=0.01 if scale == "log" else None,
                vmax=cfg.outputs.b_vmax_mg,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "bfield",
        )

    if result.currents is not None:
        cur = result.currents
        _save(
            plot_2d_field(
                np.maximum(cur.jz_masked, 0.0),
                result.grid,
                "Direct current density $j_z > 0$",
                r"$j_z$ [A/m$^2$]",
                scale=scale,
                vmin=1e9 if scale == "log" else 0.0,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "jz_direct",
        )
        _save(
            plot_2d_field(
                np.maximum(-cur.jz_masked, 0.0),
                result.grid,
                "Return axial current density $j_z < 0$",
                r"$|j_z|$ [A/m$^2$]",
                scale=scale,
                vmin=1e9 if scale == "log" else 0.0,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "jz_return",
        )
        _save(
            plot_2d_field(
                np.maximum(cur.jr_masked, 0.0),
                result.grid,
                "Away radial current density $j_r > 0$",
                r"$j_r$ [A/m$^2$]",
                scale=scale,
                vmin=1e9 if scale == "log" else 0.0,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "jr_away",
        )
        _save(
            plot_2d_field(
                np.maximum(-cur.jr_masked, 0.0),
                result.grid,
                "Return radial current density $j_r < 0$",
                r"$|j_r|$ [A/m$^2$]",
                scale=scale,
                vmin=1e9 if scale == "log" else 0.0,
                cmap=PLASMA_CMAP,
                z_limit_um=z_lim,
                r_limit_um=r_lim,
                annotation=ann,
            ),
            "jr_return",
        )
        fig_z, fig_r, fig_e = plot_currents_1d(result)
        _save(fig_z, "currents_z")
        _save(fig_r, "currents_r")
        _save(fig_e, "magnetic_energy")
        _save(plot_current_vectors(result), "currents_rz_vectors")

        if cur.b_from_current_mg is not None:
            _save(
                plot_2d_field(
                    cur.b_from_current_mg,
                    result.grid,
                    r"Circulation check: $B_\varphi$ from $j_z$",
                    r"$B_\varphi$ [MG]",
                    scale=scale,
                    vmin=0.01 if scale == "log" else None,
                    vmax=cfg.outputs.b_vmax_mg,
                    z_limit_um=z_lim,
                    r_limit_um=r_lim,
                    annotation=ann,
                ),
                "bfield_from_current",
            )

    return saved
