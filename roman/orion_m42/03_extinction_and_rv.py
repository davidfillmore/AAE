#!/usr/bin/env python3
"""Phase 3: High-resolution NICER dust extinction (A_V) map across Orion M42,
empirical optical-NIR reddening-law / grain-growth (R_V = 3.1 vs 5.5) test,
and Trapezium / Orion Bar PDR ionization-to-extinction transition.
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from astro_models import compute_roman_extinction_ratios
from config import (
    DERIVED_DIR,
    DISTANCE_PC,
    FIG_DIR,
    LANDMARKS,
    TABLE_DIR,
    ensure_dirs,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]


def robust_linear_slope_bootstrap(x: np.ndarray, y: np.ndarray, n_boot: int = 300, seed: int = 42) -> dict:
    """Iterative sigma-clipped OLS/TLS slope with bootstrap uncertainty."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 20:
        return {"slope": np.nan, "slope_err": np.nan, "intercept": np.nan, "n": int(len(x))}

    # Iterative 2.5-sigma clipping around linear fit
    mask = np.ones(len(x), dtype=bool)
    for _ in range(4):
        if np.sum(mask) < 15:
            break
        p = np.polyfit(x[mask], y[mask], 1)
        resid = y - (p[0] * x + p[1])
        mad = 1.4826 * np.median(np.abs(resid[mask] - np.median(resid[mask])))
        if mad <= 0:
            break
        mask = np.abs(resid - np.median(resid[mask])) < 2.5 * mad

    xm, ym = x[mask], y[mask]
    # Use Reduced Major Axis (geometric mean of OLS y|x and 1/OLS x|y) to avoid X-error attenuation bias!
    s_xy = np.polyfit(xm, ym, 1)[0]
    s_yx = np.polyfit(ym, xm, 1)[0]
    slope = float(np.sign(s_xy) * np.sqrt(abs(s_xy / s_yx))) if abs(s_yx) > 1e-6 else float(s_xy)
    intercept = float(np.median(ym - slope * xm))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    n = len(xm)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, by = xm[idx], ym[idx]
        bs1 = np.polyfit(bx, by, 1)[0]
        bs2 = np.polyfit(by, bx, 1)[0]
        boots[b] = np.sign(bs1) * np.sqrt(abs(bs1 / bs2)) if abs(bs2) > 1e-6 else bs1
    return {
        "slope": float(slope),
        "slope_ols": float(s_xy),
        "slope_err": float(np.std(boots)),
        "intercept": float(intercept),
        "n": int(n),
    }


def measure_rv_reddening_law(df: pd.DataFrame) -> dict:
    """Test dust grain growth (R_V = 3.1 diffuse ISM vs R_V = 5.5 Orion molecular cloud)
    using both optical-NIR slope E(F062-F106)/E(F106-F213) and pure-NIR slope E(F106-F158)/E(F158-F213).
    """
    # Build theoretical G23 & F99 slope lookup table across G23's valid domain R_V = 2.3 .. 5.6
    rv_grid = np.linspace(2.3, 5.6, 34)
    g23_opt_nir, g23_nir = [], []
    f99_opt_nir, f99_nir = [], []
    for rv in rv_grid:
        r_g = compute_roman_extinction_ratios(rv=float(rv), teff_k=3500.0, av_ref=5.0, model_name="G23")
        g23_opt_nir.append((r_g["F062"] - r_g["F106"]) / (r_g["F106"] - r_g["F213"]))
        g23_nir.append((r_g["F106"] - r_g["F158"]) / (r_g["F158"] - r_g["F213"]))
        r_f = compute_roman_extinction_ratios(rv=float(rv), teff_k=3500.0, av_ref=5.0, model_name="F99")
        f99_opt_nir.append((r_f["F062"] - r_f["F106"]) / (r_f["F106"] - r_f["F213"]))
        f99_nir.append((r_f["F106"] - r_f["F158"]) / (r_f["F158"] - r_f["F213"]))

    g23_opt_nir = np.array(g23_opt_nir)
    g23_nir = np.array(g23_nir)
    f99_opt_nir = np.array(f99_opt_nir)
    f99_nir = np.array(f99_nir)

    # Clean disk-free point sources with high SNR across optical+NIR for the strong R_V lever:
    # Restrict to reddened sequence (col_106_213 > -0.2) to avoid intrinsic spectral-type curvature dominating low-A_V stars
    opt_sel = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(0) < 0.10)
        & (~df["is_ir_excess_yso"].fillna(False))
        & (df["snr_F062"] >= 10) & (df["snr_F106"] >= 10) & (df["snr_F213"] >= 10)
        & (df["core_nan_F062"] == 0) & (df["core_nan_F106"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F062"]) & (~df["core_hole_F106"]) & (~df["core_hole_F213"])
        & (~df["sat_F062"]) & (~df["sat_F106"]) & (~df["sat_F213"])
        & (df["col_106_213"] >= -0.3) & (df["col_106_213"] <= 4.5)
        & (df["col_062_106"] >= 0.0) & (df["col_062_106"] <= 6.5)
    )
    fit_opt_all = robust_linear_slope_bootstrap(df.loc[opt_sel, "col_106_213"].to_numpy(), df.loc[opt_sel, "col_062_106"].to_numpy())
    fit_opt_in = robust_linear_slope_bootstrap(
        df.loc[opt_sel & (df["r_trap_pc"] < 0.30), "col_106_213"].to_numpy(),
        df.loc[opt_sel & (df["r_trap_pc"] < 0.30), "col_062_106"].to_numpy(),
    )
    fit_opt_out = robust_linear_slope_bootstrap(
        df.loc[opt_sel & (df["r_trap_pc"] >= 0.30), "col_106_213"].to_numpy(),
        df.loc[opt_sel & (df["r_trap_pc"] >= 0.30), "col_062_106"].to_numpy(),
    )

    # Pure-NIR slope E(F106-F158) / E(F158-F213) on disk-free stars (reaches much deeper into Dark Bay & OMC-1!)
    nir_sel = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(0) < 0.10)
        & (~df["is_ir_excess_yso"].fillna(False))
        & (df["snr_F106"] >= 10) & (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10)
        & (df["core_nan_F106"] == 0) & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F106"]) & (~df["core_hole_F158"]) & (~df["core_hole_F213"])
        & (~df["sat_F106"]) & (~df["sat_F158"]) & (~df["sat_F213"])
        & (df["col_158_213"] >= -0.4) & (df["col_158_213"] <= 1.8)
        & (df["col_106_158"] >= -0.2) & (df["col_106_158"] <= 3.5)
    )
    fit_nir_all = robust_linear_slope_bootstrap(df.loc[nir_sel, "col_158_213"].to_numpy(), df.loc[nir_sel, "col_106_158"].to_numpy())

    # Invert G23 opt-NIR slope -> implied R_V! (g23_opt_nir decreases monotonically as R_V increases!)
    def _invert_rv(val: float, grid_s: np.ndarray) -> float:
        if not np.isfinite(val):
            return np.nan
        # grid_s is decreasing with rv_grid
        order = np.argsort(grid_s)
        return float(np.interp(val, grid_s[order], rv_grid[order]))

    rv_g23_all = _invert_rv(fit_opt_all["slope"], g23_opt_nir)
    rv_f99_all = _invert_rv(fit_opt_all["slope"], f99_opt_nir)
    rv_g23_in = _invert_rv(fit_opt_in["slope"], g23_opt_nir)
    rv_g23_out = _invert_rv(fit_opt_out["slope"], g23_opt_nir)

    return {
        "opt_nir_slope_all": fit_opt_all,
        "opt_nir_slope_inner_lt_0p3pc": fit_opt_in,
        "opt_nir_slope_outer_ge_0p3pc": fit_opt_out,
        "nir_slope_all": fit_nir_all,
        "implied_Rv_G23_all": rv_g23_all,
        "implied_Rv_F99_all": rv_f99_all,
        "implied_Rv_G23_inner": rv_g23_in,
        "implied_Rv_G23_outer": rv_g23_out,
        "model_ref": {
            "G23_Rv31_opt_nir": float(np.interp(3.1, rv_grid, g23_opt_nir)),
            "G23_Rv55_opt_nir": float(np.interp(5.5, rv_grid, g23_opt_nir)),
            "F99_Rv31_opt_nir": float(np.interp(3.1, rv_grid, f99_opt_nir)),
            "F99_Rv55_opt_nir": float(np.interp(5.5, rv_grid, f99_opt_nir)),
            "G23_Rv31_nir": float(np.interp(3.1, rv_grid, g23_nir)),
            "G23_Rv55_nir": float(np.interp(5.5, rv_grid, g23_nir)),
        },
        "rv_grid": rv_grid.tolist(),
        "g23_opt_nir_curve": g23_opt_nir.tolist(),
        "f99_opt_nir_curve": f99_opt_nir.tolist(),
    }


def compute_nicer_av(df: pd.DataFrame, rv_adopt: float = 5.5, c0: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Compute per-star NICER A_V and uncertainty sigma(A_V) combining available colors
    (F106-F158, F158-F213, and F062-F106) while rejecting IR-excess YSOs from map interpolation.

    ``c0`` (keys ``F062-F106``, ``F106-F158``, ``F158-F213``) fixes the intrinsic colours to a previous
    calibration, so a control field or an injection run is dereddened with the science-field zero points.
    """
    df = df.copy()
    ext = compute_roman_extinction_ratios(rv=rv_adopt, teff_k=3500.0, av_ref=5.0, model_name="G23")

    # Color reddening vectors k_c = E(color) / A_V
    k_062_106 = ext["F062"] - ext["F106"]
    k_106_158 = ext["F106"] - ext["F158"]
    k_158_213 = ext["F158"] - ext["F213"]

    # Calibrate intrinsic (A_V ~ 0) colors from the 15th percentile of lightly-reddened Gaia-confirmed ONC members
    # (in Orion, foreground extinction to the front of M42 is small, A_V ~ 0.1-0.5 mag, so the blue edge of ONC members
    # accurately anchors the intrinsic M-type PMS photosphere color in Roman AB mags!)
    ref = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(0) < 0.08)
        & (~df["is_ir_excess_yso"].fillna(False))
        & (df["snr_F062"] >= 10) & (df["snr_F106"] >= 10) & (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10)
        & (~df["sat_F062"]) & (~df["sat_F106"]) & (~df["sat_F158"]) & (~df["sat_F213"])
        & (df["tile"].isin(["083m06x41y56", "083m06x41y57", "083m06x40y56", "083m06x40y57"]))
    )
    onc_ref = ref & df["gaia_onc_member"]
    use_ref = onc_ref if np.sum(onc_ref) >= 30 else ref
    c0_062_106 = float(df.loc[use_ref, "col_062_106"].quantile(0.15))
    c0_106_158 = float(df.loc[use_ref, "col_106_158"].quantile(0.15))
    c0_158_213 = float(df.loc[use_ref, "col_158_213"].quantile(0.15))
    if c0 is not None:
        c0_062_106, c0_106_158, c0_158_213 = float(c0["F062-F106"]), float(c0["F106-F158"]), float(c0["F158-F213"])
    # Intrinsic stellar color dispersion (intrinsic spectral-type spread across K-M stars in AB)
    sig_int_062_106 = 0.45
    sig_int_106_158 = 0.16
    sig_int_158_213 = 0.10

    n = len(df)
    av_num = np.zeros(n, dtype=np.float64)
    av_den = np.zeros(n, dtype=np.float64)
    n_cols = np.zeros(n, dtype=np.int32)

    # Pair 1: F106 - F158 (primary workhorse in NIR)
    ok1 = (df["snr_F106"] >= 5) & (df["snr_F158"] >= 5) & (df["core_nan_F106"] == 0) & (df["core_nan_F158"] == 0) & (~df["core_hole_F106"]) & (~df["core_hole_F158"]) & (~df["sat_F106"]) & (~df["sat_F158"])
    c1 = df["col_106_158"].to_numpy()
    e1 = np.hypot(df["mag_err_F106"].to_numpy(), df["mag_err_F158"].to_numpy())
    av1 = (c1 - c0_106_158) / k_106_158
    var1 = (e1 ** 2 + sig_int_106_158 ** 2) / (k_106_158 ** 2)
    w1 = np.where(ok1 & np.isfinite(av1) & (var1 > 0), 1.0 / var1, 0.0)
    av_num += np.where(w1 > 0, av1 * w1, 0.0)
    av_den += w1
    n_cols += (w1 > 0).astype(np.int32)

    # Pair 2: F158 - F213 (reaches deepest into Dark Bay & BN/KL optical dropouts!)
    # Exclude confirmed IR-excess YSOs from Pair 2 so K-band disk excess doesn't inflate A_V!
    ok2 = (
        (df["snr_F158"] >= 5) & (df["snr_F213"] >= 5)
        & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F158"]) & (~df["core_hole_F213"])
        & (~df["sat_F158"]) & (~df["sat_F213"])
        & (~df["is_ir_excess_yso"].fillna(False))
    )
    c2 = df["col_158_213"].to_numpy()
    e2 = np.hypot(df["mag_err_F158"].to_numpy(), df["mag_err_F213"].to_numpy())
    av2 = (c2 - c0_158_213) / k_158_213
    var2 = (e2 ** 2 + sig_int_158_213 ** 2) / (k_158_213 ** 2)
    w2 = np.where(ok2 & np.isfinite(av2) & (var2 > 0), 1.0 / var2, 0.0)
    av_num += np.where(w2 > 0, av2 * w2, 0.0)
    av_den += w2
    n_cols += (w2 > 0).astype(np.int32)

    # Pair 3: F062 - F106 (high precision at low-to-moderate A_V < 8!)
    ok3 = (df["snr_F062"] >= 5) & (df["snr_F106"] >= 5) & (df["core_nan_F062"] == 0) & (df["core_nan_F106"] == 0) & (~df["core_hole_F062"]) & (~df["core_hole_F106"]) & (~df["sat_F062"]) & (~df["sat_F106"])
    c3 = df["col_062_106"].to_numpy()
    e3 = np.hypot(df["mag_err_F062"].to_numpy(), df["mag_err_F106"].to_numpy())
    av3 = (c3 - c0_062_106) / k_062_106
    var3 = (e3 ** 2 + sig_int_062_106 ** 2) / (k_062_106 ** 2)
    w3 = np.where(ok3 & np.isfinite(av3) & (var3 > 0), 1.0 / var3, 0.0)
    av_num += np.where(w3 > 0, av3 * w3, 0.0)
    av_den += w3
    n_cols += (w3 > 0).astype(np.int32)

    av_est = np.where(av_den > 0, av_num / av_den, np.nan)
    av_err = np.where(av_den > 0, 1.0 / np.sqrt(av_den), np.nan)
    # Clip extreme unphysical negatives slightly below 0 (-2 mag allowed for noise symmetry, exclude extreme outliers)
    valid_av = (
        df["is_clean_star"].to_numpy()
        & (~df["is_ir_excess_yso"].fillna(False).to_numpy())
        & np.isfinite(av_est) & (av_est > -3.0) & (av_est < 45.0)
        & (av_err < 4.5)
    )
    df["av_nicer"] = np.where(np.isfinite(av_est), np.clip(av_est, -3.0, 50.0), np.nan)
    df["av_nicer_err"] = av_err
    df["av_n_colors"] = n_cols
    df["av_map_tracer"] = valid_av

    # Per-tile extinction stats
    tile_av = {}
    for tile, grp in df[df["av_map_tracer"]].groupby("tile"):
        tile_av[tile] = {
            "n_tracers": int(len(grp)),
            "av_median": float(grp["av_nicer"].median()),
            "av_p90": float(grp["av_nicer"].quantile(0.90)),
            "av_max": float(grp["av_nicer"].max()),
        }

    meta = {
        "rv_adopted": rv_adopt,
        "k_colors": {"F062-F106": k_062_106, "F106-F158": k_106_158, "F158-F213": k_158_213},
        "intrinsic_c0_AB": {"F062-F106": c0_062_106, "F106-F158": c0_106_158, "F158-F213": c0_158_213},
        "n_valid_av_tracers": int(np.sum(valid_av)),
        "av_median_all": float(df.loc[valid_av, "av_nicer"].median()),
        "av_p90_all": float(df.loc[valid_av, "av_nicer"].quantile(0.90)),
        "av_p99_all": float(df.loc[valid_av, "av_nicer"].quantile(0.99)),
        "per_tile_av": tile_av,
    }
    return df, meta


def build_2d_nicer_map(df: pd.DataFrame, nx: int = 160, ny: int = 110, fwhm_arcsec: float = 28.0) -> dict:
    """Construct an adaptive-bandwidth Gaussian-kernel NICER 2D A_V and uncertainty map."""
    tr = df[df["av_map_tracer"]].copy()
    cosd = np.cos(np.deg2rad(-5.4))
    ra_min, ra_max = float(df["ra"].min()), float(df["ra"].max())
    dec_min, dec_max = float(df["dec"].min()), float(df["dec"].max())

    ra_grid = np.linspace(ra_min, ra_max, nx)
    dec_grid = np.linspace(dec_min, dec_max, ny)
    RA, DEC = np.meshgrid(ra_grid, dec_grid)

    # Convert to tangent arcsec relative to center
    ra0 = 0.5 * (ra_min + ra_max)
    dec0 = 0.5 * (dec_min + dec_max)
    tx = (tr["ra"].to_numpy() - ra0) * cosd * 3600.0
    ty = (tr["dec"].to_numpy() - dec0) * 3600.0
    av = tr["av_nicer"].to_numpy()
    inv_var = 1.0 / (tr["av_nicer_err"].to_numpy() ** 2 + 0.5 ** 2)

    gx = (RA - ra0) * cosd * 3600.0
    gy = (DEC - dec0) * 3600.0

    tree = cKDTree(np.column_stack([tx, ty]))
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    # Adaptive sigma = max(fwhm/2.355, dist to 8th nearest tracer) so dense core gets sharp ~18" resolution
    # while sparse Dark Bay interior smoothly widens to maintain >=8 stars!
    k_adapt = 16
    dists, idxs = tree.query(pts, k=k_adapt)
    sig_min = fwhm_arcsec / 2.355
    sig_loc = np.maximum(sig_min, dists[:, 7] * 0.75)  # 8th-nearest star sets floor in sparse regions

    w_spatial = np.exp(-0.5 * (dists / sig_loc[:, None]) ** 2)
    w_tot = w_spatial * inv_var[idxs]
    w_sum = np.sum(w_tot, axis=1)
    # Require reasonable proximity (at least 4 stars within 2.5*sig_loc)
    n_eff = (w_sum ** 2) / np.maximum(np.sum(w_tot ** 2, axis=1), 1e-12)
    av_map = np.where(w_sum > 0, np.sum(w_tot * av[idxs], axis=1) / w_sum, np.nan)
    av_err_map = np.where(w_sum > 0, np.sqrt(np.sum((w_tot ** 2) / inv_var[idxs], axis=1)) / w_sum, np.nan)
    # Mask exterior edge pixels farther than 45" from nearest star
    av_map[dists[:, 0] > 45.0] = np.nan
    av_err_map[dists[:, 0] > 45.0] = np.nan

    av_2d = av_map.reshape(ny, nx)
    err_2d = av_err_map.reshape(ny, nx)
    res_2d = (sig_loc * 2.355).reshape(ny, nx)

    # Also build a 2D nebular F062 surface-brightness map from local backgrounds for direct PDR comparison!
    bkg_tr = df[df["cov_F062"] & df["bkg_F062"].notna()].copy()
    bx = (bkg_tr["ra"].to_numpy() - ra0) * cosd * 3600.0
    by = (bkg_tr["dec"].to_numpy() - dec0) * 3600.0
    bvals = bkg_tr["bkg_F062"].to_numpy()
    btree = cKDTree(np.column_stack([bx, by]))
    bd, bi = btree.query(pts, k=8)
    bw = np.exp(-0.5 * (bd / 18.0) ** 2)
    bkg062_2d = (np.sum(bw * bvals[bi], axis=1) / np.maximum(np.sum(bw, axis=1), 1e-12)).reshape(ny, nx)
    bkg062_2d[bd[:, 0].reshape(ny, nx) > 45.0] = np.nan

    return {
        "ra_grid": ra_grid, "dec_grid": dec_grid,
        "av_2d": av_2d, "err_2d": err_2d, "fwhm_2d": res_2d,
        "bkg062_2d": bkg062_2d,
        "map_max_av": float(np.nanmax(av_2d)),
        "map_med_av": float(np.nanmedian(av_2d)),
        "map_med_fwhm_arcsec": float(np.nanmedian(res_2d[np.isfinite(av_2d)])),
    }


def make_phase3_figures(df: pd.DataFrame, rv_res: dict, nicer_meta: dict, maps: dict) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # --- Figure 6: 2D NICER A_V Extinction Map + Orion Bar PDR Transition ---
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), constrained_layout=True)

    # Panel A: 2D NICER A_V map (pure vector contourf!) with ionized-gas F062 contours
    ax = axes[0]
    RA, DEC = np.meshgrid(maps["ra_grid"], maps["dec_grid"])
    levels_orion_av = np.linspace(0.0, 16.0, 33)
    cf = ax.contourf(
        RA, DEC, np.clip(maps["av_2d"], 0.0, 16.0),
        levels=levels_orion_av, cmap="magma_r", extend="both",
    )
    cf.set_edgecolor("face")
    cf.set_linewidth(0.25)
    ax.set_xlim(maps["ra_grid"][0], maps["ra_grid"][-1])
    ax.set_ylim(maps["dec_grid"][0], maps["dec_grid"][-1])
    fig.colorbar(cf, ax=ax, label=r"NICER Extinction $A_V$ (mag, $R_V=5.5$)", ticks=[0, 2, 4, 6, 8, 10, 12, 14, 16])
    # Overlay ionized gas F062 contours (cyan) to highlight the H II cavity & Orion Bar!
    cs = ax.contour(RA, DEC, np.log10(np.maximum(maps["bkg062_2d"], 1.0)), levels=[1.0, 1.35, 1.7, 2.0],
                    colors="cyan", linewidths=0.9, alpha=0.85)
    for name, (lra, ldec) in LANDMARKS.items():
        if name in ("Trapezium (θ¹ Ori C)", "BN/KL Core (OMC-1)", "Orion Bar PDR", "Dark Bay"):
            ax.scatter([lra], [ldec], s=55, marker="*", color="lime", edgecolor="black", lw=0.6, zorder=10)
            ax.annotate(name, (lra, ldec), xytext=(4, 4), textcoords="offset points", color="black",
                        fontsize=7.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, lw=0))
    ax.invert_xaxis()
    ax.set_xlabel("Right Ascension (deg)")
    ax.set_ylabel("Declination (deg)")
    ax.set_title(f"NICER 2D Dust Extinction Map (med FWHM≈{maps['map_med_fwhm_arcsec']:.0f}″)\nCyan contours: F062 ionized gas")

    # Panel B: Optical-NIR Reddening Slope & R_V Grain-Growth Test
    ax = axes[1]
    opt_sel = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(0) < 0.10)
        & (~df["is_ir_excess_yso"].fillna(False))
        & (df["snr_F062"] >= 10) & (df["snr_F106"] >= 10) & (df["snr_F213"] >= 10)
        & (df["core_nan_F062"] == 0) & (df["core_nan_F106"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F062"]) & (~df["core_hole_F106"]) & (~df["core_hole_F213"])
        & (~df["sat_F062"]) & (~df["sat_F106"]) & (~df["sat_F213"])
        & (df["col_106_213"] >= -0.3) & (df["col_106_213"] <= 4.5)
    )
    sub = df[opt_sel]
    ax.scatter(sub["col_106_213"], sub["col_062_106"], s=10, c=sub["r_trap_pc"], cmap="viridis", alpha=0.72,
               vmin=0.0, vmax=0.8, label=f"Disk-free stars (N={len(sub)})")
    x_ln = np.linspace(0.0, 3.8, 100)
    fit = rv_res["opt_nir_slope_all"]
    y_fit = fit["slope"] * x_ln + fit["intercept"]
    ax.plot(x_ln, y_fit, "k-", lw=2.2,
            label=f"Empirical fit: slope={fit['slope']:.2f}±{fit['slope_err']:.2f}\n(G23 $R_V\\approx${rv_res['implied_Rv_G23_all']:.2f})")
    # Overlay theoretical R_V=3.1 and R_V=5.5 slopes anchored at median point
    x0 = float(sub["col_106_213"].median())
    y0 = fit["slope"] * x0 + fit["intercept"]
    ax.plot(x_ln, y0 + rv_res["model_ref"]["G23_Rv31_opt_nir"] * (x_ln - x0), "g--", lw=1.7,
            label=f"G23 Diffuse ISM $R_V=3.1$ (slope={rv_res['model_ref']['G23_Rv31_opt_nir']:.2f})")
    ax.plot(x_ln, y0 + rv_res["model_ref"]["G23_Rv55_opt_nir"] * (x_ln - x0), "r-.", lw=1.8,
            label=f"G23 Orion Cloud $R_V=5.5$ (slope={rv_res['model_ref']['G23_Rv55_opt_nir']:.2f})")
    ax.set_xlim(-0.3, 4.2)
    ax.set_ylim(-0.2, 6.2)
    ax.set_xlabel("F106 − F213 (AB mag)")
    ax.set_ylabel("F062 − F106 (AB mag)")
    ax.set_title("Dust Grain-Growth Test: E(062−106) / E(106−213)")
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel C: Radial Extinction & Ionization Transition Across Orion Bar PDR (SE slice PA 120-165 deg) vs Dark Bay (East PA 50-110 deg)
    ax = axes[2]
    tr = df[df["av_map_tracer"]].copy()
    r_edges = np.linspace(0.0, 0.72, 13)
    r_cen = 0.5 * (r_edges[:-1] + r_edges[1:])
    sectors = [
        ("Orion Bar PDR (SE, PA 120°–165°)", (tr["pa_trap_deg"] >= 120) & (tr["pa_trap_deg"] <= 165), "#9467bd", "o-"),
        ("Dark Bay (East, PA 45°–115°)", (tr["pa_trap_deg"] >= 45) & (tr["pa_trap_deg"] <= 115), "#d62728", "s-"),
        ("Western Veil (West, PA 220°–320°)", (tr["pa_trap_deg"] >= 220) & (tr["pa_trap_deg"] <= 320), "#1f77b4", "^-"),
    ]
    for lbl, smask, col, fmt in sectors:
        meds, iqr_lo, iqr_hi = [], [], []
        for r0, r1 in zip(r_edges[:-1], r_edges[1:]):
            vals = tr.loc[smask & (tr["r_trap_pc"] >= r0) & (tr["r_trap_pc"] < r1), "av_nicer"]
            if len(vals) >= 4:
                meds.append(vals.median())
                iqr_lo.append(vals.quantile(0.25))
                iqr_hi.append(vals.quantile(0.75))
            else:
                meds.append(np.nan); iqr_lo.append(np.nan); iqr_hi.append(np.nan)
        meds, iqr_lo, iqr_hi = np.array(meds), np.array(iqr_lo), np.array(iqr_hi)
        ax.plot(r_cen, meds, fmt, color=col, lw=2.0, label=lbl)
        ax.fill_between(r_cen, iqr_lo, iqr_hi, color=col, alpha=0.14)
    ax.axvline(0.24, color="purple", ls="--", lw=1.2, label="Orion Bar front (~0.24 pc)")
    ax.set_xlabel("Projected Distance from θ¹ Ori C (pc)")
    ax.set_ylabel(r"Median Stellar Extinction $A_V$ (mag, IQR shaded)")
    ax.set_title("Directional Extinction Profiles Around Trapezium")
    ax.set_ylim(-0.5, 16.5)
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)

    fig.savefig(FIG_DIR / "fig06_nicer_extinction_and_rv.png")
    plt.close(fig)
    print(f"[Figures] Saved fig06_nicer_extinction_and_rv.png in {FIG_DIR}")


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    cat_path = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df = pd.read_parquet(cat_path)
    print(f"[Phase 3] Loaded {len(df):,} sources from {cat_path}")

    rv_res = measure_rv_reddening_law(df)
    print(
        f"[R_V Test] Optical-NIR slope E(062-106)/E(106-213) = {rv_res['opt_nir_slope_all']['slope']:.3f} "
        f"+/- {rv_res['opt_nir_slope_all']['slope_err']:.3f} (N={rv_res['opt_nir_slope_all']['n']}) "
        f"-> implied R_V = {rv_res['implied_Rv_G23_all']:.2f} (G23) / {rv_res['implied_Rv_F99_all']:.2f} (F99) "
        f"[models: G23 Rv3.1={rv_res['model_ref']['G23_Rv31_opt_nir']:.3f}, Rv5.5={rv_res['model_ref']['G23_Rv55_opt_nir']:.3f}]"
    )
    print(
        f"           Inner (<0.30 pc): slope={rv_res['opt_nir_slope_inner_lt_0p3pc']['slope']:.3f}±{rv_res['opt_nir_slope_inner_lt_0p3pc']['slope_err']:.3f} (Rv~{rv_res['implied_Rv_G23_inner']:.2f}, N={rv_res['opt_nir_slope_inner_lt_0p3pc']['n']}) | "
        f"Outer (>=0.30 pc): slope={rv_res['opt_nir_slope_outer_ge_0p3pc']['slope']:.3f}±{rv_res['opt_nir_slope_outer_ge_0p3pc']['slope_err']:.3f} (Rv~{rv_res['implied_Rv_G23_outer']:.2f}, N={rv_res['opt_nir_slope_outer_ge_0p3pc']['n']})"
    )

    # Adopt Orion R_V = 5.5 (and check consistency with empirical result)
    rv_use = 5.5
    df, nicer_meta = compute_nicer_av(df, rv_adopt=rv_use)
    maps = build_2d_nicer_map(df)

    # Save enriched master catalog with per-star av_nicer back to Derived/ (for Phase 4!)
    df.to_parquet(cat_path, index=False)
    # Save 2D map arrays to Derived/ for notebook exploration
    np.savez_compressed(
        DERIVED_DIR / "orion_m42_nicer_av_map.npz",
        ra_grid=maps["ra_grid"], dec_grid=maps["dec_grid"],
        av_2d=maps["av_2d"], err_2d=maps["err_2d"],
        fwhm_2d=maps["fwhm_2d"], bkg062_2d=maps["bkg062_2d"],
    )

    summary = {
        "rv_grain_growth_test": {k: v for k, v in rv_res.items() if not k.endswith("_curve") and k != "rv_grid"},
        "nicer_av_stats": nicer_meta,
        "map_summary": {
            "map_max_av": maps["map_max_av"],
            "map_med_av": maps["map_med_av"],
            "map_med_fwhm_arcsec": maps["map_med_fwhm_arcsec"],
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(TABLE_DIR / "phase3_extinction_rv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_phase3_figures(df, rv_res, nicer_meta, maps)
    print(f"\n=== PHASE 3 COMPLETE in {time.time() - t0:.1f}s ===")
    print(json.dumps({"nicer_av_med": nicer_meta["av_median_all"], "av_p90": nicer_meta["av_p90_all"], "map_max_av": maps["map_max_av"], "per_tile_av": nicer_meta["per_tile_av"]}, indent=2))


if __name__ == "__main__":
    main()
