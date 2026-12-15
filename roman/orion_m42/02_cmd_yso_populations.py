#!/usr/bin/env python3
"""Phase 2: Orion M42 5-band CMDs, NIR Color-Color YSO/Disk Census, Trapezium Radiative Feedback
(radial disk fraction & Orion Bar ionization profile), and 5-band Proplyd L3 Cutout Gallery.
"""
import json
import time
import warnings
from pathlib import Path

import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

from astro_models import compute_blackbody_ab_colors, compute_roman_extinction_ratios
from config import (
    DERIVED_DIR,
    DIST_MOD,
    DISTANCE_PC,
    FIG_DIR,
    FILTERS,
    LANDMARKS,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    TILE_LABELS,
    TILES,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]


def wilson_ci(k: int, n: int, z: float = 1.0) -> tuple[float, float, float]:
    """Binomial proportion and 1-sigma (z=1.0) Wilson confidence interval."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def classify_yso_ir_excess(df: pd.DataFrame, ext_rv55: dict, ext_rv31: dict, frozen: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Identify K-band (F213) IR-excess circumstellar disk candidates in the NIR (F158-F213 vs F106-F158) CCD.
    Uses empirical calibration of the unreddened Gaia-confirmed ONC photosphere locus + G23 reddening slope.

    ``frozen`` (keys ``phot_ridge_delta_med``, ``phot_ridge_delta_mad``) fixes the photospheric ridge to a previous
    calibration, so a control field or an injection run is classified with the science-field thresholds.
    """
    df = df.copy()
    # Reddening slope d(F106-F158) / d(F158-F213)
    slope_55 = (ext_rv55["F106"] - ext_rv55["F158"]) / (ext_rv55["F158"] - ext_rv55["F213"])
    slope_31 = (ext_rv31["F106"] - ext_rv31["F158"]) / (ext_rv31["F158"] - ext_rv31["F213"])

    # Clean 3-band NIR point-source sample (spike-vetoed + ZERO core-NaN/CR-hole pixels! F106, F158, F213 SNR >= 8)
    nir_ok = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(0) < 0.12)
        & (df["snr_F106"] >= 8) & (df["snr_F158"] >= 8) & (df["snr_F213"] >= 8)
        & (df["core_nan_F106"] == 0) & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F106"]) & (~df["core_hole_F158"]) & (~df["core_hole_F213"])
        & (~df["sat_F106"]) & (~df["sat_F158"]) & (~df["sat_F213"])
        & (~df["halo_F213"])
    )

    x_col = df["col_158_213"]   # H - K analog (AB)
    y_col = df["col_106_158"]   # Y - H analog (AB)
    ex_col = np.hypot(df["mag_err_F158"], df["mag_err_F213"])
    ey_col = np.hypot(df["mag_err_F106"], df["mag_err_F158"])

    # Reddening-invariant horizontal distance rightward of the reddening vector (using Orion R_V=5.5 slope, also check 3.1):
    # Along pure reddening: (F106 - F158) = slope * (F158 - F213) + intercept
    # => delta_ir = (F158 - F213) - (F106 - F158) / slope
    # Larger (more positive) delta_ir = stronger K-band (2.13 um) hot inner-disk IR excess!
    delta_ir_55 = x_col - y_col / slope_55
    sigma_delta = np.hypot(ex_col, ey_col / slope_55)

    # Calibrate empirical zero-point & intrinsic photospheric width on clean optical+NIR stars
    # Use the blue-side (lower-half) dispersion around the main photospheric locus so red IR-excess YSOs never inflate MAD!
    phot_ref = nir_ok & (df["snr_F062"] >= 6) & (df["col_062_106"] < 3.5) & (y_col < 1.8) & (x_col < 0.8)
    if np.sum(phot_ref) < 25:
        phot_ref = nir_ok & (y_col < 1.5) & (x_col < 0.6)
    vals_ref = delta_ir_55[phot_ref].dropna()
    # Mode/core of photospheric band (35th-50th percentile avoids right tail from disks)
    med_phot = float(vals_ref.quantile(0.45))
    lower_half = vals_ref[vals_ref <= med_phot]
    mad_phot = float(1.4826 * np.median(med_phot - lower_half)) if len(lower_half) >= 10 else 0.16
    if frozen is not None:
        med_phot, mad_phot = float(frozen["phot_ridge_delta_med"]), float(frozen["phot_ridge_delta_mad"])
    # Standard K-band excess threshold: max(0.30 mag, 2.2 * photospheric_sigma) & >= 3 * photometric error
    excess_margin = max(0.30, min(0.55, 2.2 * mad_phot))
    ir_excess_val = delta_ir_55 - med_phot

    df["delta_ir_55"] = ir_excess_val
    df["delta_ir_err"] = sigma_delta
    df["nir_ccd_clean"] = nir_ok
    df["is_ir_excess_yso"] = (
        nir_ok
        & (ir_excess_val > excess_margin)
        & (ir_excess_val > 3.0 * np.maximum(sigma_delta, 0.03))
        & (x_col > -0.25)  # exclude noisy blue outliers
    )

    # Also define a strict common-depth volume/magnitude-limited sample for UNBIASED radial Trapezium feedback tests!
    # At r=0.05 pc (Trapezium core), 3-sigma depth is ~20.6 AB in F213; so F213 <= 19.2 (SNR>=10) is uniform across ALL radii!
    common_depth = (
        nir_ok
        & (df["mag_F213"] <= 19.2)
        & (df["snr_F106"] >= 10) & (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10)
    )
    df["common_depth_feedback_sample"] = common_depth

    stats = {
        "slope_rv55": float(slope_55),
        "slope_rv31": float(slope_31),
        "n_nir_ccd_clean": int(nir_ok.sum()),
        "n_phot_ref": int(phot_ref.sum()),
        "phot_ridge_delta_med": med_phot,
        "phot_ridge_delta_mad": mad_phot,
        "ir_excess_threshold_mag": float(excess_margin),
        "n_ir_excess_yso_all": int(df["is_ir_excess_yso"].sum()),
        "ir_excess_frac_all": float(df["is_ir_excess_yso"].sum() / max(nir_ok.sum(), 1)),
        "n_common_depth_sample": int(common_depth.sum()),
        "n_common_depth_yso": int((common_depth & df["is_ir_excess_yso"]).sum()),
        "common_depth_yso_frac": float((common_depth & df["is_ir_excess_yso"]).sum() / max(common_depth.sum(), 1)),
    }
    return df, stats


def analyze_trapezium_feedback(df: pd.DataFrame) -> dict:
    """Measure radial disk-excess fraction, compact-proplyd density, and nebular ionization contrast vs r(theta1 Ori C)."""
    cd = df[df["common_depth_feedback_sample"]].copy()
    # Radial bins (pc at d = 400 pc)
    r_edges = np.array([0.0, 0.12, 0.22, 0.35, 0.50, 0.70, 1.00])
    radial_rows = []
    for r0, r1 in zip(r_edges[:-1], r_edges[1:]):
        sub = cd[(cd["r_trap_pc"] >= r0) & (cd["r_trap_pc"] < r1)]
        n = len(sub)
        k = int(sub["is_ir_excess_yso"].sum())
        p, lo, hi = wilson_ci(k, n, z=1.0)
        # Also measure median local nebular brightness & F062/F213 ionization contrast in this annulus (all sources)
        ann_all = df[(df["r_trap_pc"] >= r0) & (df["r_trap_pc"] < r1)]
        bkg062 = float(ann_all["bkg_F062"].median())
        bkg213 = float(ann_all["bkg_F213"].median())
        ion_ratio = float((ann_all["bkg_F062"] / np.maximum(ann_all["bkg_F213"], 0.1)).median())
        med_c158_213 = float(sub["col_158_213"].median()) if n >= 5 else np.nan
        radial_rows.append({
            "r_min_pc": float(r0), "r_max_pc": float(r1), "r_mid_pc": float(0.5 * (r0 + r1)),
            "n_stars": int(n), "n_yso": int(k),
            "disk_frac": float(p) if np.isfinite(p) else None,
            "disk_frac_lo": float(lo) if np.isfinite(lo) else None,
            "disk_frac_hi": float(hi) if np.isfinite(hi) else None,
            "med_bkg_F062": bkg062, "med_bkg_F213": bkg213, "med_ion_ratio_062_213": ion_ratio,
            "med_col_158_213": med_c158_213,
        })

    # Statistical tests: Inner Trapezium (r < 0.20 pc) vs Outer ONC (r >= 0.35 pc)
    inner = cd[cd["r_trap_pc"] < 0.20]
    outer = cd[cd["r_trap_pc"] >= 0.35]
    k_in, n_in = int(inner["is_ir_excess_yso"].sum()), len(inner)
    k_out, n_out = int(outer["is_ir_excess_yso"].sum()), len(outer)
    odds_ratio, p_fisher = fisher_exact([[k_in, n_in - k_in], [k_out, n_out - k_out]]) if (n_in > 0 and n_out > 0) else (np.nan, np.nan)
    rho_sp, p_sp = spearmanr(cd["r_trap_pc"], cd["delta_ir_55"]) if len(cd) >= 10 else (np.nan, np.nan)

    # Also test specifically at brighter cutoff (F213 <= 18.0 AB) to verify zero completeness bias!
    cd_b = cd[cd["mag_F213"] <= 18.0]
    in_b = cd_b[cd_b["r_trap_pc"] < 0.20]
    out_b = cd_b[cd_b["r_trap_pc"] >= 0.35]

    # Orion Bar cross-section: slice perpendicular to the Bar (PA 125 deg to 165 deg from theta1 Ori C)
    bar_sel = df[(df["pa_trap_deg"] >= 120.0) & (df["pa_trap_deg"] <= 165.0) & (df["r_trap_pc"] <= 0.65)]
    bar_edges = np.linspace(0.02, 0.62, 16)
    bar_profile = []
    for b0, b1 in zip(bar_edges[:-1], bar_edges[1:]):
        sub = bar_sel[(bar_sel["r_trap_pc"] >= b0) & (bar_sel["r_trap_pc"] < b1)]
        if len(sub) >= 3:
            bar_profile.append({
                "r_mid_pc": float(0.5 * (b0 + b1)),
                "r_mid_arcsec": float(0.5 * (b0 + b1) / DISTANCE_PC * 206264.8),
                "n": int(len(sub)),
                "bkg_F062": float(sub["bkg_F062"].median()),
                "bkg_F106": float(sub["bkg_F106"].median()),
                "bkg_F213": float(sub["bkg_F213"].median()),
                "ratio_062_213": float((sub["bkg_F062"] / np.maximum(sub["bkg_F213"], 0.1)).median()),
            })

    return {
        "radial_disk_profile": radial_rows,
        "inner_r_lt_0p20_pc": {"n": n_in, "n_yso": k_in, "frac": k_in / max(n_in, 1)},
        "outer_r_ge_0p35_pc": {"n": n_out, "n_yso": k_out, "frac": k_out / max(n_out, 1)},
        "fisher_exact_odds_ratio": float(odds_ratio),
        "fisher_exact_p_value": float(p_fisher),
        "spearman_r_vs_delta_ir": {"rho": float(rho_sp), "p_value": float(p_sp)},
        "bright_check_F213_le_18": {
            "inner_n": len(in_b), "inner_yso": int(in_b["is_ir_excess_yso"].sum()),
            "inner_frac": float(in_b["is_ir_excess_yso"].sum() / max(len(in_b), 1)),
            "outer_n": len(out_b), "outer_yso": int(out_b["is_ir_excess_yso"].sum()),
            "outer_frac": float(out_b["is_ir_excess_yso"].sum() / max(len(out_b), 1)),
        },
        "orion_bar_profile": bar_profile,
    }


def select_and_plot_proplyds(df: pd.DataFrame) -> pd.DataFrame:
    """Identify candidate proplyds / externally photoevaporated compact disks near Trapezium & Orion Bar
    and generate a 5-band registered L3 postage-stamp gallery with arrows pointing to theta1 Ori C!
    """
    # Proplyd signature in Roman WFI (STRICT spike veto: ridge < 0.08 in all bands!):
    # - Inside the Trapezium FUV/EUV irradiation zone (r = 0.015 to 0.38 pc from theta1 Ori C)
    # - Round/compact ionized core (zero diffraction spikes!) with bright F062 (H-alpha ionization cusp) + F213 (central star / disk)
    # - Either genuine compact-extended ionized envelope (lower C35) OR strong K-band IR-excess disk near Trapezium!
    cand = df[
        (~df["is_spike_artifact"])
        & (df["ridge_med_det"].fillna(1.0) < 0.06)
        & (df["ridge_F062"].fillna(1.0) < 0.10)
        & (df["ridge_F213"].fillna(1.0) < 0.10)
        & (df["r_trap_pc"] >= 0.015) & (df["r_trap_pc"] <= 0.38)
        & (df["snr_F062"] >= 10) & (df["snr_F213"] >= 12)
        & (~df["sat_F062"]) & (~df["sat_F213"]) & (~df["halo_F062"]) & (~df["halo_F213"])
        & (
            df["is_compact_extended"]
            | ((df["c35_F062"] < 0.68) & (df["c35_F213"] < 0.72))
            | df["is_ir_excess_yso"]
        )
    ].copy()

    # Rank by combination of proximity to theta1 Ori C, optical+IR brightness, and compact extendedness / IR excess
    cand["proplyd_score"] = (
        (1.0 / np.maximum(cand["r_trap_pc"], 0.03))
        + 3.0 * cand["is_ir_excess_yso"].astype(float)
        + 2.0 * np.clip(0.68 - cand["c35_F213"].fillna(0.68), 0, 0.4) * 5.0
        + 0.5 * np.log10(np.maximum(cand["snr_F062"], 1.0))
    )
    cand = cand.sort_values("proplyd_score", ascending=False).reset_index(drop=True)
    # Keep well-separated top 8 candidates (at least 4" apart so gallery shows distinct systems!)
    selected_idx = []
    for i, row in cand.iterrows():
        too_close = False
        for j in selected_idx:
            prev = cand.loc[j]
            sep_arcsec = np.hypot((row["ra"] - prev["ra"]) * np.cos(np.deg2rad(-5.4)), row["dec"] - prev["dec"]) * 3600.0
            if sep_arcsec < 4.0:
                too_close = True
                break
        if not too_close:
            selected_idx.append(i)
        if len(selected_idx) == 8:
            break
    top8 = cand.loc[selected_idx].reset_index(drop=True)
    print(f"[Proplyds] Identified {len(cand)} compact ionized/disk candidates within 0.38 pc of θ¹ Ori C; plotting top {len(top8)} 5-band cutouts.")

    if len(top8) == 0:
        return cand

    # Load only the tiles needed for these 8 cutouts (typically x40y57 and x40y56!)
    needed_tiles = sorted(top8["tile"].unique())
    cutout_bands = ["F062", "F106", "F158", "F213"]
    half = 27  # 55x55 px = 3.02" x 3.02" = 1,210 x 1,210 AU at 400 pc!
    stamps = {i: {} for i in range(len(top8))}

    for tile in needed_tiles:
        sub_idx = top8.index[top8["tile"] == tile].tolist()
        for filt in cutout_bands:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)
                for idx_row in sub_idx:
                    xc = int(round(top8.loc[idx_row, f"x_{filt}"]))
                    yc = int(round(top8.loc[idx_row, f"y_{filt}"]))
                    if half <= xc < data.shape[1] - half and half <= yc < data.shape[0] - half:
                        stamps[idx_row][filt] = data[yc - half : yc + half + 1, xc - half : xc + half + 1].copy()

    # Plot 8 rows x 5 columns (F062, F106, F158, F213, RGB=F213/F106/F062)
    nrows = len(top8)
    fig, axes = plt.subplots(nrows, 5, figsize=(13.5, 2.35 * nrows), constrained_layout=True)
    if nrows == 1:
        axes = axes[None, :]

    def _stretch(img: np.ndarray) -> np.ndarray:
        fin = img[np.isfinite(img)]
        if fin.size == 0:
            return np.zeros_like(img)
        lo = np.percentile(fin, 10)
        hi = np.percentile(fin, 99.3)
        norm = np.clip((img - lo) / max(hi - lo, 1e-4), 0, 1)
        return np.arcsinh(norm * 8.0) / np.arcsinh(8.0)

    for r_i in range(nrows):
        row = top8.loc[r_i]
        # Direction vector in image coords pointing TOWARD theta1 Ori C (N=+y, E=-x)
        dra = (TRAP_RA - row["ra"]) * np.cos(np.deg2rad(-5.4))
        ddec = TRAP_DEC - row["dec"]
        norm_v = max(np.hypot(dra, ddec), 1e-9)
        ux = -dra / norm_v   # +x is West (-RA)
        uy = ddec / norm_v   # +y is North (+Dec)

        for c_i, filt in enumerate(cutout_bands):
            ax = axes[r_i, c_i]
            img = stamps[r_i].get(filt, np.zeros((2 * half + 1, 2 * half + 1)))
            ax.imshow(_stretch(img), origin="lower", cmap="magma")
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(filt, fontsize=11, fontweight="bold")
            if c_i == 0:
                tag = "IR-ex" if row["is_ir_excess_yso"] else "Ext"
                ax.set_ylabel(
                    f"#{row['source_id']} ({tag})\nr={row['r_trap_pc']:.2f} pc\nF213={row['mag_F213']:.1f}",
                    fontsize=8.5,
                )
            # Draw small cyan arrow pointing toward theta1 Ori C on F062 panel
            if c_i == 0:
                ax.annotate(
                    "", xy=(10 + 7 * ux, 10 + 7 * uy), xytext=(10, 10),
                    arrowprops=dict(arrowstyle="->", color="cyan", lw=1.4),
                )
                ax.text(3, 47, "→ θ¹C", color="cyan", fontsize=7.5, fontweight="bold")

        # 5th col: RGB composite (R=F213, G=F106, B=F062)
        ax_rgb = axes[r_i, 4]
        if all(f in stamps[r_i] for f in ("F213", "F106", "F062")):
            rgb = np.clip(np.stack([
                _stretch(stamps[r_i]["F213"]),
                _stretch(stamps[r_i]["F106"]),
                _stretch(stamps[r_i]["F062"]),
            ], axis=-1), 0.0, 1.0)
            ax_rgb.imshow(rgb, origin="lower")
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
        if r_i == 0:
            ax_rgb.set_title("RGB (213/106/062)", fontsize=10.5, fontweight="bold")
        # 1" = 400 AU scalebar on bottom row
        if r_i == nrows - 1:
            bar_px = 1.0 / PIXEL_SCALE_ARCSEC
            ax_rgb.plot([5, 5 + bar_px], [6, 6], color="white", lw=2.0)
            ax_rgb.text(5, 9, '1" (400 AU)', color="white", fontsize=7.5, fontweight="bold")

    fig.suptitle("Orion M42 Compact Proplyd / Photoevaporated Disk Candidates (3.0″ × 3.0″ = 1,200 AU Cutouts)", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig05_proplyd_cutout_gallery.png")
    plt.close(fig)
    return cand


def make_phase2_figures(df: pd.DataFrame, ext_55: dict, ext_31: dict, yso_stats: dict, fb_stats: dict) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    teff_grid = np.array([10000, 7000, 5500, 4500, 3800, 3300, 2900, 2500], dtype=float)
    bb = compute_blackbody_ab_colors(teff_grid, av=0.0, rv=5.5)

    # --- Figure 3: 5-band CMDs & NIR Color-Color Diagram ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), constrained_layout=True)

    # Panel A: F158 - F213 vs F213 CMD
    ax = axes[0]
    pt = df[df["is_clean_star"] & (df["snr_F158"] >= 5) & (df["snr_F213"] >= 5) & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0) & (~df["core_hole_F158"]) & (~df["core_hole_F213"]) & (~df["sat_F158"]) & (~df["sat_F213"])]
    drop = pt[pt["cov_F062"] & (~(pt["snr_F062"] >= 3))]
    onc = pt[pt["gaia_onc_member"]]
    yso = pt[pt["is_ir_excess_yso"]]

    ax.scatter(pt["col_158_213"], pt["mag_F213"], s=4, c="#555555", alpha=0.35, rasterized=True, label=f"All point sources (N={len(pt):,})")
    ax.scatter(drop["col_158_213"], drop["mag_F213"], s=6, c="#8c564b", alpha=0.45, rasterized=True, label=f"F062 dropouts (N={len(drop):,})")
    ax.scatter(onc["col_158_213"], onc["mag_F213"], s=18, facecolors="none", edgecolors="#1f77b4", lw=0.9, label=f"Gaia ONC members (N={len(onc)})")
    ax.scatter(yso["col_158_213"], yso["mag_F213"], s=14, c="#d62728", alpha=0.80, label=f"IR-excess YSOs (N={len(yso)})")
    # Reddening arrow A_V = 10 mag (R_V = 5.5)
    dcol = 10.0 * (ext_55["F158"] - ext_55["F213"])
    dmag = 10.0 * ext_55["F213"]
    ax.annotate("", xy=(0.8 + dcol, 15.5 + dmag), xytext=(0.8, 15.5),
                arrowprops=dict(arrowstyle="->", color="black", lw=2.0))
    ax.text(0.8 + 0.5 * dcol, 15.1, r"$A_V=10$", fontsize=8.5, fontweight="bold")
    # Approximate substellar mass markers at d=400 pc (A_V~0)
    for m_ab, lbl in [(16.5, "~75 M_J (H-burn)"), (20.2, "~13 M_J (D-burn)"), (23.0, "~5 M_J (PMO)")]:
        ax.axhline(m_ab, color="teal", ls=":", lw=0.9, alpha=0.7)
        ax.text(-0.95, m_ab - 0.15, lbl, color="teal", fontsize=7.5)
    ax.set_xlim(-1.05, 2.35)
    ax.set_ylim(25.2, 13.8)
    ax.set_xlabel("F158 − F213 (AB mag)")
    ax.set_ylabel("F213 (AB mag)")
    ax.set_title("Near-IR CMD (M42 Core, d = 400 pc)")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.88)
    ax.grid(alpha=0.22)
    ax_r = ax.twinx()
    ax_r.set_ylim(25.2 - DIST_MOD, 13.8 - DIST_MOD)
    ax_r.set_ylabel(r"$M_{\rm F213}$ (AB, $A_V=0$)", fontsize=9)

    # Panel B: Optical-NIR CMD (F062 - F158 vs F158)
    ax = axes[1]
    opt = df[df["is_clean_star"] & (df["snr_F062"] >= 5) & (df["snr_F158"] >= 5) & (df["core_nan_F062"] == 0) & (df["core_nan_F158"] == 0) & (~df["core_hole_F062"]) & (~df["core_hole_F158"]) & (~df["sat_F062"]) & (~df["sat_F158"])]
    onc_o = opt[opt["gaia_onc_member"]]
    yso_o = opt[opt["is_ir_excess_yso"]]
    ax.scatter(opt["col_062_158"], opt["mag_F158"], s=5, c="#555555", alpha=0.40, rasterized=True, label=f"Optical+NIR stars (N={len(opt):,})")
    ax.scatter(onc_o["col_062_158"], onc_o["mag_F158"], s=18, facecolors="none", edgecolors="#1f77b4", lw=0.9, label=f"Gaia ONC members (N={len(onc_o)})")
    ax.scatter(yso_o["col_062_158"], yso_o["mag_F158"], s=15, c="#d62728", alpha=0.80, label=f"IR-excess YSOs (N={len(yso_o)})")
    dcol_o = 5.0 * (ext_55["F062"] - ext_55["F158"])
    dmag_o = 5.0 * ext_55["F158"]
    ax.annotate("", xy=(1.5 + dcol_o, 15.2 + dmag_o), xytext=(1.5, 15.2),
                arrowprops=dict(arrowstyle="->", color="black", lw=2.0))
    ax.text(1.6 + 0.3 * dcol_o, 14.9, r"$A_V=5$", fontsize=8.5, fontweight="bold")
    ax.set_xlim(-1.0, 8.0)
    ax.set_ylim(25.2, 13.8)
    ax.set_xlabel("F062 − F158 (AB mag)")
    ax.set_ylabel("F158 (AB mag)")
    ax.set_title("Optical–NIR CMD (Pre-Main Sequence & Reddening)")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.88)
    ax.grid(alpha=0.22)

    # Panel C: NIR Color-Color Diagram (F158 - F213 vs F106 - F158)
    ax = axes[2]
    ccd = df[df["nir_ccd_clean"]]
    yso_c = ccd[ccd["is_ir_excess_yso"]]
    onc_c = ccd[ccd["gaia_onc_member"]]
    ax.scatter(ccd["col_158_213"], ccd["col_106_158"], s=6, c="#666666", alpha=0.35, rasterized=True, label=f"Clean NIR stars (N={len(ccd):,})")
    ax.scatter(onc_c["col_158_213"], onc_c["col_106_158"], s=18, facecolors="none", edgecolors="#1f77b4", lw=0.9, label=f"Gaia ONC (N={len(onc_c)})")
    ax.scatter(yso_c["col_158_213"], yso_c["col_106_158"], s=14, c="#d62728", alpha=0.85, label=f"IR-excess disks (N={len(yso_c)}, {100*yso_stats['ir_excess_frac_all']:.1f}%)")
    # Synthetic photosphere locus (blackbody 2500-10000 K)
    ax.plot(bb["col_158_213"], bb["col_106_158"], color="navy", lw=2.2, label="Blackbody photospheres (2.5–10 kK)")
    # Reddening boundary line separating reddened photospheres from IR-excess YSOs
    y_line = np.linspace(-0.8, 3.8, 100)
    x_bound = yso_stats["phot_ridge_delta_med"] + yso_stats["ir_excess_threshold_mag"] + y_line / yso_stats["slope_rv55"]
    ax.plot(x_bound, y_line, color="#d62728", ls="--", lw=1.6, label=f"IR-excess cut ($R_V=5.5$)")
    # Show R_V=3.1 vs R_V=5.5 reddening vectors from cool end
    for rv_lbl, ext_m, col_v, ls_v in [("R_V=5.5 (Orion)", ext_55, "darkorange", "-"), ("R_V=3.1 (ISM)", ext_31, "seagreen", ":")]:
        dx_r = 15.0 * (ext_m["F158"] - ext_m["F213"])
        dy_r = 15.0 * (ext_m["F106"] - ext_m["F158"])
        ax.plot([bb["col_158_213"][-1], bb["col_158_213"][-1] + dx_r],
                [bb["col_106_158"][-1], bb["col_106_158"][-1] + dy_r],
                color=col_v, ls=ls_v, lw=1.8, label=f"Reddening {rv_lbl} ($A_V=15$)")
    ax.set_xlim(-0.95, 2.2)
    ax.set_ylim(-0.95, 3.8)
    ax.set_xlabel("F158 − F213 (AB mag)")
    ax.set_ylabel("F106 − F158 (AB mag)")
    ax.set_title("Near-IR Color–Color Diagram & Disk Selection")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.90)
    ax.grid(alpha=0.22)

    fig.savefig(FIG_DIR / "fig03_cmds_and_nir_ccd.png")
    plt.close(fig)

    # --- Figure 4: Trapezium Radiative Feedback (3 panels) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel A: Radial IR-excess disk fraction vs distance from theta1 Ori C (common-depth F213 <= 19.2)
    ax = axes[0]
    rad = pd.DataFrame(fb_stats["radial_disk_profile"])
    valid_r = rad["disk_frac"].notna()
    r_m = rad.loc[valid_r, "r_mid_pc"]
    f_d = rad.loc[valid_r, "disk_frac"] * 100.0
    err_lo = (rad.loc[valid_r, "disk_frac"] - rad.loc[valid_r, "disk_frac_lo"]) * 100.0
    err_hi = (rad.loc[valid_r, "disk_frac_hi"] - rad.loc[valid_r, "disk_frac"]) * 100.0
    ax.errorbar(r_m, f_d, yerr=[err_lo, err_hi], fmt="o-", color="#d62728", lw=2.0, capsize=4, markersize=7,
                label=f"F213 ≤ 19.2 AB (N={yso_stats['n_common_depth_sample']})")
    for _, rw in rad[valid_r].iterrows():
        ax.annotate(f"{int(rw['n_yso'])}/{int(rw['n_stars'])}", (rw["r_mid_pc"], rw["disk_frac"] * 100.0 + 2.2),
                    ha="center", fontsize=7.5, color="#333333")
    ax.axvspan(0.0, 0.20, color="gold", alpha=0.14, label="Intense FUV/EUV zone (<0.20 pc)")
    ax.axvline(0.24, color="purple", ls="--", lw=1.2, label="Orion Bar PDR (~0.24 pc)")
    ax.set_xlabel("Projected Distance from θ¹ Ori C (pc, d = 400 pc)")
    ax.set_ylabel("NIR Disk-Excess Fraction (%)")
    p_fi = fb_stats["fisher_exact_p_value"]
    ax.set_title(f"Disk Fraction vs. Radius (Common Depth)\nFisher inner vs. outer p = {p_fi:.3g}")
    ax.set_ylim(0, max(55, (f_d + err_hi).max() + 10))
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.28)

    # Panel B: Orion Bar PDR Radiative Feedback Cross-Section (SE slice PA=120-165 deg)
    ax = axes[1]
    bp = pd.DataFrame(fb_stats["orion_bar_profile"])
    if len(bp) > 0:
        ax.plot(bp["r_mid_pc"], bp["bkg_F062"], "o-", color="#1f77b4", lw=2.0, label="F062 (0.62 µm, Hα / ionized gas)")
        ax.plot(bp["r_mid_pc"], bp["bkg_F106"], "s-", color="#2ca02c", lw=1.8, label="F106 (1.06 µm, He I / continuum)")
        ax.plot(bp["r_mid_pc"], bp["bkg_F213"], "^-", color="#d62728", lw=2.0, label="F213 (2.13 µm, H₂ / Brγ / dust)")
        ax.axvline(0.24, color="purple", ls="--", lw=1.3, label="Orion Bar ionization front")
        ax2 = ax.twinx()
        ax2.plot(bp["r_mid_pc"], bp["ratio_062_213"], "k:", lw=1.6, label="F062 / F213 ratio")
        ax2.set_ylabel("Ionization Contrast (F062 / F213)", color="black", fontsize=9)
        ax2.set_ylim(0.95, 1.92)
    ax.set_xlabel("Projected Distance SE from θ¹ Ori C (pc, PA 120°–165°)")
    ax.set_ylabel("Local Nebular Surface Brightness (MJy/sr)")
    ax.set_yscale("log")
    ax.set_title("Trapezium → Orion Bar PDR Radiation Profile")
    if len(bp) > 0:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="lower left", framealpha=0.96).set_zorder(30)
    else:
        ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Spatial Map of IR-Excess Disks vs. Diskless Stars + Trapezium Radii
    ax = axes[2]
    cd = df[df["common_depth_feedback_sample"]]
    no_d = cd[~cd["is_ir_excess_yso"]]
    yes_d = cd[cd["is_ir_excess_yso"]]
    ax.scatter(no_d["ra"], no_d["dec"], s=8, c="#888888", alpha=0.45, label=f"Diskless / Photospheres (N={len(no_d)})")
    ax.scatter(yes_d["ra"], yes_d["dec"], s=20, c="#d62728", edgecolor="black", lw=0.3, alpha=0.90, label=f"IR-excess YSO disks (N={len(yes_d)})")
    # Draw concentric 0.15 pc, 0.30 pc, 0.50 pc circles around theta1 Ori C
    th = np.linspace(0, 2 * np.pi, 200)
    cosd = np.cos(np.deg2rad(TRAP_DEC))
    for r_pc, ls_c in [(0.15, "-"), (0.30, "--"), (0.50, ":")]:
        d_deg = np.rad2deg(r_pc / DISTANCE_PC)
        ax.plot(TRAP_RA + (d_deg / cosd) * np.cos(th), TRAP_DEC + d_deg * np.sin(th), color="gold", ls=ls_c, lw=1.3)
        ax.text(TRAP_RA - (d_deg / cosd) * 0.72, TRAP_DEC + d_deg * 0.72, f"{r_pc:.2f} pc", color="goldenrod", fontsize=7.5, fontweight="bold")
    ax.scatter([TRAP_RA], [TRAP_DEC], s=140, marker="*", color="cyan", edgecolor="black", lw=0.8, zorder=15, label="θ¹ Ori C")
    ax.invert_xaxis()
    ax.set_xlabel("Right Ascension (deg)")
    ax.set_ylabel("Declination (deg)")
    ax.set_title("Spatial Distribution of YSO Disks Around Trapezium")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    ax.grid(alpha=0.22)

    fig.savefig(FIG_DIR / "fig04_trapezium_feedback.png")
    plt.close(fig)
    print(f"[Figures] Saved fig03 and fig04 in {FIG_DIR}")


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    cat_path = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df = pd.read_parquet(cat_path)
    print(f"[Phase 2] Loaded {len(df):,} sources from {cat_path}")

    ext_55 = compute_roman_extinction_ratios(rv=5.5, teff_k=3500.0, av_ref=5.0, model_name="G23")
    ext_31 = compute_roman_extinction_ratios(rv=3.1, teff_k=3500.0, av_ref=5.0, model_name="G23")

    df, yso_stats = classify_yso_ir_excess(df, ext_55, ext_31)
    fb_stats = analyze_trapezium_feedback(df)
    proplyd_df = select_and_plot_proplyds(df)

    # Save enriched catalog back to Derived/ so Phase 3 & 4 can reuse YSO flags directly!
    df.to_parquet(cat_path, index=False)

    # Save lightweight CSV tables & JSON summary to repo outputs/tables/
    yso_cols = [
        "source_id", "tile", "ra", "dec", "r_trap_pc", "mag_F062", "mag_F106", "mag_F146", "mag_F158", "mag_F213",
        "col_106_158", "col_158_213", "delta_ir_55", "c35_F213", "gaia_onc_member",
    ]
    df.loc[df["is_ir_excess_yso"], yso_cols].sort_values("delta_ir_55", ascending=False).to_csv(
        TABLE_DIR / "phase2_yso_ir_excess_candidates.csv", index=False
    )
    proplyd_cols = [c for c in yso_cols + ["proplyd_score", "is_compact_extended", "is_ir_excess_yso"] if c in proplyd_df.columns]
    proplyd_df[proplyd_cols].head(50).to_csv(TABLE_DIR / "phase2_proplyd_candidates_top50.csv", index=False)

    summary = {
        "extinction_ratios_G23_Rv55": ext_55,
        "extinction_ratios_G23_Rv31": ext_31,
        "yso_stats": yso_stats,
        "trapezium_feedback": fb_stats,
        "n_proplyd_candidates": int(len(proplyd_df)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(TABLE_DIR / "phase2_yso_feedback_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_phase2_figures(df, ext_55, ext_31, yso_stats, fb_stats)
    print(f"\n=== PHASE 2 COMPLETE in {time.time() - t0:.1f}s ===")
    print(json.dumps({"yso_stats": yso_stats, "inner_vs_outer": {
        "inner_r<0.20pc": fb_stats["inner_r_lt_0p20_pc"],
        "outer_r>=0.35pc": fb_stats["outer_r_ge_0p35_pc"],
        "fisher_p": fb_stats["fisher_exact_p_value"],
        "spearman_r_vs_delta_ir": fb_stats["spearman_r_vs_delta_ir"],
        "bright_check_F213<=18": fb_stats["bright_check_F213_le_18"],
    }, "n_proplyd_candidates": len(proplyd_df)}, indent=2))


if __name__ == "__main__":
    main()
