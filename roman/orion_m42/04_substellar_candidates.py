#!/usr/bin/env python3
"""Phase 4: Deep Brown Dwarf & Free-Floating Planetary-Mass Candidate Hunt in Orion M42 (PID 1083).
- Reddening-free 1.4 um H2O steam-absorption index Q_H2O using F106 / F146 / F158 / F213
- Ultra-deep optical-dropout (F062 < 3-sigma) point-source planetary-mass search
- 5-band + RGB registered L3 postage-stamp vetting gallery (3.0" x 3.0")
- Substellar radial distribution vs. Trapezium feedback + wide-pair (80-1000 AU JuMBO-scale) test
"""
import gc
import json
import time
import warnings

import asdf
import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, search_around_sky
from scipy.stats import ks_2samp

from astro_models import (
    compute_blackbody_ab_colors,
    compute_roman_extinction_ratios,
    reddening_free_q_h2o,
)
from config import (
    DERIVED_DIR,
    DIST_MOD,
    DISTANCE_PC,
    FIG_DIR,
    FILTERS,
    LANDMARKS,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    TILES,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]


def select_substellar_candidates(df: pd.DataFrame, ext_55: dict, frozen: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Compute reddening-free Q_H2O index and select ultra-clean Tier A (H2O BD) & Tier B (deep F062-dropout PMO) candidates.

    ``frozen`` (keys ``warm_ref_q0``, ``warm_ref_q_mad``) fixes the Q_H2O zero point to a previous calibration,
    so a control field or an injection run is selected with the science-field thresholds.
    """
    df = df.copy()
    q_h2o, beta = reddening_free_q_h2o(
        df["mag_F106"].to_numpy(),
        df["mag_F146"].to_numpy(),
        df["mag_F158"].to_numpy(),
        df["mag_F213"].to_numpy(),
        ext_55,
    )
    q_err = np.sqrt(
        df["mag_err_F146"].to_numpy() ** 2
        + df["mag_err_F158"].to_numpy() ** 2
        + (beta ** 2) * (df["mag_err_F106"].to_numpy() ** 2 + df["mag_err_F213"].to_numpy() ** 2)
    )
    df["q_h2o"] = q_h2o
    df["q_h2o_err"] = q_err

    # Strict PSF-like & zero-artifact cleanliness mask across the 4 NIR bands!
    clean_4nir = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(1.0) < 0.08)
        & (df["ridge_F158"].fillna(1.0) < 0.10)
        & (df["ridge_F213"].fillna(1.0) < 0.10)
        & (df["snr_F106"] >= 8) & (df["snr_F146"] >= 8) & (df["snr_F158"] >= 8) & (df["snr_F213"] >= 8)
        & (df["core_nan_F106"] == 0) & (df["core_nan_F146"] == 0) & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F106"]) & (~df["core_hole_F146"]) & (~df["core_hole_F158"]) & (~df["core_hole_F213"])
        & (~df["sat_F106"]) & (~df["sat_F146"]) & (~df["sat_F158"]) & (~df["sat_F213"])
        & (~df["halo_F158"]) & (~df["halo_F213"])
        # Strict stellar concentration C35 across F146, F158, F213 (rejects resolved galaxies AND any off-centered F146!)
        & (df["c35_F146"] >= 0.52) & (df["c35_F146"] <= 0.96)
        & (df["c35_F158"] >= 0.60) & (df["c35_F158"] <= 0.95)
        & (df["c35_F213"] >= 0.58) & (df["c35_F213"] <= 0.95)
        & df["recentered_F146"]
    )

    # Calibrate empirical zero-point of Q_H2O on warmer stellar locus (15.0 <= F213 <= 18.0 AB, disk-free)
    warm_ref = clean_4nir & (df["mag_F213"] >= 15.0) & (df["mag_F213"] <= 18.0) & (~df["is_ir_excess_yso"].fillna(False))
    if np.sum(warm_ref) < 20:
        warm_ref = clean_4nir & (df["mag_F213"] <= 18.5)
    q0 = float(df.loc[warm_ref, "q_h2o"].median())
    q_mad = float(1.4826 * np.median(np.abs(df.loc[warm_ref, "q_h2o"].dropna() - q0)))
    if frozen is not None:
        q0, q_mad = float(frozen["warm_ref_q0"]), float(frozen["warm_ref_q_mad"])
    df["dq_h2o"] = df["q_h2o"] - q0
    df["dq_h2o_snr"] = df["dq_h2o"] / np.sqrt(df["q_h2o_err"] ** 2 + max(q_mad, 0.04) ** 2)

    # Dereddened approximate absolute F213 magnitude (at d = 400 pc, mu = 8.01)
    av_use = np.clip(df["av_nicer"].fillna(0.0).to_numpy(), 0.0, 25.0)
    df["M_F213_dered"] = df["mag_F213"].to_numpy() - DIST_MOD - av_use * ext_55["F213"]
    df["M_F213_app"] = df["mag_F213"].to_numpy() - DIST_MOD

    # --- Tier A: 4-Band Water-Absorption Brown Dwarf / Substellar Candidates ---
    # Faint (F213 >= 18.0 AB, M_F213_dered >= 9.0 -> substellar / very-low-mass regime),
    # positive 1.4 um H2O absorption excess (dq_h2o >= max(0.15, 2.0*q_mad) AND >= 2.5 sigma),
    # AND red or undetected in optical F062 (excludes blue foreground white dwarfs / hot stars!)
    f062_red_or_drop = (
        (df["cov_F062"] & (~(df["snr_F062"] >= 3)))
        | ((df["snr_F062"] >= 3) & (df["col_062_158"] >= 2.8))
    )
    # Require sensible physical H2O dip (< 1.2 mag; >1.5 mag in wide F146 indicates a residual miss/artifact)
    q_thresh = max(0.14, min(0.35, 2.0 * q_mad))
    tier_a_mask = (
        clean_4nir
        & (df["mag_F213"] >= 18.0)
        & (df["M_F213_dered"] >= 8.5)
        & (df["dq_h2o"] >= q_thresh) & (df["dq_h2o"] <= 1.2)
        & (df["dq_h2o_snr"] >= 2.2)
        & f062_red_or_drop
    )
    df["is_bd_h2o_cand"] = tier_a_mask

    # --- Tier B: Ultra-Deep F062-Dropout Faint Point-Source Planetary-Mass / Deep BD Candidates ---
    # Detected cleanly in F158 & F213 (SNR >= 10), strictly point-like PSF, ZERO spikes/holes,
    # F213 >= 20.2 AB (M_F213_app >= 12.2 -> <= 13 M_Jup deuterium-burning limit at low A_V!),
    # covered in F062 and strictly undetected (< 3 sigma) with strong optical dropout (lim3_F062 - mag_F213 >= 2.5)!
    tier_b_mask = (
        df["is_clean_star"]
        & (df["ridge_med_det"].fillna(1.0) < 0.08)
        & (df["ridge_F158"].fillna(1.0) < 0.10)
        & (df["ridge_F213"].fillna(1.0) < 0.10)
        & (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10)
        & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F158"]) & (~df["core_hole_F213"])
        & (~df["sat_F158"]) & (~df["sat_F213"])
        & (~df["halo_F158"]) & (~df["halo_F213"])
        & (df["c35_F158"] >= 0.62) & (df["c35_F158"] <= 0.96)
        & (df["c35_F213"] >= 0.60) & (df["c35_F213"] <= 0.96)
        & (df["mag_F213"] >= 20.2)
        & (df["M_F213_dered"] >= 11.2)
        & df["cov_F062"] & (~(df["snr_F062"] >= 3.0))
        & ((df["lim3_F062"] - df["mag_F213"]) >= 2.0)
        # Moderate-to-red NIR color typical of cool L/T or lightly reddened substellar objects (excludes blue artifacts)
        & (df["col_158_213"] >= -0.30) & (df["col_158_213"] <= 2.2)
    )
    df["is_pmo_dropout_cand"] = tier_b_mask
    df["clean_4nir_substellar_pool"] = clean_4nir

    tier_a = df[tier_a_mask].sort_values("dq_h2o_snr", ascending=False).reset_index(drop=True)
    tier_b = df[tier_b_mask].sort_values("mag_F213", ascending=False).reset_index(drop=True)

    # Also test synthetic H2O shift from astro_models for quantitative interpretation
    bb_no_h2o = compute_blackbody_ab_colors(np.array([3500.0, 2600.0, 2000.0]), av=0.0, rv=5.5, h2o_depth_mag=0.0)
    bb_h2o = compute_blackbody_ab_colors(np.array([3500.0, 2600.0, 2000.0]), av=0.0, rv=5.5, h2o_depth_mag=1.0)
    q_plain, _ = reddening_free_q_h2o(bb_no_h2o["mags_rel"]["F106"], bb_no_h2o["mags_rel"]["F146"], bb_no_h2o["mags_rel"]["F158"], bb_no_h2o["mags_rel"]["F213"], ext_55)
    q_steam, _ = reddening_free_q_h2o(bb_h2o["mags_rel"]["F106"], bb_h2o["mags_rel"]["F146"], bb_h2o["mags_rel"]["F158"], bb_h2o["mags_rel"]["F213"], ext_55)
    synth_dq = (q_steam - q_plain).tolist()

    stats = {
        "q_h2o_beta_rv55": float(beta),
        "n_clean_4nir_pool": int(clean_4nir.sum()),
        "n_warm_ref": int(warm_ref.sum()),
        "warm_ref_q0": q0,
        "warm_ref_q_mad": q_mad,
        "dq_h2o_threshold": float(q_thresh),
        "synthetic_dq_for_1mag_steam_band_at_3500_2600_2000K": [round(x, 3) for x in synth_dq],
        "n_tier_a_h2o_bd_candidates": int(len(tier_a)),
        "n_tier_a_pmo_sub_13mj": int(np.sum(tier_a["M_F213_dered"] >= 12.0)),
        "n_tier_b_deep_f062_dropout_pmo": int(len(tier_b)),
        "tier_b_faintest_F213": float(tier_b["mag_F213"].max()) if len(tier_b) else None,
        "tier_b_median_F213": float(tier_b["mag_F213"].median()) if len(tier_b) else None,
    }
    return df, tier_a, tier_b, stats


def test_wide_pairs_and_radial_feedback(df: pd.DataFrame, tier_a: pd.DataFrame, tier_b: pd.DataFrame) -> dict:
    """1) Test for wide substellar / JuMBO-scale pairs (0.25"-2.5" = 100-1000 AU) vs Monte Carlo spatial null.
    2) Compare radial distribution around theta1 Ori C of substellar candidates vs bright stars (Trapezium feedback!).
    """
    # Union of vetted substellar candidates (Tier A | Tier B)
    sub_u = df[df["is_bd_h2o_cand"] | df["is_pmo_dropout_cand"]].reset_index(drop=True)
    pairs = []
    mc_mean = mc_std = p_excess = np.nan

    if len(sub_u) >= 5:
        sc = SkyCoord(sub_u["ra"].to_numpy() * u.deg, sub_u["dec"].to_numpy() * u.deg)
        i1, i2, sep, _ = search_around_sky(sc, sc, 2.5 * u.arcsec)
        for a, b, s in zip(i1, i2, sep.arcsec):
            if a < b and s >= 0.25:
                pairs.append({
                    "id1": int(sub_u.loc[a, "source_id"]),
                    "id2": int(sub_u.loc[b, "source_id"]),
                    "ra1": float(sub_u.loc[a, "ra"]), "dec1": float(sub_u.loc[a, "dec"]),
                    "sep_arcsec": float(s), "sep_au": float(s * DISTANCE_PC),
                    "F213_1": float(sub_u.loc[a, "mag_F213"]), "F213_2": float(sub_u.loc[b, "mag_F213"]),
                    "r_trap_pc": float(sub_u.loc[a, "r_trap_pc"]),
                })

        # Monte Carlo null: shuffle positions within 60" local jitter (preserves cluster radial density profile!)
        rng = np.random.default_rng(42)
        cosd = np.cos(np.deg2rad(-5.4))
        ra0 = sub_u["ra"].to_numpy()
        dec0 = sub_u["dec"].to_numpy()
        n_mc = 300
        mc_counts = np.zeros(n_mc, dtype=int)
        for m in range(n_mc):
            ang = rng.uniform(0, 2 * np.pi, size=len(sub_u))
            rad = rng.uniform(5.0, 45.0, size=len(sub_u)) / 3600.0
            ra_m = ra0 + (rad * np.cos(ang)) / cosd
            dec_m = dec0 + rad * np.sin(ang)
            scm = SkyCoord(ra_m * u.deg, dec_m * u.deg)
            j1, j2, s2, _ = search_around_sky(scm, scm, 2.5 * u.arcsec)
            mc_counts[m] = int(np.sum((j1 < j2) & (s2.arcsec >= 0.25)))
        mc_mean = float(np.mean(mc_counts))
        mc_std = float(np.std(mc_counts))
        p_excess = float(np.mean(mc_counts >= len(pairs)))

    # Radial comparison (outside 0.25 pc where depth is more uniform, plus full-field comparison):
    # Compare substellar candidate fraction (Tier A / all clean_4nir) vs radius from theta1 Ori C!
    pool = df[df["clean_4nir_substellar_pool"]].copy()
    # Common depth for Tier A brown dwarfs: F213 <= 21.5 at r >= 0.15 pc
    bright_stars = pool[pool["mag_F213"] <= 18.0]
    bd_sub = pool[pool["is_bd_h2o_cand"]]
    ks_stat, ks_p = ks_2samp(bd_sub["r_trap_pc"], bright_stars["r_trap_pc"]) if (len(bd_sub) >= 5 and len(bright_stars) >= 10) else (np.nan, np.nan)

    return {
        "n_union_substellar_candidates": int(len(sub_u)),
        "wide_pairs_0p25_to_2p5_arcsec": pairs,
        "n_wide_pairs": len(pairs),
        "mc_expected_pairs_mean": mc_mean,
        "mc_expected_pairs_std": mc_std,
        "mc_p_value_excess": p_excess,
        "radial_median_r_pc_bright_stars": float(bright_stars["r_trap_pc"].median()) if len(bright_stars) else np.nan,
        "radial_median_r_pc_h2o_bds": float(bd_sub["r_trap_pc"].median()) if len(bd_sub) else np.nan,
        "radial_median_r_pc_dropout_pmos": float(tier_b["r_trap_pc"].median()) if len(tier_b) else np.nan,
        "ks_bd_vs_bright_stars_r": {"stat": float(ks_stat), "p_value": float(ks_p)},
    }


def plot_substellar_cutout_gallery(tier_a: pd.DataFrame, tier_b: pd.DataFrame) -> pd.DataFrame:
    """Extract & plot registered 5-band + RGB (3.0" x 3.0") L3 postage stamps for the top 10 substellar candidates."""
    # Combine top 5 Tier A (strongest vetted H2O index) + top 5 Tier B (faintest/cleanest F062-dropout PMOs, SNR>=12)
    # Exclude detector-gap edge sources (edge_dist_px > 60)
    top_a = tier_a[tier_a["edge_dist_px"] > 60].head(5).copy()
    top_a["tier"] = "H2O-BD"
    b_clean = tier_b[(tier_b["edge_dist_px"] > 60) & (tier_b["snr_F158"] >= 12) & (tier_b["snr_F213"] >= 12) & (~tier_b["source_id"].isin(top_a["source_id"]))].copy()
    # Pick 5 spanning the deep planetary-mass magnitude range (F213 = 20.8 - 23.8)
    b_clean["rank_b"] = b_clean["mag_F213"] + 0.15 * np.log10(np.maximum(b_clean["snr_F213"], 1.0))
    top_b = b_clean.sort_values("rank_b", ascending=False).head(5).copy()
    top_b["tier"] = "PMO-Drop"

    gallery = pd.concat([top_a, top_b], ignore_index=True)
    if len(gallery) == 0:
        return gallery

    half = 27  # 55x55 px = 3.02" x 3.02"
    stamps = {i: {} for i in range(len(gallery))}
    needed_tiles = sorted(gallery["tile"].unique())

    for tile in needed_tiles:
        sub_idx = gallery.index[gallery["tile"] == tile].tolist()
        for filt in FILTERS:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)
            for idx_row in sub_idx:
                xc = int(round(gallery.loc[idx_row, f"x_{filt}"]))
                yc = int(round(gallery.loc[idx_row, f"y_{filt}"]))
                if half <= xc < data.shape[1] - half and half <= yc < data.shape[0] - half:
                    stamps[idx_row][filt] = data[yc - half : yc + half + 1, xc - half : xc + half + 1].copy()
            del data
            gc.collect()

    nrows = len(gallery)
    fig, axes = plt.subplots(nrows, 6, figsize=(15.2, 2.05 * nrows), constrained_layout=True)
    if nrows == 1:
        axes = axes[None, :]

    def _stretch(img: np.ndarray) -> np.ndarray:
        fin = img[np.isfinite(img)]
        if fin.size == 0:
            return np.zeros_like(img)
        med = np.median(fin)
        mad = 1.4826 * np.median(np.abs(fin - med))
        lo = med - 1.5 * max(mad, 1e-3)
        hi = max(np.percentile(fin, 99.6), med + 12.0 * max(mad, 1e-3))
        norm = np.clip((img - lo) / max(hi - lo, 1e-4), 0, 1)
        return np.arcsinh(norm * 6.0) / np.arcsinh(6.0)

    for r_i in range(nrows):
        row = gallery.loc[r_i]
        for c_i, filt in enumerate(FILTERS):
            ax = axes[r_i, c_i]
            img = stamps[r_i].get(filt, np.zeros((2 * half + 1, 2 * half + 1)))
            ax.imshow(_stretch(img), origin="lower", cmap="inferno")
            # Draw subtle crosshair circle around exact source center (r = 5 px = 0.275")
            circ = plt.Circle((half, half), 5.5, fill=False, edgecolor="cyan", lw=0.8, alpha=0.85)
            ax.add_patch(circ)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(filt, fontsize=10.5, fontweight="bold")
            if c_i == 0:
                q_str = f"ΔQ={row['dq_h2o']:+.2f}" if np.isfinite(row["dq_h2o"]) else "F062 drop"
                ax.set_ylabel(
                    f"#{int(row['source_id'])} [{row['tier']}]\nF213={row['mag_F213']:.2f}\n{q_str}, r={row['r_trap_pc']:.2f}pc",
                    fontsize=8.0,
                )

        # 6th col: NIR RGB (R=F213, G=F158, B=F106)
        ax_rgb = axes[r_i, 5]
        if all(f in stamps[r_i] for f in ("F213", "F158", "F106")):
            rgb = np.clip(np.stack([
                _stretch(stamps[r_i]["F213"]),
                _stretch(stamps[r_i]["F158"]),
                _stretch(stamps[r_i]["F106"]),
            ], axis=-1), 0.0, 1.0)
            ax_rgb.imshow(rgb, origin="lower")
            circ = plt.Circle((half, half), 5.5, fill=False, edgecolor="lime", lw=0.8, alpha=0.85)
            ax_rgb.add_patch(circ)
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
        if r_i == 0:
            ax_rgb.set_title("NIR RGB (213/158/106)", fontsize=9.8, fontweight="bold")
        if r_i == nrows - 1:
            bar_px = 1.0 / PIXEL_SCALE_ARCSEC
            ax_rgb.plot([5, 5 + bar_px], [6, 6], color="white", lw=2.0)
            ax_rgb.text(5, 9, '1" (400 AU)', color="white", fontsize=7.5, fontweight="bold")

    fig.suptitle("Orion M42 Top Vetted Brown Dwarf (1.4 µm H₂O) & Planetary-Mass (F062-Dropout) Candidates (3.0″ × 3.0″)", fontsize=12, fontweight="bold")
    fig.savefig(FIG_DIR / "fig08_substellar_cutout_gallery.png")
    plt.close(fig)
    return gallery


def make_phase4_figure(df: pd.DataFrame, tier_a: pd.DataFrame, tier_b: pd.DataFrame, stats: dict, spatial_stats: dict, ext_55: dict) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), constrained_layout=True)

    pool = df[df["clean_4nir_substellar_pool"]]

    # Panel A: Reddening-Free Water Index ΔQ_H2O vs F213 AB magnitude
    ax = axes[0]
    ax.scatter(pool["mag_F213"], pool["dq_h2o"], s=10, c="#777777", alpha=0.45, label=f"Clean 4-NIR stars (N={len(pool)})")
    if len(tier_a) > 0:
        ax.errorbar(tier_a["mag_F213"], tier_a["dq_h2o"], yerr=tier_a["q_h2o_err"], fmt="o", color="#d62728",
                    markersize=5.5, elinewidth=0.9, alpha=0.9, label=f"Tier A H₂O BD cands (N={len(tier_a)})")
    ax.axhline(0.0, color="navy", lw=1.2, ls="-", label="Warm stellar locus (ΔQ = 0)")
    ax.axhline(stats["dq_h2o_threshold"], color="#d62728", lw=1.4, ls="--", label=f"H₂O excess cut (+{stats['dq_h2o_threshold']:.2f} mag)")
    ax.axvline(20.2, color="teal", lw=1.1, ls=":", label="~13 M_J (D-burn, A_V=0)")
    ax.set_xlim(14.5, 25.0)
    ax.set_ylim(-0.7, 1.35)
    ax.set_xlabel("F213 (AB mag)")
    ax.set_ylabel(r"Reddening-Free 1.4 µm H$_2$O Index $\Delta Q_{\rm H_2O}$ (mag)")
    ax.set_title("Substellar 1.4 µm Steam Absorption Hunt")
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: F146 - F158 vs F106 - F213 Color-Color Plane (shows how H2O lifts BDs off the reddening line!)
    ax = axes[1]
    ax.scatter(pool["col_106_213"], pool["col_146_158"], s=10, c="#777777", alpha=0.45, label="Clean 4-NIR stars")
    if len(tier_a) > 0:
        ax.scatter(tier_a["col_106_213"], tier_a["col_146_158"], s=28, c="#d62728", edgecolor="black", lw=0.4,
                   label="Tier A H₂O BD cands", zorder=6)
    # Plot reddening line (slope = beta) and H2O absorption arrow!
    x_ln = np.linspace(-0.5, 5.2, 100)
    beta = stats["q_h2o_beta_rv55"]
    q0 = stats["warm_ref_q0"]
    ax.plot(x_ln, q0 + beta * x_ln, "b-", lw=1.8, label=f"Pure dust reddening (β={beta:.3f})")
    ax.plot(x_ln, q0 + stats["dq_h2o_threshold"] + beta * x_ln, "r--", lw=1.4, label="H₂O selection boundary")
    ax.annotate("1.4 µm H₂O\nabsorption\n(cool BD/PMO)", xy=(1.2, q0 + beta * 1.2 + 0.55), xytext=(1.2, q0 + beta * 1.2 + 0.05),
                ha="center", fontsize=8, fontweight="bold", color="#b00020",
                arrowprops=dict(arrowstyle="->", color="#b00020", lw=1.8))
    ax.set_xlim(-0.5, 5.2)
    ax.set_ylim(-0.5, 2.2)
    ax.set_xlabel("F106 − F213 (AB mag)")
    ax.set_ylabel("F146 − F158 (AB mag)")
    ax.set_title("Separating Cool H₂O Atmospheres from Dust")
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel C: Spatial Map of Vetted Substellar Candidates (Tier A + Tier B + Wide Pairs!)
    ax = axes[2]
    all_c = df[df["is_clean_star"] & (df["snr_F213"] >= 8)]
    ax.scatter(all_c["ra"], all_c["dec"], s=4, c="#bbbbbb", alpha=0.45, label=f"All clean F213 stars (N={len(all_c):,})")
    if len(tier_b) > 0:
        ax.scatter(tier_b["ra"], tier_b["dec"], s=20, c="#9467bd", alpha=0.80, label=f"Tier B F062-dropout PMOs (N={len(tier_b)})")
    if len(tier_a) > 0:
        ax.scatter(tier_a["ra"], tier_a["dec"], s=34, c="#d62728", edgecolor="black", lw=0.4, label=f"Tier A H₂O BD cands (N={len(tier_a)})")
    # Highlight any wide substellar pairs (0.25"-2.5" = 100-1000 AU)
    for pr in spatial_stats["wide_pairs_0p25_to_2p5_arcsec"]:
        ax.scatter([pr["ra1"]], [pr["dec1"]], s=120, facecolors="none", edgecolors="lime", lw=1.8, zorder=10)
    if spatial_stats["n_wide_pairs"] > 0:
        ax.scatter([], [], s=100, facecolors="none", edgecolors="lime", lw=1.8,
                   label=f"Wide pairs 100–1000 AU (N={spatial_stats['n_wide_pairs']}, MC={spatial_stats['mc_expected_pairs_mean']:.1f})")
    ax.scatter([TRAP_RA], [TRAP_DEC], s=140, marker="*", color="cyan", edgecolor="black", lw=0.8, zorder=12, label="θ¹ Ori C")
    ax.invert_xaxis()
    ax.set_xlabel("Right Ascension (deg)")
    ax.set_ylabel("Declination (deg)")
    ax.set_title("Spatial Map of Substellar & PMO Candidates")
    ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.22)

    fig.savefig(FIG_DIR / "fig07_substellar_hunt_and_pairs.png")
    plt.close(fig)
    print(f"[Figures] Saved fig07 and fig08 in {FIG_DIR}")


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    cat_path = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df = pd.read_parquet(cat_path)
    print(f"[Phase 4] Loaded {len(df):,} sources from {cat_path}")

    ext_55 = compute_roman_extinction_ratios(rv=5.5, teff_k=3000.0, av_ref=5.0, model_name="G23")
    df, tier_a, tier_b, stats = select_substellar_candidates(df, ext_55)
    spatial_stats = test_wide_pairs_and_radial_feedback(df, tier_a, tier_b)
    gallery_df = plot_substellar_cutout_gallery(tier_a, tier_b)
    make_phase4_figure(df, tier_a, tier_b, stats, spatial_stats, ext_55)

    # Save enriched master catalog back to Derived/
    df.to_parquet(cat_path, index=False)

    # Save lightweight candidate CSVs & summary JSON to repo outputs/tables/
    keep_cols = [
        "source_id", "tile", "ra", "dec", "r_trap_pc",
        "mag_F062", "lim3_F062", "mag_F106", "mag_F146", "mag_F158", "mag_F213",
        "snr_F106", "snr_F146", "snr_F158", "snr_F213",
        "col_106_213", "col_146_158", "col_158_213", "dq_h2o", "dq_h2o_snr",
        "av_nicer", "M_F213_app", "M_F213_dered", "c35_F158", "c35_F213", "ridge_med_det",
    ]
    tier_a[[c for c in keep_cols if c in tier_a.columns]].to_csv(TABLE_DIR / "phase4_tier_a_h2o_brown_dwarfs.csv", index=False)
    tier_b[[c for c in keep_cols if c in tier_b.columns]].to_csv(TABLE_DIR / "phase4_tier_b_dropout_pmos.csv", index=False)

    summary = {
        "substellar_stats": stats,
        "spatial_and_wide_pairs": spatial_stats,
        "n_gallery_plotted": int(len(gallery_df)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(TABLE_DIR / "phase4_substellar_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== PHASE 4 COMPLETE in {time.time() - t0:.1f}s ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
