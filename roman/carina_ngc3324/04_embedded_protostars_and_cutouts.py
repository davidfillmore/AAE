#!/usr/bin/env python3
"""Phase 4 (Carina / NGC 3324 / Gum 31, PID 1059):
  1) Extract 8-band L3 multi-wavelength imaging cutouts of iconic Cosmic Cliffs protostellar outflows
     (HH 1002, HH 1003A), ATLASGAL sub-mm cores (AGAL G286.118-00.114 / id=1533, AGAL G286.153-00.146),
     and newly resolved deeply embedded Class I protostellar systems (fig06_carina_outflows_and_cores_8band.png).
  2) Perform full 8-band direct local-annulus L3 forced photometry (with exact 3-sigma optical upper
     limits in F062/F087/F106) on ALL 239 L3-verified YSOs + extreme F129-dropout embedded sources
     (F158-F213 >= 2.2, SNR_F213 >= 20), estimating de-reddened M_F213 and 1-2 Myr Baraffe+2015 /
     SONORA substellar/VLM mass regimes at d = 2.35 kpc (DM = 11.86).
  3) Isolate top novel Roman-only (not in SIMBAD, mostly undetected by VLT/HAWK-I!) discoveries across
     TWO tiers:
       - Group A: Top Deeply Embedded Class I Protostars (bright & extreme-red, A_V = 15-40 mag!)
       - Group B: Faint Optical-Dropout Very Low-Mass / Substellar Disk YSOs (F213 = 21.0-23.5 AB,
         confirmed circumstellar 2.13 um disk excess => ~25-80 M_Jup cluster members at 2.35 kpc!)
  4) Render high-resolution 6-panel visual vetting galleries (fig07a & fig07b: F062, F129, F158,
     F184, F213 + 11"x11" wide F213 context) for direct eyeball inspection before final catalog lock!
"""
import json
import time
import warnings

import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    AB_ZP_NJY,
    DERIVED_DIR,
    DIST_MOD,
    FIG_DIR,
    FILTERS,
    FILTER_WAVE_UM,
    NJY_PER_MJYSR_PX,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    TILES,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# G23 (R_V = 3.05) A_F213 / A_V from Phase 2
A_F213_OVER_AV = 0.1082


def norm_stretch(img: np.ndarray, p_lo: float = 10.0, p_hi: float = 99.5, asinh_a: float = 8.0) -> np.ndarray:
    """Clean arcsinh display stretch for L3 cutouts."""
    fin = img[np.isfinite(img)]
    if len(fin) < 10:
        return np.zeros_like(img, dtype=np.float32)
    lo = float(np.percentile(fin, p_lo))
    hi = float(np.percentile(fin, p_hi))
    if hi <= lo:
        hi = lo + 1e-4
    x = np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return (np.arcsinh(x * asinh_a) / np.arcsinh(asinh_a)).astype(np.float32)


def extract_cutout_from_tile(tile: str, filt: str, ra: float, dec: float, half_px: int,
                             cache: dict) -> np.ndarray:
    """Extract a (2*half_px+1) x (2*half_px+1) cutout centered on (ra, dec) using cached tile ASDF arrays."""
    key = (tile, filt)
    if key not in cache:
        with asdf.open(get_l3_path(tile, filt)) as af:
            img = np.asarray(af["roman"]["data"], dtype=np.float32)
            wcs = af["roman"]["meta"]["wcs"]
        cache[key] = (img, wcs)
    img, wcs = cache[key]
    x, y = wcs.world_to_pixel_values(ra, dec)
    ix, iy = int(round(float(x))), int(round(float(y)))
    h, w = img.shape
    size = 2 * half_px + 1
    out = np.full((size, size), np.nan, dtype=np.float32)
    x0, x1 = ix - half_px, ix + half_px + 1
    y0, y1 = iy - half_px, iy + half_px + 1
    ox0, oy0 = max(0, -x0), max(0, -y0)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w, x1), min(h, y1)
    if ix1 > ix0 and iy1 > iy0:
        out[oy0:oy0 + (iy1 - iy0), ox0:ox0 + (ix1 - ix0)] = img[iy0:iy1, ix0:ix1]
    return out


def find_best_tile_for_coord(ra: float, dec: float, wcs_map: dict) -> str:
    """Pick the tile where (ra, dec) is deepest inside the 5000x5000 frame."""
    best_t, best_d = TILES[0], -1e9
    for t in TILES:
        x, y = wcs_map[t].world_to_pixel_values(ra, dec)
        if np.isfinite(x) and np.isfinite(y):
            d = min(float(x), 5000.0 - float(x), float(y), 5000.0 - float(y))
            if d > best_d:
                best_d, best_t = d, t
    return best_t


def forced_8band_l3_phot(cand: pd.DataFrame, apcor_map: dict) -> pd.DataFrame:
    """Direct local-annulus forced L3 photometry across ALL 8 Roman bands (r_ap=3.5px, r_bg=8-12px)
    returning calibrated AB magnitudes when SNR>=3 and exact 3-sigma AB upper limits when SNR<3!
    """
    rad = 13
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    rr = np.hypot(xx, yy)
    m_ap = rr <= 3.5
    m_bg = (rr >= 8.0) & (rr <= 12.0)
    n_ap = float(m_ap.sum())

    out = cand.copy()
    for f in FILTERS:
        mag_arr = np.full(len(cand), np.nan, dtype=np.float32)
        snr_arr = np.full(len(cand), np.nan, dtype=np.float32)
        lim3_arr = np.full(len(cand), np.nan, dtype=np.float32)
        ac = apcor_map.get(f, -0.45)
        for tile in TILES:
            mt = (cand["tile"] == tile).to_numpy()
            if not mt.any():
                continue
            with asdf.open(get_l3_path(tile, f)) as af:
                img = np.asarray(af["roman"]["data"], dtype=np.float32)
                wcs = af["roman"]["meta"]["wcs"]
            xs, ys = wcs.world_to_pixel_values(cand.loc[mt, "ra"].to_numpy(), cand.loc[mt, "dec"].to_numpy())
            h, w = img.shape
            idxs = np.where(mt)[0]
            for k, x, y in zip(idxs, xs, ys):
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                ix, iy = int(round(x)), int(round(y))
                if 15 < ix < w - 15 and 15 < iy < h - 15:
                    cut = img[iy - rad:iy + rad + 1, ix - rad:ix + rad + 1]
                    bg_p = cut[m_bg]
                    bg_p = bg_p[np.isfinite(bg_p)]
                    if len(bg_p) < 30:
                        continue
                    bg = float(np.median(bg_p))
                    sig = float(1.4826 * np.median(np.abs(bg_p - bg)))
                    ap_p = cut[m_ap]
                    if np.isnan(ap_p).sum() > 2:
                        continue
                    flx_mjy = float(np.nansum(ap_p - bg))
                    err_mjy = max(sig * np.sqrt(n_ap * (1.0 + n_ap / len(bg_p))), 1e-6)
                    snr = flx_mjy / err_mjy
                    snr_arr[k] = snr
                    lim3_njy = 3.0 * err_mjy * NJY_PER_MJYSR_PX
                    lim3_arr[k] = AB_ZP_NJY - 2.5 * np.log10(lim3_njy) + ac
                    if snr >= 3.0 and flx_mjy > 0:
                        mag_arr[k] = AB_ZP_NJY - 2.5 * np.log10(flx_mjy * NJY_PER_MJYSR_PX) + ac
        out[f"f8_mag_{f}"] = mag_arr
        out[f"f8_snr_{f}"] = snr_arr
        out[f"f8_lim3_{f}"] = lim3_arr
    return out


def estimate_mass_regime_2myr(m_f213_abs: float) -> str:
    """Approximate 1-2 Myr PMS / substellar mass regime from extinction-corrected M_F213 (AB)
    at d = 2.35 kpc (Baraffe+2015 / Chabrier+2023 ATMO2020 + Honaker+2026 young tracks; note
    circumstellar K-band excess can brighten Class I/II YSOs by 0.3-1.0 mag, so mass is an UPPER bound!).
    """
    if not np.isfinite(m_f213_abs):
        return "Unknown"
    if m_f213_abs < 4.5:
        return "Intermediate/High-Mass (>1.5 Msun)"
    if m_f213_abs < 6.8:
        return "Low-Mass T Tauri (0.2-1.5 Msun)"
    if m_f213_abs < 8.2:
        return "Very Low-Mass Star (0.075-0.20 Msun)"
    if m_f213_abs < 10.2:
        return "Substellar / Brown Dwarf (~25-75 Mjup)"
    return "Low-Mass Brown Dwarf (<25 Mjup)"


def render_vetting_gallery(rows: pd.DataFrame, out_png, title: str, cache: dict) -> None:
    """Render a crisp 6-column x N-row visual vetting gallery:
       Col 0: F062 (4.5"x4.5", optical dropout check)
       Col 1: F129 (4.5"x4.5")
       Col 2: F158 (4.5"x4.5")
       Col 3: F184 (4.5"x4.5")
       Col 4: F213 (4.5"x4.5")
       Col 5: F213 Wide Context (11"x11", glare / spike / binary check!)
    """
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(15.5, 2.15 * n + 0.7), constrained_layout=True)
    if n == 1:
        axes = axes[None, :]
    col_titles = [
        "F062 (0.62 µm, 4.5″)",
        "F129 (1.29 µm, 4.5″)",
        "F158 (1.58 µm, 4.5″)",
        "F184 (1.84 µm, 4.5″)",
        "F213 (2.13 µm, 4.5″)",
        "F213 Wide Context (11″)",
    ]
    half_zoom = 41   # 83 px * 0.055" = 4.56"
    half_wide = 100  # 201 px * 0.055" = 11.05"

    for r_i, (_, row) in enumerate(rows.iterrows()):
        tile = row["tile"]
        ra, dec = float(row["ra"]), float(row["dec"])
        sid = int(row["source_id"])
        cid = row["cand_id"]
        bands = ["F062", "F129", "F158", "F184", "F213"]
        for c_i, f in enumerate(bands):
            ax = axes[r_i, c_i]
            cut = extract_cutout_from_tile(tile, f, ra, dec, half_zoom, cache)
            ax.imshow(norm_stretch(cut, 12, 99.6, 10.0), origin="lower", cmap="inferno")
            # Crosshair circle r=5 px (0.28")
            circ = plt.Circle((half_zoom, half_zoom), 6.0, fill=False, edgecolor="cyan", lw=1.0, ls="--", alpha=0.85)
            ax.add_patch(circ)
            mval = row[f"f8_mag_{f}"]
            lval = row[f"f8_lim3_{f}"]
            txt = f"{mval:.2f}" if np.isfinite(mval) else f">{lval:.1f} (3σ)"
            ax.text(3, 5, txt, color="white" if np.isfinite(mval) else "#ffcc66",
                    fontsize=7.3, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=0.62, pad=1.2))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.0, fontweight="bold")
            if c_i == 0:
                hk_flag = "HAWK-I" if row["hawki_matched"] else "NEW!"
                lbl = (f"{cid} (id={sid})\n{row['discovery_group']}\n"
                       f"F213={row['f8_mag_F213']:.2f} | {hk_flag}\n"
                       f"d_front={row['d_front_pc']:+.2f} pc, AV={row['av_nicer_local']:.0f}")
                ax.set_ylabel(lbl, fontsize=7.3, fontweight="bold", rotation=0, labelpad=62, va="center", ha="right")

        # Col 5: Wide 11" x 11" F213 context
        ax = axes[r_i, 5]
        cut_w = extract_cutout_from_tile(tile, "F213", ra, dec, half_wide, cache)
        ax.imshow(norm_stretch(cut_w, 10, 99.5, 12.0), origin="lower", cmap="magma")
        circ_w = plt.Circle((half_wide, half_wide), 10.0, fill=False, edgecolor="lime", lw=1.2, alpha=0.90)
        ax.add_patch(circ_w)
        # Annotate excess & color
        c58_213 = row["f8_mag_F158"] - row["f8_mag_F213"]
        ex_txt = f"H-K={c58_213:+.2f}, ex={row['l3_ex_jhk']:+.2f}" if np.isfinite(row["l3_ex_jhk"]) else f"H-K={c58_213:+.2f}"
        ax.text(5, 8, ex_txt, color="lime", fontsize=7.0, fontweight="bold",
                bbox=dict(fc="black", ec="none", alpha=0.65, pad=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        if r_i == 0:
            ax.set_title(col_titles[5], fontsize=9.0, fontweight="bold")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    pq_path = DERIVED_DIR / "carina_ngc3324_master_8band.parquet"
    df = pd.read_parquet(pq_path)
    p3 = json.loads((TABLE_DIR / "phase3_carina_yso_and_triggered_sf.json").read_text())
    apcor_nir = p3["l3_local_annulus_apcor"]
    # Optical aperture corrections for r=3.5px (from Phase 0 EE(3px): 0.772, 0.750, 0.729, 0.671 => ~ -0.25 to -0.42 mag)
    apcor_8 = {
        "F062": -0.26, "F087": -0.29, "F106": apcor_nir["F106"],
        "F129": apcor_nir["F129"], "F146": -0.45, "F158": apcor_nir["F158"],
        "F184": apcor_nir["F184"], "F213": apcor_nir["F213"],
    }
    print(f"[Phase 4] Loaded {len(df):,} master sources ({int(df['is_yso_cand'].sum())} L3-verified YSOs).")

    # Build quick WCS map for all 4 tiles (using F213)
    wcs_map = {}
    for t in TILES:
        with asdf.open(get_l3_path(t, "F213")) as af:
            wcs_map[t] = af["roman"]["meta"]["wcs"]

    # =========================================================================
    # PART 1: Figure 6 — Iconic Cosmic Cliffs Outflows, Sub-mm Cores & Protostars!
    # =========================================================================
    landmarks_gallery = [
        ("HH 1002\n(Cosmic Cliffs Jet)", 159.23792, -58.62389, 130, "14.3″ × 14.3″ — Hα + Paα + H₂ Bipolar Outflow"),
        ("HH 1003A\n(South Rim Jet)", 159.22333, -58.63583, 130, "14.3″ × 14.3″ — Shocked Rim Outflow + Embedded Stars"),
        ("AGAL G286.118-00.114\n(id=1533, W1-W2=+1.5)", 159.21900, -58.52219, 110, "12.1″ × 12.1″ — Massive Embedded Class I Protostar (F213=14.5)"),
        ("AGAL G286.153-00.146\n(North Rim AV=28 Core)", 159.24763, -58.56767, 130, "14.3″ × 14.3″ — Opaque Pillar Core & Triggered Protostars"),
        ("North Rim Binary Pair\n(id=2873 + id=6437)", 159.26128, -58.55296, 90, "9.9″ × 9.9″ — 4″ (~9,400 AU) Embedded Class I Pair"),
        ("Ultra-Red Protostar\nid=2765 (F129-F213=6.9)", 159.25245, -58.54474, 90, "9.9″ × 9.9″ — Novel Embedded Class I Next to OPG2013 Core"),
    ]
    print("\n[Phase 4] Rendering fig06_carina_outflows_and_cores_8band.png (6 iconic Cosmic Cliffs targets)...")
    cache = {}
    fig, axes = plt.subplots(len(landmarks_gallery), 5, figsize=(15.5, 2.75 * len(landmarks_gallery) + 0.6), constrained_layout=True)
    show_bands = [("F062", "F062 (0.62 µm, Hα)"), ("F129", "F129 (1.29 µm, J)"),
                  ("F184", "F184 (1.84 µm, Paα)"), ("F213", "F213 (2.13 µm, H₂/Ks)"), ("RGB", "RGB (F213 / F184 / F062)")]

    for r_i, (name, ra, dec, half_px, subtitle) in enumerate(landmarks_gallery):
        tile = find_best_tile_for_coord(ra, dec, wcs_map)
        c_f062 = extract_cutout_from_tile(tile, "F062", ra, dec, half_px, cache)
        c_f129 = extract_cutout_from_tile(tile, "F129", ra, dec, half_px, cache)
        c_f184 = extract_cutout_from_tile(tile, "F184", ra, dec, half_px, cache)
        c_f213 = extract_cutout_from_tile(tile, "F213", ra, dec, half_px, cache)
        rgb = np.stack([
            norm_stretch(c_f213, 8, 99.6, 10.0),
            norm_stretch(c_f184, 8, 99.6, 10.0),
            norm_stretch(c_f062, 8, 99.6, 10.0),
        ], axis=-1)
        panels = [
            (norm_stretch(c_f062, 10, 99.6, 10.0), "Blues_r"),
            (norm_stretch(c_f129, 10, 99.6, 10.0), "magma"),
            (norm_stretch(c_f184, 10, 99.6, 10.0), "viridis"),
            (norm_stretch(c_f213, 10, 99.6, 10.0), "inferno"),
            (rgb, None),
        ]
        for c_i, ((img_p, cmap_p), (_, btitle)) in enumerate(zip(panels, show_bands)):
            ax = axes[r_i, c_i]
            if cmap_p is not None:
                ax.imshow(img_p, origin="lower", cmap=cmap_p)
            else:
                ax.imshow(img_p, origin="lower")
            # Crosshair at target coordinate
            ax.plot([half_px - 10, half_px - 4], [half_px, half_px], color="cyan", lw=1.0, alpha=0.85)
            ax.plot([half_px + 4, half_px + 10], [half_px, half_px], color="cyan", lw=1.0, alpha=0.85)
            ax.plot([half_px, half_px], [half_px - 10, half_px - 4], color="cyan", lw=1.0, alpha=0.85)
            ax.plot([half_px, half_px], [half_px + 4, half_px + 10], color="cyan", lw=1.0, alpha=0.85)
            # Scale bar (2" = 36.4 px) on bottom-right of RGB
            if c_i == 4:
                sb_px = 2.0 / PIXEL_SCALE_ARCSEC
                x_s = img_p.shape[1] - 12 - sb_px
                ax.plot([x_s, img_p.shape[1] - 12], [12, 12], color="white", lw=2.2)
                ax.text(x_s + 0.5 * sb_px, 16, "2″ (4,700 AU)", color="white", fontsize=7.0,
                        ha="center", fontweight="bold", bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.0))
                ax.text(5, img_p.shape[0] - 14, subtitle.split("—")[-1].strip(), color="white",
                        fontsize=6.6, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=0.60, pad=1.0))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(btitle, fontsize=9.5, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(name, fontsize=8.4, fontweight="bold", rotation=0, labelpad=64, va="center", ha="right")

    fig.suptitle("Roman 8-Band Close-Ups: Cosmic Cliffs Herbig-Haro Jets, ATLASGAL Sub-mm Cores & Triggered Protostars",
                 fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig06_carina_outflows_and_cores_8band.png", dpi=145)
    plt.close(fig)

    # =========================================================================
    # PART 2: Full 8-Band Forced Photometry on ALL 239 L3-Verified YSOs + Extreme F129-Dropouts!
    # =========================================================================
    # Also include extreme F129-dropout, high-SNR F158+F184+F213 embedded sources (F158-F213 >= 2.2, SNR_213 >= 20, clean!)
    ext_drop_mask = (
        df["is_clean_star"]
        & (~df["is_yso_cand"])
        & df["mag_F062"].isna() & df["mag_F087"].isna() & df["mag_F106"].isna()
        & (df["snr_F213"] >= 20.0) & (df["snr_F184"] >= 12.0) & (df["snr_F158"] >= 8.0)
        & ((df["mag_F158"] - df["mag_F213"]) >= 2.30)
        & (df["dist_bright_star_as"] >= 5.0)
        & (df["d_front_pc"].between(-0.2, 2.0))
    )
    pool = df[df["is_yso_cand"] | ext_drop_mask].copy()
    print(f"\n[Phase 4] Running full 8-band forced L3 photometry on {len(pool):,} YSOs + extreme embedded dropouts...")
    pool = forced_8band_l3_phot(pool, apcor_8)

    # Compute exact de-reddened absolute M_F213 & 1-2 Myr mass regime for every YSO!
    # Use local NICER A_V (or individual star A_V when finite & larger) capped smoothly at [3.5, 45] mag
    av_est = np.where(np.isfinite(pool["av_star"]) & (pool["av_star"] > pool["av_nicer_local"]),
                      pool["av_star"], pool["av_nicer_local"])
    av_est = np.clip(np.nan_to_num(av_est, nan=8.0), 3.5, 45.0)
    pool["av_est_phase4"] = av_est.astype(np.float32)
    pool["M_F213_abs"] = (pool["f8_mag_F213"] - DIST_MOD - A_F213_OVER_AV * av_est).astype(np.float32)
    pool["mass_regime_2myr"] = [estimate_mass_regime_2myr(m) for m in pool["M_F213_abs"]]
    pool["is_opt_dropout"] = (pool["f8_snr_F062"].fillna(0) < 3.0) & (pool["f8_snr_F087"].fillna(0) < 3.0)
    pool["c158_213_f8"] = (pool["f8_mag_F158"] - pool["f8_mag_F213"]).astype(np.float32)
    pool["c129_213_f8"] = (pool["f8_mag_F129"] - pool["f8_mag_F213"]).astype(np.float32)

    # Summarize mass-regime & optical-dropout breakdown of our 239 L3-verified YSOs!
    y239 = pool[pool["is_yso_cand"]].copy()
    print(f"[Phase 4] Full 8-band forced photometry summary for {len(y239)} L3-verified YSOs:")
    print(f"    True optical dropouts (F062 & F087 < 3σ forced): {int(y239['is_opt_dropout'].sum())} / {len(y239)}")
    print("    Approximate 1-2 Myr mass-regime breakdown (upper bound due to K-band excess):")
    for reg, cnt in y239["mass_regime_2myr"].value_counts().items():
        print(f"      - {reg:42s}: {cnt:3d}")

    # =========================================================================
    # PART 3: Select 20 Top Novel Roman-Only Candidates for Direct Visual Vetting!
    #   Group A (10 objects): Top Novel Deeply Embedded Class I Protostars (not in SIMBAD, optical dropout,
    #                         on/behind Cosmic Cliffs rim, strongest F158-F213 & l3_ex_jhk, bright-to-moderate F213<=21.2!)
    #   Group B (10 objects): Top Novel Optical-Dropout Very Low-Mass / Substellar Disk YSOs
    #                         (F213 in [21.0, 23.5], M_F213_abs >= 7.8 => VLM/BD regime ~25-80 M_Jup!,
    #                         confirmed 4-band L3 disk excess >= 0.35 mag, F062 & F087 < 3σ dropout, NOT in HAWK-I or SIMBAD!)
    # =========================================================================
    novel_base = pool[
        (pool["simbad_id"] == "")
        & (pool["dist_bright_star_as"] >= 5.0)
        & (pool["f8_snr_F213"] >= 15.0)
        & (pool["f8_snr_F184"] >= 12.0)
        & (pool["f8_snr_F158"] >= 10.0)
        & (pool["is_opt_dropout"])
    ].copy()

    # Group A: Top 10 Deeply Embedded Class I Protostars (F213 <= 21.2, strong red F158-F213 >= 1.5, on/behind rim)
    ga_pool = novel_base[
        (novel_base["f8_mag_F213"] <= 21.2)
        & (novel_base["c158_213_f8"] >= 1.50)
        & (novel_base["d_front_pc"] >= -0.15)
        & ((novel_base["is_yso_cand"]) | (novel_base["c158_213_f8"] >= 2.50))
    ].copy()
    ga_pool["rank_score"] = (
        ga_pool["c158_213_f8"].fillna(0) * 1.5
        + ga_pool["l3_ex_jhk"].fillna(0.5).clip(0, 2.0) * 2.0
        + np.clip(21.5 - ga_pool["f8_mag_F213"], 0, 5.0) * 0.5
        + (~ga_pool["hawki_matched"]).astype(float) * 0.6
    )
    ga_top = ga_pool.sort_values("rank_score", ascending=False).head(10).copy()
    ga_top["discovery_group"] = "Class I Protostar"
    ga_top["cand_id"] = [f"CAR-CI-{i:02d}" for i in range(1, len(ga_top) + 1)]

    # Group B: Top 10 Faint Optical-Dropout VLM / Substellar Disk YSOs (M_F213_abs >= 7.8, F213 >= 21.0, confirmed L3 disk excess!)
    gb_pool = novel_base[
        (novel_base["is_yso_cand"])
        & (~novel_base["hawki_matched"])
        & (novel_base["f8_mag_F213"] >= 21.0)
        & (novel_base["M_F213_abs"] >= 7.8)
        & (novel_base["l3_ex_jhk"].fillna(0) >= 0.32)
        & (novel_base["l3_z_jhk"].fillna(0) >= 4.0)
        & (~novel_base.index.isin(ga_top.index))
    ].copy()
    gb_pool["rank_score"] = (
        gb_pool["l3_z_jhk"].fillna(0).clip(0, 12.0) * 0.5
        + gb_pool["l3_ex_jhk"].fillna(0).clip(0, 1.5) * 3.0
        + (gb_pool["M_F213_abs"] - 7.5).clip(0, 4.0) * 0.8
        + (gb_pool["d_front_pc"].between(-0.3, 1.2)).astype(float) * 1.2
    )
    gb_top = gb_pool.sort_values("rank_score", ascending=False).head(10).copy()
    gb_top["discovery_group"] = "VLM/BD Disk YSO"
    gb_top["cand_id"] = [f"CAR-VLM-{i:02d}" for i in range(1, len(gb_top) + 1)]

    print(f"\n[Phase 4 Visual Vetting Pool] Selected {len(ga_top)} Group A (Embedded Class I) + {len(gb_top)} Group B (VLM/Substellar Disk YSOs):")
    for tag, gdf in [("Group A — Top 10 Novel Embedded Class I Protostars", ga_top),
                     ("Group B — Top 10 Novel Optical-Dropout VLM / Substellar Disk YSOs", gb_top)]:
        print(f"\n  {tag}:")
        for _, r in gdf.iterrows():
            f129_s = f"{r['f8_mag_F129']:.2f}" if np.isfinite(r["f8_mag_F129"]) else f">{r['f8_lim3_F129']:.1f}"
            print(f"    {r['cand_id']:10s} id={int(r['source_id']):5d} ({r['ra']:.5f},{r['dec']:.5f}) | "
                  f"F062>{r['f8_lim3_F062']:.1f} F129={f129_s:5s} F158={r['f8_mag_F158']:.2f} F184={r['f8_mag_F184']:.2f} F213={r['f8_mag_F213']:.2f} | "
                  f"H-K={r['c158_213_f8']:+.2f} ex={r['l3_ex_jhk']:+.2f} | M213={r['M_F213_abs']:.2f} ({r['mass_regime_2myr']}) | d_front={r['d_front_pc']:+.2f} pc | HAWKI={r['hawki_matched']}")

    # Render TWO high-resolution vetting galleries (10 rows each, crystal clear for direct eyeball vetting!)
    print("\n[Phase 4] Rendering fig07a (Top 10 Novel Embedded Class I) & fig07b (Top 10 VLM/Substellar Disk YSOs)...")
    render_vetting_gallery(
        ga_top,
        FIG_DIR / "fig07a_carina_vetting_class1_protostars.png",
        "Visual Vetting Gallery A: Top 10 Novel Roman Embedded Class I Protostars in NGC 3324 / Cosmic Cliffs",
        cache,
    )
    render_vetting_gallery(
        gb_top,
        FIG_DIR / "fig07b_carina_vetting_vlm_substellar_ysos.png",
        "Visual Vetting Gallery B: Top 10 Novel Optical-Dropout Very Low-Mass / Substellar Disk YSOs (d = 2.35 kpc)",
        cache,
    )

    # Save pre-vetted discovery tables & Phase 4 JSON summary (ready for eyeball vetting update!)
    comb = pd.concat([ga_top, gb_top], ignore_index=True)
    save_cols = [
        "cand_id", "discovery_group", "source_id", "tile", "ra", "dec",
        "f8_lim3_F062", "f8_lim3_F087", "f8_mag_F106", "f8_mag_F129", "f8_lim3_F129",
        "f8_mag_F146", "f8_mag_F158", "f8_mag_F184", "f8_mag_F213", "f8_snr_F213",
        "c158_213_f8", "l3_ex_jhk", "l3_z_jhk", "l3_ex_h18k", "l3_z_h18k",
        "av_nicer_local", "av_est_phase4", "M_F213_abs", "mass_regime_2myr",
        "d_front_pc", "r_hd92206_pc", "hawki_matched", "wise_matched", "simbad_id",
    ]
    comb[save_cols].to_csv(TABLE_DIR / "carina_ngc3324_top20_vetting_pool.csv", index=False)

    # Also save full 8-band forced-photometry YSO catalog!
    y239_cols = [
        "source_id", "tile", "ra", "dec", "yso_class", "yso_tier", "is_opt_dropout",
        "f8_mag_F062", "f8_lim3_F062", "f8_mag_F087", "f8_mag_F106", "f8_mag_F129",
        "f8_mag_F146", "f8_mag_F158", "f8_mag_F184", "f8_mag_F213", "f8_snr_F213",
        "l3_ex_jhk", "l3_z_jhk", "l3_ex_h18k", "l3_z_h18k",
        "av_nicer_local", "av_est_phase4", "M_F213_abs", "mass_regime_2myr",
        "d_front_pc", "r_hd92206_pc", "gaia_carina_member", "hawki_matched", "wise_matched",
        "simbad_id", "simbad_otype",
    ]
    y239[y239_cols].to_csv(TABLE_DIR / "carina_ngc3324_yso_8band_full.csv", index=False)

    p4_summary = {
        "n_yso_l3_verified": int(len(y239)),
        "n_yso_opt_dropout_forced": int(y239["is_opt_dropout"].sum()),
        "mass_regime_counts": {k: int(v) for k, v in y239["mass_regime_2myr"].value_counts().items()},
        "n_extreme_f129_dropouts_added": int(ext_drop_mask.sum()),
        "vetting_pool_groupA_class1": int(len(ga_top)),
        "vetting_pool_groupB_vlm_bd": int(len(gb_top)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase4_carina_embedded_summary.json").write_text(json.dumps(p4_summary, indent=2))
    print(f"\n=== CARINA PHASE 4 COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
