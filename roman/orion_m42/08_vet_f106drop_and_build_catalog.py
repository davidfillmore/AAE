#!/usr/bin/env python3
"""Phase 8:
  1) Visual & Quantitative Cutout Vetting of ALL 30 Brand-New Roman-Only
     F106-Dropout Red PMO Candidates (F158 + F213 detected; F062 & F106 dropouts).
     Generates 3 high-res 10-row x 7-col galleries:
       fig13a_f106drop_red_pmo_vet_01_10.png
       fig13b_f106drop_red_pmo_vet_11_20.png
       fig13c_f106drop_red_pmo_vet_21_30.png
  2) Computes uniform L3 PSF/morphology metrics (FWHM, ellipticity, F062/F106 peak SNR,
     F158-F213 centroid offset, core weight ratio, wide NaN fraction, nearest bright neighbor)
     for ALL 107 brand-new Roman-only substellar candidates.
  3) Builds the unified, ranked Master Catalog of all 107 brand-new Roman-only Orion M42
     substellar candidates:
       outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv
       outputs/tables/phase8_catalog_summary.json
       NEW_SUBSTELLAR_CATALOG.md
"""
import gc
import json
import os
import time
import warnings
from pathlib import Path

import asdf
import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from config import (
    DERIVED_DIR,
    FIG_DIR,
    FILTERS,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE_DIR = Path(__file__).resolve().parent


def measure_stamp_morphology(cut: np.ndarray, r_aper: float = 5.0) -> dict:
    h = cut.shape[0] // 2
    yy, xx = np.mgrid[0 : cut.shape[0], 0 : cut.shape[1]]
    rr = np.hypot(xx - h, yy - h)
    ann = cut[(rr >= 14.0) & (rr <= 24.0)]
    ann = ann[np.isfinite(ann)]
    if len(ann) < 20:
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": np.nan}
    bkg = float(np.median(ann))
    mad = max(float(1.4826 * np.median(np.abs(ann - bkg))), 1e-4)

    cbox = cut[h - 3 : h + 4, h - 3 : h + 4]
    if not np.any(np.isfinite(cbox)):
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": np.nan}
    peak_snr = float((np.nanmax(cbox) - bkg) / mad)

    m = (rr <= r_aper) & np.isfinite(cut)
    w = np.clip(cut[m] - bkg, 0.0, None)
    wsum = float(np.sum(w))
    if wsum <= 0:
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": peak_snr}
    xm = float(np.sum(w * xx[m]) / wsum)
    ym = float(np.sum(w * yy[m]) / wsum)
    dx, dy = xm - h, ym - h

    rr_c = np.hypot(xx - xm, yy - ym)
    mc = (rr_c <= r_aper) & np.isfinite(cut)
    wc = np.clip(cut[mc] - bkg, 0.0, None)
    wcsum = float(np.sum(wc))
    if wcsum <= 0:
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": dx, "dy_px": dy, "peak_snr": peak_snr}
    xrel = xx[mc] - xm
    yrel = yy[mc] - ym
    mxx = float(np.sum(wc * xrel * xrel) / wcsum)
    myy = float(np.sum(wc * yrel * yrel) / wcsum)
    mxy = float(np.sum(wc * xrel * yrel) / wcsum)
    tr = mxx + myy
    det_term = np.sqrt(max(0.0, (mxx - myy) ** 2 + 4.0 * mxy * mxy))
    lam1 = max(0.5 * (tr + det_term), 1e-6)
    lam2 = max(0.5 * (tr - det_term), 1e-6)
    ellip = float(1.0 - np.sqrt(lam2) / np.sqrt(lam1))
    fwhm_as = float(2.355 * np.sqrt(0.5 * tr) * PIXEL_SCALE_ARCSEC)
    return {"fwhm_as": fwhm_as, "ellip": ellip, "dx_px": dx, "dy_px": dy, "peak_snr": peak_snr}


def _stretch(img: np.ndarray, p_hi: float = 99.6, gain: float = 6.0) -> np.ndarray:
    fin = img[np.isfinite(img)]
    if fin.size == 0:
        return np.zeros_like(img, dtype=float)
    med = np.median(fin)
    mad = 1.4826 * np.median(np.abs(fin - med))
    lo = med - 1.5 * max(mad, 1e-3)
    hi = max(np.percentile(fin, p_hi), med + 10.0 * max(mad, 1e-3))
    norm = np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    return np.arcsinh(norm * gain) / np.arcsinh(gain)


def save_dropout_gallery(
    sub_df: pd.DataFrame,
    stamps: dict,
    wide_stamps: dict,
    out_path: Path,
    title_str: str,
    rank_start: int,
    half: int = 30,
    wide_half: int = 100,
) -> None:
    nrows = len(sub_df)
    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 160})
    fig, axes = plt.subplots(nrows, 7, figsize=(16.5, 2.05 * nrows + 0.65), constrained_layout=True)
    if nrows == 1:
        axes = axes[None, :]

    col_titles = [
        "F062 (3.3″)\n[Optical Dropout]",
        "F106 (3.3″)\n[Y-Band Dropout]",
        "F146 (3.3″)\n[Wide 1.46 µm]",
        "F158 (3.3″)\n[1.58 µm H]",
        "F213 (3.3″)\n[2.13 µm K]",
        "NIR RGB (3.3″)\n[213 / 158 / 146]",
        "Wide F213 (11.0″)\n[Context / Artifacts]",
    ]

    for r_i, (_, row) in enumerate(sub_df.iterrows()):
        sid = int(row["source_id"])
        rk = rank_start + r_i
        for c_i, filt in enumerate(FILTERS):
            ax = axes[r_i, c_i]
            img = stamps[sid].get(filt)
            if img is None:
                img = np.full((2 * half + 1, 2 * half + 1), np.nan)
            ax.imshow(_stretch(img), origin="lower", cmap="inferno")
            if np.any(~np.isfinite(img)):
                ax.contour(~np.isfinite(img), levels=[0.5], colors=["#00e5ff"], linewidths=0.5, alpha=0.6)
            ax.add_patch(plt.Circle((half, half), 6.0, fill=False, edgecolor="cyan", lw=0.85, alpha=0.9))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.2, fontweight="bold")
            if c_i == 0:
                jw_tag = "In-JWST" if bool(row["in_jwst_footprint"]) else "Out-JWST"
                gcol = {"A_Clean_PSF": "#0b6623", "B_Marginal": "#b36b00", "C_Check_Artifact": "#b00020"}.get(row["auto_grade"], "black")
                ax.set_ylabel(
                    f"#{rk:02d}  ID {sid} [{row['auto_grade'][0]}]\n"
                    f"F213={row['mag_F213']:.2f} (SNR {row['snr_F213']:.0f})\n"
                    f"158−213={row['col_158_213_obs']:+.2f} | {jw_tag}\n"
                    f"FW={row['fwhm_F213_as']:.2f}″ e={row['ellip_F213']:.2f}",
                    fontsize=7.3,
                    color=gcol,
                    fontweight="bold" if row["auto_grade"] == "A_Clean_PSF" else "normal",
                )

        # Col 5: NIR RGB (F213 / F158 / F146) — highlights ultra-red F106-dropouts!
        ax_rgb = axes[r_i, 5]
        if all(f in stamps[sid] for f in ("F213", "F158", "F146")):
            rgb = np.clip(
                np.stack([
                    _stretch(stamps[sid]["F213"]),
                    _stretch(stamps[sid]["F158"]),
                    _stretch(stamps[sid]["F146"]),
                ], axis=-1),
                0.0, 1.0,
            )
            ax_rgb.imshow(rgb, origin="lower")
            ax_rgb.add_patch(plt.Circle((half, half), 6.0, fill=False, edgecolor="lime", lw=0.9))
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
        if r_i == 0:
            ax_rgb.set_title(col_titles[5], fontsize=9.2, fontweight="bold")

        # Col 6: Wide F213 Context (11.0" x 11.0")
        ax_w = axes[r_i, 6]
        wimg = wide_stamps.get(sid)
        if wimg is not None:
            ax_w.imshow(_stretch(wimg, p_hi=99.8, gain=10.0), origin="lower", cmap="magma")
            ax_w.add_patch(plt.Rectangle((wide_half - half, wide_half - half), 2 * half, 2 * half,
                                         fill=False, edgecolor="lime", lw=0.85, ls="--"))
            notes = []
            if row["nan_frac_wide"] > 0.01:
                notes.append(f"NaN:{100*row['nan_frac_wide']:.0f}%")
            if np.isfinite(row["bright_nbr_sep_as"]) and row["bright_nbr_sep_as"] < 5.0:
                notes.append(f"Nbr:{row['bright_nbr_sep_as']:.1f}″")
            if notes:
                ax_w.text(0.04, 0.94, " ".join(notes), transform=ax_w.transAxes, ha="left", va="top",
                          fontsize=7.0, color="yellow", fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
        ax_w.set_xticks([]); ax_w.set_yticks([])
        if r_i == 0:
            ax_w.set_title(col_titles[6], fontsize=9.2, fontweight="bold")

    fig.suptitle(title_str, fontsize=12.5, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Figure] Saved {out_path.name} ({nrows} rows)")


# Recorded visual inspection verdicts across all 30 F106-dropout red PMOs (fig13a/b/c, 7 columns each)
F106DROP_VISUAL_VERDICTS: dict[int, tuple[str, str]] = {
    2680: ("Tier1_Gold", "Razor-sharp F146/F158/F213 PSF (158-213=+1.05, e=0.03) in dark pocket; clean F062/F106 dropout"),
    3348: ("Tier1_Gold", "Crisp round PSF (158-213=+0.96, e=0.09) in Dark Bay pocket (AV_cloud=12.6); clean dropout"),
    3386: ("Tier1_Gold", "Textbook sharp PSF (SNR 40, FWHM=0.22\", e=0.04) in dark sky; marginal 2.2-sigma F106 hint"),
    3200: ("Tier1_Gold", "Textbook crisp PSF (SNR 39, 158-213=+0.90, e=0.04) in clean sky; pure F062/F106 dropout"),
    3172: ("Tier1_Gold", "Crisp round PSF (SNR 42, FWHM=0.23\", e=0.04) inside dark dust lane; pure dropout"),
    3347: ("Tier2_Caution", "1.8\" SE of blazing bright star; faint core with glare/wing risk and e=0.21 — demoted"),
    2947: ("Tier1_Gold", "Crisp round PSF (158-213=+1.05, e=0.01) in Dark Bay; 2 tiny off-core NaNs do not touch core"),
    3124: ("Tier1_Gold", "Razor-sharp isolated PSF (SNR 43, 158-213=+0.92, e=0.06) in clean dark sky"),
    3440: ("Tier1_Gold", "Superstar bright ultra-red PSF (SNR 54, 158-213=+1.16, AV_cloud=13.2); bright star 2.9\" NW clear"),
    3524: ("Tier1_Gold", "Crisp round ultra-red PSF (SNR 40, 158-213=+1.05, e=0.09); mosaic edge ~4\" W clear"),
    3471: ("Tier1_Gold", "Textbook isolated crisp PSF (SNR 30, 158-213=+0.97, e=0.05) in smooth dark sky"),
    3525: ("Tier1_Gold", "Razor-sharp PSF (SNR 37, FWHM=0.23\", e=0.02); marginal 3.1-sigma F106 blip confirms real source"),
    3155: ("Tier1_Gold", "Crisp round PSF (158-213=+0.82, FWHM=0.23\", e=0.03) isolated in dark dust pocket"),
    3093: ("Tier1_Gold", "Crisp round PSF (158-213=+0.46, e=0.05) in smooth nebula; faint 2.4-sigma F106 blip"),
    2713: ("Tier1_Gold", "Superstar ultra-red PSF (158-213=+1.30, SNR 27, e=0.06, dpos=13 mas) in Dark Bay (AV_cloud=13.1)"),
    2725: ("Tier1_Gold", "Crisp isolated PSF (158-213=+0.65, e=0.16) in dark sky; bright star 5.4\" E clear"),
    3199: ("Tier1_Gold", "Crisp round PSF (158-213=+0.56, e=0.10) in dark sky; marginal 3.05-sigma F106 blip"),
    2695: ("Tier1_Gold", "Crisp isolated PSF (158-213=+0.60, dpos=10 mas, e=0.09) inside dark dust lane"),
    4391: ("Tier1_Gold", "Crisp round PSF (158-213=+0.96, dpos=15 mas, e=0.08); nearby SCA seam clear of core"),
    3002: ("Tier1_Gold", "Gorgeous ultra-red PSF (SNR 26, 158-213=+1.09, e=0.08) in pitch-black dust lane"),
    2921: ("Tier1_Gold", "Superstar extreme-red PSF (158-213=+1.76, SNR 36, FWHM=0.23\", e=0.06, dpos=10 mas) in dark sky"),
    3519: ("Tier1_Gold", "Gorgeous extreme-red PSF (158-213=+1.53, SNR 24, dpos=11 mas) in dark cloud bay; edge ~4\" W clear"),
    3211: ("Tier1_Gold", "Crisp isolated PSF (158-213=+0.79, e=0.13) in Dark Bay (AV_cloud=13.2)"),
    3451: ("Tier1_Gold", "Stunning ultra-red PSF (158-213=+1.06, FWHM=0.23\", dpos=14 mas) dead-center in black dust trench"),
    3121: ("Tier1_Gold", "Crisp extreme-red PSF (158-213=+1.35, e=0.12) in dark dust lane; star 3.9\" N clear"),
    3481: ("Tier1_Gold", "Razor-sharp F158/F213 PSF (SNR 26, e=0.08) + marginal F106; F146 wing has patchy NaNs (unused)"),
    3084: ("Tier1b_Silver", "Crisp 0.23\" PSF (e=0.02) in F146/F158/F213; patchy NaN background pixels in F158 wing"),
    4479: ("Tier1_Gold", "Crisp deep ultra-red ~3-4 M_Jup PSF (23.44 AB, 158-213=+1.44, e=0.04) in dark dust pocket"),
    3107: ("Tier1_Gold", "Gorgeous deep extreme-red ~3-4 M_Jup PSF (23.47 AB, 158-213=+1.54, e=0.03, dpos=21 mas)"),
    3407: ("Tier2_Caution", "4.2\" N of bright star whose diagonal diffraction spike crosses F146 and grazes F158/F213 — demoted"),
}


def main() -> None:
    t0 = time.time()
    ensure_dirs()

    df_all = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet")
    t6 = pd.read_csv(TABLE_DIR / "phase6_substellar_142_honaker26_typed.csv")
    v7 = pd.read_csv(TABLE_DIR / "phase7_young_L_pmo_30_vetted.csv")
    s6 = json.loads((TABLE_DIR / "phase6_honaker26_summary.json").read_text())
    dzp_f213 = float(s6["commissioning_zeropoint_audit"]["vlt_hawki_drass16"]["dZP_F213"])

    cache_path = DERIVED_DIR / "phase8_new107_morphology_cache.parquet"
    gal_ready = all((FIG_DIR / fn).exists() for fn in (
        "fig13a_f106drop_red_pmo_vet_01_10.png",
        "fig13b_f106drop_red_pmo_vet_11_20.png",
        "fig13c_f106drop_red_pmo_vet_21_30.png",
    ))
    if cache_path.exists() and gal_ready and len(F106DROP_VISUAL_VERDICTS) == 30 and os.environ.get("AAE_FORCE_RENDER") != "1":
        cat = pd.read_parquet(cache_path)
        print(f"[Phase 8] Loaded cached morphology for {len(cat)} new candidates & existing fig13a/b/c galleries.")
        build_master_catalog_107(cat, v7, dzp_f213, t0)
        return

    new107 = t6[t6["lit_class"] == "New_Roman_Only_Candidate"].copy()
    mcols = [
        "source_id", "snr_F106", "snr_F158", "snr_F213", "lim3_F106", "edge_dist_px",
        "c35_F158", "c35_F213", "mag_F146", "snr_F146",
        "x_F062", "y_F062", "x_F106", "y_F106", "x_F146", "y_F146", "x_F158", "y_F158", "x_F213", "y_F213",
    ]
    new107 = new107.merge(df_all[[c for c in mcols if c in df_all.columns]], on="source_id", how="left")
    print(f"[Phase 8] Loaded all {len(new107)} brand-new Roman-only substellar candidates.")

    # Nearest brighter catalog neighbor for ALL 107
    sc_all = SkyCoord(df_all["ra"].to_numpy() * u.deg, df_all["dec"].to_numpy() * u.deg)
    nbr_sep, nbr_dmag, nbr_id = [], [], []
    for _, r in new107.iterrows():
        c = SkyCoord(r["ra"] * u.deg, r["dec"] * u.deg)
        seps = c.separation(sc_all).arcsec
        brighter = (df_all["source_id"] != r["source_id"]) & (df_all["mag_F213"] < r["mag_F213"] - 0.5) & (seps > 0.15)
        if brighter.any():
            i_min = int(np.argmin(np.where(brighter, seps, 1e9)))
            nbr_sep.append(float(seps[i_min]))
            nbr_dmag.append(float(r["mag_F213"] - df_all.iloc[i_min]["mag_F213"]))
            nbr_id.append(int(df_all.iloc[i_min]["source_id"]))
        else:
            nbr_sep.append(np.nan); nbr_dmag.append(np.nan); nbr_id.append(-1)
    new107["bright_nbr_sep_as"] = nbr_sep
    new107["bright_nbr_dmag"] = nbr_dmag
    new107["bright_nbr_id"] = nbr_id

    # Extract morphology for ALL 107 + cutout stamps for the 30 F106-dropout red PMOs
    drop_ids = set(new107.loc[new107["honaker_class"] == "F106_Dropout_Red_PMO", "source_id"].astype(int).tolist())
    half = 30
    wide_half = 100
    stamps = {sid: {} for sid in drop_ids}
    wide_stamps = {}
    morph = {int(sid): {} for sid in new107["source_id"]}

    for tile in sorted(new107["tile"].unique()):
        sub_t = new107[new107["tile"] == tile]
        for filt in FILTERS:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)
                wht = np.asarray(af["roman"]["weight"], dtype=np.float32) if filt in ("F158", "F213") else None
            H, W = data.shape
            for _, r in sub_t.iterrows():
                sid = int(r["source_id"])
                xc = int(round(float(r[f"x_{filt}"])))
                yc = int(round(float(r[f"y_{filt}"])))
                cut = np.full((2 * half + 1, 2 * half + 1), np.nan, dtype=np.float32)
                x0, x1 = max(0, xc - half), min(W, xc + half + 1)
                y0, y1 = max(0, yc - half), min(H, yc + half + 1)
                if x1 > x0 and y1 > y0:
                    cut[y0 - (yc - half) : y1 - (yc - half), x0 - (xc - half) : x1 - (xc - half)] = data[y0:y1, x0:x1]
                if sid in drop_ids:
                    stamps[sid][filt] = cut

                mres = measure_stamp_morphology(cut, r_aper=5.0)
                morph[sid][f"fwhm_{filt}_as"] = mres["fwhm_as"]
                morph[sid][f"ellip_{filt}"] = mres["ellip"]
                morph[sid][f"dx_{filt}_px"] = mres["dx_px"]
                morph[sid][f"dy_{filt}_px"] = mres["dy_px"]
                morph[sid][f"peak_snr_{filt}"] = mres["peak_snr"]

                if wht is not None:
                    wcut = np.full((2 * half + 1, 2 * half + 1), np.nan, dtype=np.float32)
                    if x1 > x0 and y1 > y0:
                        wcut[y0 - (yc - half) : y1 - (yc - half), x0 - (xc - half) : x1 - (xc - half)] = wht[y0:y1, x0:x1]
                    yy, xx = np.mgrid[0 : 2 * half + 1, 0 : 2 * half + 1]
                    rr = np.hypot(xx - half, yy - half)
                    wc_min = float(np.nanmin(wcut[rr <= 2.0])) if np.any(np.isfinite(wcut[rr <= 2.0])) else np.nan
                    wa_med = float(np.nanmedian(wcut[(rr >= 10.0) & (rr <= 20.0)])) if np.any(np.isfinite(wcut[(rr >= 10.0) & (rr <= 20.0)])) else np.nan
                    morph[sid][f"wht_ratio_{filt}"] = wc_min / wa_med if (np.isfinite(wc_min) and np.isfinite(wa_med) and wa_med > 0) else np.nan

                if filt == "F213":
                    wbig = np.full((2 * wide_half + 1, 2 * wide_half + 1), np.nan, dtype=np.float32)
                    bx0, bx1 = max(0, xc - wide_half), min(W, xc + wide_half + 1)
                    by0, by1 = max(0, yc - wide_half), min(H, yc + wide_half + 1)
                    if bx1 > bx0 and by1 > by0:
                        wbig[by0 - (yc - wide_half) : by1 - (yc - wide_half), bx0 - (xc - wide_half) : bx1 - (xc - wide_half)] = data[by0:by1, bx0:bx1]
                    if sid in drop_ids:
                        wide_stamps[sid] = wbig
                    morph[sid]["nan_frac_wide"] = float(np.mean(~np.isfinite(wbig)))
            del data
            if wht is not None:
                del wht
            gc.collect()

    mdf = pd.DataFrame.from_dict(morph, orient="index")
    mdf.index.name = "source_id"
    mdf = mdf.reset_index()
    mdf["dpos_158_213_mas"] = np.hypot(mdf["dx_F158_px"] - mdf["dx_F213_px"], mdf["dy_F158_px"] - mdf["dy_F213_px"]) * PIXEL_SCALE_ARCSEC * 1000.0
    cat = new107.merge(mdf, on="source_id", how="left")

    # Automated morphology grade for all 107
    grades, flags_list = [], []
    for _, r in cat.iterrows():
        fl = []
        if r["fwhm_F213_as"] > 0.34 or r["fwhm_F158_as"] > 0.34:
            fl.append("wide_FWHM")
        if r["ellip_F213"] > 0.28 or r["ellip_F158"] > 0.30:
            fl.append("elongated")
        if r["peak_snr_F062"] >= 4.0:
            fl.append("F062_glow")
        if r["dpos_158_213_mas"] > 90.0:
            fl.append("shift_158_213")
        if r["nan_frac_wide"] > 0.15 or r["edge_dist_px"] < 35:
            fl.append("near_edge")
        if r["wht_ratio_F213"] < 0.35 or r["wht_ratio_F158"] < 0.35:
            fl.append("low_core_wht")
        flags_list.append(";".join(fl) if fl else "CLEAN")
        if not fl:
            grades.append("A_Clean_PSF")
        elif any(x in fl for x in ("wide_FWHM", "elongated", "shift_158_213", "F062_glow")):
            grades.append("C_Check_Artifact")
        else:
            grades.append("B_Marginal")
    cat["auto_grade"] = grades
    cat["auto_flags"] = flags_list

    # Extract & display the 30 F106-dropout red PMOs sorted brightest -> faintest F213
    drop30 = cat[cat["honaker_class"] == "F106_Dropout_Red_PMO"].sort_values("mag_F213", ascending=True).reset_index(drop=True)
    print("\n=== Automated Morphology Audit of All 30 Brand-New F106-Dropout Red PMO Candidates ===")
    pcols = [
        "source_id", "tile", "mag_F213", "snr_F213", "col_158_213_obs", "in_jwst_footprint",
        "av_cloud_map", "fwhm_F213_as", "ellip_F213", "fwhm_F158_as",
        "peak_snr_F062", "peak_snr_F106", "dpos_158_213_mas", "bright_nbr_sep_as",
        "nan_frac_wide", "auto_grade", "auto_flags",
    ]
    print(drop30[pcols].round(2).to_string(index=True))
    print("\nF106-dropout auto-grade counts:", drop30["auto_grade"].value_counts().to_dict())

    # Generate 3 crisp 10-row x 7-col visual vetting galleries for the 30 F106-dropouts!
    chunks = [
        (0, 10, "fig13a_f106drop_red_pmo_vet_01_10.png", "Brand-New F106-Dropout Red PMO Cutout Vetting — Part 1 of 3 (Ranks #01–#10, F213 = 21.59–22.05 AB)"),
        (10, 20, "fig13b_f106drop_red_pmo_vet_11_20.png", "Brand-New F106-Dropout Red PMO Cutout Vetting — Part 2 of 3 (Ranks #11–#20, F213 = 22.12–22.84 AB)"),
        (20, 30, "fig13c_f106drop_red_pmo_vet_21_30.png", "Brand-New F106-Dropout Red PMO Cutout Vetting — Part 3 of 3 (Ranks #21–#30, F213 = 22.89–23.76 AB)"),
    ]
    for i0, i1, fname, ttl in chunks:
        sub_c = drop30.iloc[i0:i1].reset_index(drop=True)
        if len(sub_c) > 0:
            save_dropout_gallery(sub_c, stamps, wide_stamps, FIG_DIR / fname, ttl, rank_start=i0 + 1, half=half, wide_half=wide_half)

    # Save interim all-107 morphology table so catalog build step has everything cleanly ready
    cat["mag_F213_zpcal"] = cat["mag_F213"] - dzp_f213
    cat.to_parquet(DERIVED_DIR / "phase8_new107_morphology_cache.parquet", index=False)

    # If F106DROP_VISUAL_VERDICTS is populated, build the final ranked 107-candidate Master Catalog + Markdown!
    if len(F106DROP_VISUAL_VERDICTS) == len(drop30):
        build_master_catalog_107(cat, v7, dzp_f213, t0)
    else:
        print(f"\n[Phase 8 Step 1 Complete in {time.time() - t0:.1f}s] Ready for visual inspection of fig13a/b/c!")


def build_master_catalog_107(cat: pd.DataFrame, v7: pd.DataFrame, dzp_f213: float, t0: float) -> None:
    """Assemble the complete, ranked 107-candidate Master Catalog (CSV + JSON + Markdown)."""
    v7_map = {int(r["source_id"]): (str(r["visual_grade"]), str(r["visual_note"])) for _, r in v7.iterrows()}

    # Build IAU-style Roman-ONC designation + sexagesimal RA/Dec
    coords = SkyCoord(cat["ra"].to_numpy() * u.deg, cat["dec"].to_numpy() * u.deg)
    ra_hms = coords.ra.to_string(unit=u.hour, sep=":", precision=2, pad=True)
    dec_dms = coords.dec.to_string(unit=u.deg, sep=":", precision=1, alwayssign=True, pad=True)
    desigs = [
        f"Roman-ONC J{c.ra.to_string(unit=u.hour, sep='', precision=2, pad=True)}"
        f"{c.dec.to_string(unit=u.deg, sep='', precision=1, alwayssign=True, pad=True)}"
        for c in coords
    ]
    cat = cat.copy()
    cat["roman_designation"] = desigs
    cat["ra_hms"] = ra_hms
    cat["dec_dms"] = dec_dms

    vis_vetted, vet_grade, notes_col, tier_col, tier_order = [], [], [], [], []
    for _, r in cat.iterrows():
        sid = int(r["source_id"])
        hc = str(r["honaker_class"])
        ag = str(r["auto_grade"])
        af = str(r["auto_flags"])
        if sid in v7_map:
            vg, vn = v7_map[sid]
            vis_vetted.append(True)
            vet_grade.append(vg)
            notes_col.append(vn)
            if vg == "Tier1_Gold":
                tier_col.append("Tier1A_Gold_Young_L_PMO")
                tier_order.append(1)
            elif vg == "Tier1b_Silver":
                tier_col.append("Tier1A_Silver_Young_L_PMO")
                tier_order.append(2)
            else:
                tier_col.append("Tier2_Visual_Caution")
                tier_order.append(6)
        elif sid in F106DROP_VISUAL_VERDICTS:
            vg, vn = F106DROP_VISUAL_VERDICTS[sid]
            vis_vetted.append(True)
            vet_grade.append(vg)
            notes_col.append(vn)
            if vg == "Tier1_Gold":
                tier_col.append("Tier1B_Gold_F106Drop_Red_PMO")
                tier_order.append(3)
            elif vg == "Tier1b_Silver":
                tier_col.append("Tier1B_Silver_F106Drop_Red_PMO")
                tier_order.append(4)
            else:
                tier_col.append("Tier2_Visual_Caution")
                tier_order.append(6)
        elif hc == "Young_M7_M9_BD":
            # Note: #1183 was visually inspected in Phase 4 (fig08) & Phase 5 (fig10)!
            if sid == 1183:
                vis_vetted.append(True)
                vet_grade.append("Tier1_Gold_WideComp")
                notes_col.append(
                    "0.92\" (369 AU) N of [H97b] 20443 (#262, F213=18.97); L1.3 at AV=0 vs M7.3 at host AV=2.94 "
                    "(~5-8 M_Jup wide comp., edge-on disk BD, or chance background M dwarf)"
                )
            else:
                vis_vetted.append(False)
                vet_grade.append(f"Auto_{ag}")
                nb_txt = f"; nbr {r['bright_nbr_sep_as']:.1f}\"" if (np.isfinite(r["bright_nbr_sep_as"]) and r["bright_nbr_sep_as"] < 4.0) else ""
                notes_col.append(
                    f"3-band young {r['honaker_spt_label']} BD (AV={r['honaker_av_fit']:.1f}); "
                    f"FWHM={r['fwhm_F213_as']:.2f}\", e={r['ellip_F213']:.2f}, auto={af}{nb_txt}"
                )
            tier_col.append("Tier1C_Young_M7_M9_BD")
            tier_order.append(5)
        elif hc == "T_PMO_or_CompactGal":
            vis_vetted.append(False)
            vet_grade.append(f"Auto_{ag}")
            notes_col.append(
                f"Blue F158-F213 ({r['col_158_213_obs']:+.2f}) / red F106-F158 ({r['col_106_158_obs']:+.2f}) wedge "
                f"(Q_YHK={r['q_yhk']:+.2f}); T0-T5 methane PMO or compact Balmer-break galaxy; auto={af}"
            )
            tier_col.append("Tier3A_T_PMO_or_CompactGal")
            tier_order.append(7)
        else:  # Embedded_YSO_or_RedBG
            vis_vetted.append(False)
            vet_grade.append(f"Auto_{ag}")
            notes_col.append(
                f"Extreme K-excess (F158-F213={r['col_158_213_obs']:+.2f}, F106-F158={r['col_106_158_obs']:+.2f}); "
                f"embedded YSO disk or dusty reddened background galaxy; auto={af}"
            )
            tier_col.append("Tier3B_KExcess_YSO_or_RedBG")
            tier_order.append(8)

    cat["visual_vetted"] = vis_vetted
    cat["vet_grade"] = vet_grade
    cat["priority_tier"] = tier_col
    cat["tier_order"] = tier_order
    cat["notes"] = notes_col

    # Ranking score inside each tier: prioritize outside-JWST novelty & clean SNR/Honaker fit, then brightness
    # Specifically: sort cleanly by (tier_order, source_id==1183 first inside Tier1C, honaker_chi2_young / SNR / mag_F213)
    def _intra_rank(r):
        if r["tier_order"] in (1, 2):
            # Gold/Silver Young L0-L6 PMOs: sort by combined chi2 quality + SNR (bright, sharp, late-L first)
            return (0 if r["honaker_spt_young"] >= 11.0 else 1, float(r["mag_F213"]))
        if r["tier_order"] in (3, 4):
            # Gold/Silver F106-dropouts: sort by F158-F213 redness + SNR / brightness
            return (float(r["mag_F213"]), -float(r["snr_F213"]))
        if r["tier_order"] == 5:
            # Young M7-M9 BDs: put spotlight wide companion #1183 first, then brightest clean PSF!
            return (0 if int(r["source_id"]) == 1183 else 1, 0 if r["auto_grade"] == "A_Clean_PSF" else 1, float(r["mag_F213"]))
        return (0 if r["auto_grade"] == "A_Clean_PSF" else 1, float(r["mag_F213"]))

    cat["_sort_key"] = [str(_intra_rank(r)) for _, r in cat.iterrows()]
    # Use proper tuple sort via helper columns
    cat["_k0"] = [0 if (r["tier_order"] in (1, 2) and r["honaker_spt_young"] >= 11.0) else (0 if int(r["source_id"]) == 1183 else (1 if r["tier_order"] in (1, 2, 5) else 0)) for _, r in cat.iterrows()]
    cat["_k1"] = [0 if r["visual_vetted"] else (0 if r["auto_grade"] == "A_Clean_PSF" else (1 if r["auto_grade"] == "B_Marginal" else 2)) for _, r in cat.iterrows()]
    cat = cat.sort_values(["tier_order", "_k0", "_k1", "mag_F213"], ascending=[True, True, True, True]).reset_index(drop=True)
    cat["rank"] = np.arange(1, len(cat) + 1)

    # Save master 107-candidate CSV
    out_cols = [
        "rank", "priority_tier", "source_id", "roman_designation", "tile",
        "ra", "dec", "ra_hms", "dec_dms", "r_trap_pc", "in_jwst_footprint",
        "mag_F106", "mag_F158", "mag_F213", "mag_F213_zpcal", "lim3_F062", "lim3_F106",
        "snr_F106", "snr_F158", "snr_F213", "col_106_158_obs", "col_158_213_obs",
        "av_cloud_map", "honaker_av_fit", "honaker_spt_label", "honaker_class",
        "honaker_M_F213_0", "honaker_M_F213_0_zpcal",
        "fwhm_F213_as", "ellip_F213", "dpos_158_213_mas", "peak_snr_F062",
        "bright_nbr_sep_as", "visual_vetted", "vet_grade", "notes",
    ]
    out_csv = TABLE_DIR / "orion_m42_new_roman_substellar_catalog_107.csv"
    cat[out_cols].rename(columns={
        "ra": "ra_deg",
        "dec": "dec_deg",
        "col_106_158_obs": "col_106_158",
        "col_158_213_obs": "col_158_213",
        "honaker_spt_label": "honaker_spt",
        "honaker_M_F213_0": "M_F213_0_native",
        "honaker_M_F213_0_zpcal": "M_F213_0_zpcal",
    }).to_csv(out_csv, index=False)

    # Save F106-dropout vetted CSV as well
    d30 = cat[cat["honaker_class"] == "F106_Dropout_Red_PMO"].sort_values("mag_F213").reset_index(drop=True)
    d30[out_cols].to_csv(TABLE_DIR / "phase8_f106drop_red_pmo_30_vetted.csv", index=False)

    # Summary JSON
    tier_counts = cat["priority_tier"].value_counts().to_dict()
    drop_vcounts = d30["vet_grade"].value_counts().to_dict()
    summary = {
        "n_total_new_roman_candidates": int(len(cat)),
        "n_outside_jwst": int((~cat["in_jwst_footprint"]).sum()),
        "n_inside_jwst": int(cat["in_jwst_footprint"].sum()),
        "n_visually_vetted": int(cat["visual_vetted"].sum()),
        "priority_tier_counts": tier_counts,
        "f106drop_30_visual_grade_counts": drop_vcounts,
        "f106drop_gold_outside_jwst": int(((d30["vet_grade"] == "Tier1_Gold") & (~d30["in_jwst_footprint"])).sum()),
        "f106drop_gold_inside_jwst": int(((d30["vet_grade"] == "Tier1_Gold") & (d30["in_jwst_footprint"])).sum()),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase8_catalog_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MASTER 107-CANDIDATE CATALOG SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # Write clean, human-readable Markdown Catalog: NEW_SUBSTELLAR_CATALOG.md!
    write_markdown_catalog(cat, summary, dzp_f213)
    print(f"[Catalog] Wrote {out_csv.name} and NEW_SUBSTELLAR_CATALOG.md in {time.time() - t0:.1f}s")


def write_markdown_catalog(cat: pd.DataFrame, summary: dict, dzp_f213: float) -> None:
    lines = [
        "# Master Catalog of 107 Brand-New Roman-Only Orion Nebula (`M42` / `PID 1083`) Substellar Candidates",
        "",
        "> **Superseded (December 15, 2026).** This ranked list belongs to version 0.1.0 of the manuscript. A later reanalysis found that most of these sources are background stars and galaxies, that their spectral types, classes and masses carry no information about membership, and that 72 of the 107 lie where the Level 3 mosaics have no verified photometry. Use [orion_m42_f062_dropouts_revised.csv](outputs/tables/orion_m42_f062_dropouts_revised.csv), which lists all 142 dropouts with the result of every test. See [RESULTS.md](RESULTS.md), Section 9.",
        "",
        "> **Source Data:** Nancy Grace Roman Space Telescope WFI First Images Commissioning Data (`PID 1083`, 8 Oct 2026, `RomanCAL 1.2.0`), Gaia DR3-anchored astrometry (`~31 mas` median vs Gaia DR3, `~27–34 mas` vs JWST Luhman 2024).",
        "> **Novelty Verification:** Zero prior counterparts within `0.50″` across 10 VizieR Orion catalogs (`JWST/NIRCam` Luhman 2024, `JWST/NIRSpec` Luhman+2024, `VLT/HAWK-I` Drass+2016, `VISION VISTA`, `COUP` Chandra, `Ricci+2008`, `Robberto+2013` HST, `Spitzer` Megeath+2012, `MLLA`, `HC2000`) and `4,022` SIMBAD objects.",
        f"> **Photometric Scale:** Native `RomanCAL 1.2.0` AB magnitudes are reported alongside VLT/HAWK-I commissioning zero-point-anchored `F213_zp` (`F213 − {dzp_f213:.2f}` mag). Spectral types follow **Honaker, Gizis & Rothermich et al. (2026; `arXiv:2612.08216`)** with independent Phase 3 NICER cloud extinction priors (`R_V = 5.5`).",
        "> **Machine-Readable CSV:** [orion_m42_new_roman_substellar_catalog_107.csv](outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv)",
        "",
        "## Priority Tier Breakdown",
        "",
        "| Priority Tier | Count | Outside JWST | Inside JWST | Vetting Status | Description |",
        "|---|---:|---:|---:|---|---|",
    ]
    tier_desc = [
        ("Tier1A_Gold_Young_L_PMO", "Visual (7-col)", "Highest-priority 3-band young `L0–L6` planetary-mass point sources (`~2–12 M_Jup`)"),
        ("Tier1A_Silver_Young_L_PMO", "Visual (7-col)", "Deep 3-band `L0` point source (`23.48 AB`) with mild noise elongation"),
        ("Tier1B_Gold_F106Drop_Red_PMO", "Visual (7-col)", "Visually verified crisp `F158 + F213` point sources (`F062` & `F106` dropouts; deeply embedded / cool `L/T` PMOs)"),
        ("Tier1B_Silver_F106Drop_Red_PMO", "Visual (7-col)", "Deep `F106`-dropout point sources with minor crowding, edge proximity, or mild elongation"),
        ("Tier1C_Young_M7_M9_BD", "Auto + #1183 Vis", "3-band young `M7–M9` brown dwarfs (led by `0.92″ = 369 AU` wide companion `#1183`)"),
        ("Tier2_Visual_Caution", "Visual (7-col)", "Visually demoted candidates (elongated blends/galaxies, linear filaments/jets, or bright-star glare)"),
        ("Tier3A_T_PMO_or_CompactGal", "Auto PSF", "Blue `F158−F213` / red `F106−F158` wedge (`Q_YHK > 0.90`): methane `T0–T5` PMOs **or** compact Balmer-break galaxies"),
        ("Tier3B_KExcess_YSO_or_RedBG", "Auto PSF", "Extreme `K`-band excess (`F158−F213 > 0.85`): embedded YSO disks or dusty background galaxies"),
    ]
    for tname, vstat, desc in tier_desc:
        sub = cat[cat["priority_tier"] == tname]
        if len(sub) > 0:
            lines.append(f"| **`{tname}`** | **{len(sub)}** | {int((~sub['in_jwst_footprint']).sum())} | {int(sub['in_jwst_footprint'].sum())} | {vstat} | {desc} |")
    lines.append(f"| **Total Brand-New Roman-Only** | **{len(cat)}** | **{int((~cat['in_jwst_footprint']).sum())}** | **{int(cat['in_jwst_footprint'].sum())}** | **{int(cat['visual_vetted'].sum())} visually vetted** | Complete ranked Roman `PID 1083` discovery catalog |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Full Ranked Catalog (Ranks #1–#107)")
    lines.append("")
    lines.append("| Rank | Tier | ID | Designation | RA (J2000) | Dec (J2000) | `F106` | `F158` | `F213` (`ZP-cal`) | `158−213` | SpT (`A_V`) | `M_213,0` (`ZP`) | JWST? | `FWHM/e` | Grade | Notes |")
    lines.append("|---:|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---|")

    def _f(v, fmt="{:.2f}"):
        return fmt.format(v) if pd.notna(v) and np.isfinite(v) else "—"

    for _, r in cat.iterrows():
        f106_s = _f(r["mag_F106"]) if pd.notna(r["mag_F106"]) else f">{r['lim3_F106']:.1f}"
        jw = "In" if bool(r["in_jwst_footprint"]) else "Out"
        short_tier = str(r["priority_tier"]).split("_")[0] + "_" + str(r["priority_tier"]).split("_")[1]
        note_clean = str(r["notes"]).replace("|", "/")
        lines.append(
            f"| {int(r['rank'])} | `{short_tier}` | `{int(r['source_id'])}` | `{r['roman_designation']}` "
            f"| `{r['ra_hms']}` (`{r['ra']:.5f}`) | `{r['dec_dms']}` (`{r['dec']:.5f}`) "
            f"| {f106_s} | {_f(r['mag_F158'])} | **{_f(r['mag_F213'])}** ({_f(r['mag_F213_zpcal'])}) "
            f"| {_f(r['col_158_213_obs'], '{:+.2f}')} | `{r['honaker_spt_label']}` ({r['honaker_av_fit']:.1f}) "
            f"| {_f(r['honaker_M_F213_0'])} ({_f(r['honaker_M_F213_0_zpcal'])}) | {jw} "
            f"| {_f(r['fwhm_F213_as'])}″/{_f(r['ellip_F213'])} | `{r['vet_grade']}` | {note_clean} |"
        )
    lines.append("")
    lines.append("> **Caveat on Unresolved Background Galaxies:** Visual inspection eliminates diffraction spikes, filaments, mosaic edges, and resolved galaxies, but ultra-compact `z ~ 1–3` galaxies can remain PSF-like at `0.22″` FWHM. Spectroscopic `1.4 µm H₂O` confirmation (Roman `G150` grism or JWST/NIRSpec) or second-epoch proper motion is required for definitive ONC cluster membership.")
    (BASE_DIR / "NEW_SUBSTELLAR_CATALOG.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
