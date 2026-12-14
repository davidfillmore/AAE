#!/usr/bin/env python3
"""Phase 7: Visual & Quantitative Cutout Vetting of ALL 30 Brand-New Roman-Only
Honaker+2026 Young L0-L6 Planetary-Mass Candidates (F213 = 20.93 - 23.88 AB).

Generates:
  - 3 high-resolution 10-row x 7-column cutout galleries:
      fig12a_young_L_pmo_vet_01_10.png
      fig12b_young_L_pmo_vet_11_20.png
      fig12c_young_L_pmo_vet_21_30.png
    Columns: F062 (3.3"), F106 (3.3"), F146 (3.3"), F158 (3.3"), F213 (3.3"),
             NIR RGB F213/F158/F106 (3.3"), and Wide F213 Context (11.0").
  - phase7_young_L_pmo_30_morphology.csv (FWHM, ellipticity, F062 peak SNR,
    cross-band centroid offsets, core weight ratios, wide-context NaN fraction,
    and nearest brighter neighbor separation/dmag).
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


def measure_stamp_morphology(cut: np.ndarray, r_aper: float = 5.0) -> dict:
    """Measure local background, peak SNR, intensity-weighted centroid offset (px),
    2nd-moment FWHM (arcsec), and ellipticity (1 - b/a) on a small cutout centered at (hc, hc).
    """
    h = cut.shape[0] // 2
    yy, xx = np.mgrid[0 : cut.shape[0], 0 : cut.shape[1]]
    rr = np.hypot(xx - h, yy - h)
    ann = cut[(rr >= 14.0) & (rr <= 24.0)]
    ann = ann[np.isfinite(ann)]
    if len(ann) < 20:
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": np.nan}
    bkg = float(np.median(ann))
    mad = float(1.4826 * np.median(np.abs(ann - bkg)))
    mad = max(mad, 1e-4)

    # Local peak within +-3 px of center
    cbox = cut[h - 3 : h + 4, h - 3 : h + 4]
    if not np.any(np.isfinite(cbox)):
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": np.nan}
    peak_val = float(np.nanmax(cbox) - bkg)
    peak_snr = peak_val / mad

    # Positive flux-weighted moments inside r <= r_aper
    m = (rr <= r_aper) & np.isfinite(cut)
    w = np.clip(cut[m] - bkg, 0.0, None)
    wsum = float(np.sum(w))
    if wsum <= 0:
        return {"fwhm_as": np.nan, "ellip": np.nan, "dx_px": np.nan, "dy_px": np.nan, "peak_snr": peak_snr}
    xm = float(np.sum(w * xx[m]) / wsum)
    ym = float(np.sum(w * yy[m]) / wsum)
    dx = xm - h
    dy = ym - h

    # Second central moments around (xm, ym) inside r <= r_aper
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
    a = np.sqrt(lam1)
    b = np.sqrt(lam2)
    ellip = float(1.0 - b / a)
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


def save_gallery_chunk(
    sub_df: pd.DataFrame,
    stamps: dict,
    wide_stamps: dict,
    out_path,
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
        "F106 (3.3″)\n[1.06 µm Y]",
        "F146 (3.3″)\n[Wide 1.46 µm]",
        "F158 (3.3″)\n[1.58 µm H]",
        "F213 (3.3″)\n[2.13 µm K]",
        "NIR RGB (3.3″)\n[213 / 158 / 106]",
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
            # Mark NaN pixels clearly in subtle dark slate if any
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
                    f"{row['honaker_spt_label']} (AV={row['honaker_av_fit']:.1f}) | {jw_tag}\n"
                    f"FW={row['fwhm_F213_as']:.2f}″ e={row['ellip_F213']:.2f}",
                    fontsize=7.3,
                    color=gcol,
                    fontweight="bold" if row["auto_grade"] == "A_Clean_PSF" else "normal",
                )

        # Col 5: NIR RGB (F213 / F158 / F106)
        ax_rgb = axes[r_i, 5]
        if all(f in stamps[sid] for f in ("F213", "F158", "F106")):
            rgb = np.clip(
                np.stack([
                    _stretch(stamps[sid]["F213"]),
                    _stretch(stamps[sid]["F158"]),
                    _stretch(stamps[sid]["F106"]),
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
            # Add concise annotation for nearest bright neighbor or edge NaN fraction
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


def main() -> None:
    t0 = time.time()
    ensure_dirs()

    df_all = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet")
    top_l = pd.read_csv(TABLE_DIR / "phase6_top_young_L_pmo_candidates.csv")
    new_30 = top_l[top_l["lit_class"] == "New_Roman_Only_Candidate"].copy()
    # Merge pixel coords & SNR/concentration from df_all, sort brightest -> faintest F213!
    mcols = [
        "source_id", "snr_F106", "snr_F158", "snr_F213", "edge_dist_px",
        "c35_F158", "c35_F213", "spike_max_F158", "spike_max_F213",
        "x_F062", "y_F062", "x_F106", "y_F106", "x_F146", "y_F146", "x_F158", "y_F158", "x_F213", "y_F213",
    ]
    new_30 = new_30.merge(df_all[[c for c in mcols if c in df_all.columns]], on="source_id", how="left")
    new_30 = new_30.sort_values("mag_F213", ascending=True).reset_index(drop=True)
    print(f"[Phase 7] Loaded {len(new_30)} brand-new Roman-only Young_L0_L6_PMO candidates (F213 = {new_30['mag_F213'].min():.2f} to {new_30['mag_F213'].max():.2f} AB).")

    # Nearest brighter catalog neighbor check
    sc_all = SkyCoord(df_all["ra"].to_numpy() * u.deg, df_all["dec"].to_numpy() * u.deg)
    nbr_sep, nbr_dmag, nbr_id = [], [], []
    for _, r in new_30.iterrows():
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
    new_30["bright_nbr_sep_as"] = nbr_sep
    new_30["bright_nbr_dmag"] = nbr_dmag
    new_30["bright_nbr_id"] = nbr_id

    # Extract all stamps & morphology metrics tile-by-tile
    half = 30        # 61x61 px = 3.36" x 3.36"
    wide_half = 100  # 201x201 px = 11.06" x 11.06"
    stamps = {int(sid): {} for sid in new_30["source_id"]}
    wide_stamps = {}
    morph = {int(sid): {} for sid in new_30["source_id"]}

    for tile in sorted(new_30["tile"].unique()):
        sub_t = new_30[new_30["tile"] == tile]
        for filt in FILTERS:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)
                wht = np.asarray(af["roman"]["weight"], dtype=np.float32) if filt in ("F158", "F213") else None
            H, W = data.shape
            for _, r in sub_t.iterrows():
                sid = int(r["source_id"])
                xc = int(round(float(r[f"x_{filt}"])))
                yc = int(round(float(r[f"y_{filt}"])))
                # Pad safely if near tile edge
                cut = np.full((2 * half + 1, 2 * half + 1), np.nan, dtype=np.float32)
                x0, x1 = max(0, xc - half), min(W, xc + half + 1)
                y0, y1 = max(0, yc - half), min(H, yc + half + 1)
                if x1 > x0 and y1 > y0:
                    cut[y0 - (yc - half) : y1 - (yc - half), x0 - (xc - half) : x1 - (xc - half)] = data[y0:y1, x0:x1]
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
                    wide_stamps[sid] = wbig
                    morph[sid]["nan_frac_wide"] = float(np.mean(~np.isfinite(wbig)))
            del data
            if wht is not None:
                del wht
            gc.collect()

    mdf = pd.DataFrame.from_dict(morph, orient="index")
    mdf.index.name = "source_id"
    mdf = mdf.reset_index()
    # Cross-band centroid shift (mas) between F158/F106 and F213
    mdf["dpos_158_213_mas"] = np.hypot(mdf["dx_F158_px"] - mdf["dx_F213_px"], mdf["dy_F158_px"] - mdf["dy_F213_px"]) * PIXEL_SCALE_ARCSEC * 1000.0
    mdf["dpos_106_213_mas"] = np.hypot(mdf["dx_F106_px"] - mdf["dx_F213_px"], mdf["dy_F106_px"] - mdf["dy_F213_px"]) * PIXEL_SCALE_ARCSEC * 1000.0

    vet = new_30.merge(mdf, on="source_id", how="left")

    # Automated pre-vetting grade (to cross-check with visual inspection!)
    grades, flags_list = [], []
    for _, r in vet.iterrows():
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
    vet["auto_grade"] = grades
    vet["auto_flags"] = flags_list

    # Recorded visual inspection verdicts across all 30 candidates (fig12a/b/c, 7 columns each)
    visual_verdicts = {
        3520: ("Tier1_Gold", "Crisp PSF in all 4 NIR bands; clean F062 dropout; sits just S of nebular rim"),
        1299: ("Tier1_Gold", "Textbook isolated L4.0 PSF (e=0.04) in dark sky; clean F062 dropout"),
        1699: ("Tier1_Gold", "Textbook isolated L6.5 PSF (e=0.02) between nebular curtains; clean dropout"),
        1424: ("Tier1_Gold", "Crisp round L0.0 PSF (e=0.01) on faint filament; clean dropout"),
        1281: ("Tier1_Gold", "Crisp isolated L0.0 PSF (e=0.03) in dark sky; bright star 4.6\" NNW clear"),
        1033: ("Tier2_Caution", "Visibly elongated NE-SW (e=0.21) in F158/F213 — tight binary BD or compact galaxy"),
        1170: ("Tier1_Gold", "Bright razor-sharp L5.1 PSF (SNR 103, e=0.05) in dark sky; minor bright-core weight dip"),
        3232: ("Tier1_Gold", "Crisp round reddened L0.0 PSF (AV=6.8, e=0.05); faint F106 as expected for AV=6.8"),
        1901: ("Tier1_Gold", "Textbook sharp reddened L0.1 PSF (SNR 75, AV=9.2) in Dark Bay; clean dropout"),
        2278: ("Tier1_Gold", "Crisp round L0.1 PSF (e=0.02); mosaic edge lies ~2\" north without touching source"),
        2069: ("Tier1_Gold", "Razor-sharp L4.4 PSF (SNR 103, FWHM=0.22\", e=0.02); clearly stellar next to SW spiral galaxy"),
        1157: ("Tier1_Gold", "Top-ranked textbook L1.5 PSF (chi2=6e-5, e=0.02) in dark sky; clean dropout"),
        1576: ("Tier1_Gold", "Superstar razor-sharp L6.5 PSF (SNR 85, FWHM=0.21\", e=0.03) in black sky"),
        1146: ("Tier1_Gold", "Crisp isolated L6.5 PSF (SNR 47, e=0.05) in clean sky; clean dropout"),
        3109: ("Tier1_Gold", "Crisp round L6.5 PSF (e=0.04) in Dark Bay; faint F106 (SNR 3.1)"),
        3170: ("Tier1_Gold", "Crisp isolated L0.0 PSF (FWHM=0.22\", e=0.07) in clean sky"),
        1136: ("Tier1_Gold", "Textbook crisp L0.1 PSF across all 4 NIR bands (F106 SNR 11.2, e=0.03)"),
        3253: ("Tier1_Gold", "Crisp round reddened L0.0 PSF (AV=6.6, e=0.02) in dark pocket"),
        3419: ("Tier1_Gold", "Superstar deep L6.2 PSF (22.54 AB, ~4-5 M_Jup, FWHM=0.21\", e=0.03) in velvety dark sky"),
        1863: ("Tier1_Gold", "Crisp round L0.0 PSF (e=0.03) in dark dust lane between bright filaments"),
        900:  ("Tier1_Gold", "Crisp round L0.0 PSF (SNR 29, e=0.08, dpos=4.4 mas) in smooth outer nebula"),
        1934: ("Tier1_Gold", "Crisp L0.0 PSF (SNR 21, mild e=0.16) isolated in dark dust trench"),
        3005: ("Tier1_Gold", "Crisp L4.2 PSF (FWHM=0.21\", e=0.02); 3.0\" NE of bright star (potential wide pair)"),
        1519: ("Tier1_Gold", "Crisp isolated L0.0 PSF (e=0.10) in clean sky; clean F062 dropout"),
        1672: ("Tier1_Gold", "Sharp isolated L0.0 PSF (FWHM=0.22\", SNR 26) in dark pocket"),
        4368: ("Tier1_Gold", "Crisp round deep L0.1 PSF (23.08 AB, SNR 27, e=0.03) in dark sky"),
        2961: ("Tier2_Caution", "Sits directly on tip of bright linear filament/jet/spike in F146/F158/F213 — demoted"),
        1807: ("Tier1_Gold", "Superstar deep L0.2 PSF (23.32 AB, ~3-4 M_Jup, F106 SNR 13.4, e=0.02, dpos=5 mas)"),
        3486: ("Tier1b_Silver", "Real deep 23.48 AB source in dark pocket; mild noise elongation (e=0.20)"),
        3431: ("Tier1_Gold", "Deepest L5.3 PMO candidate (23.88 AB, ~2-3 M_Jup, e=0.12) in velvety dark dust pocket"),
    }
    vet["visual_grade"] = [visual_verdicts.get(int(s), ("Unvetted", ""))[0] for s in vet["source_id"]]
    vet["visual_note"] = [visual_verdicts.get(int(s), ("Unvetted", ""))[1] for s in vet["source_id"]]

    # Print full 30-row diagnostic table!
    print("\n=== Automated + Visual Morphology Audit of All 30 Brand-New Young L0-L6 PMO Candidates ===")
    pcols = [
        "source_id", "tile", "mag_F213", "snr_F213", "snr_F106", "in_jwst_footprint",
        "honaker_spt_label", "honaker_av_fit", "fwhm_F213_as", "ellip_F213",
        "peak_snr_F062", "dpos_158_213_mas", "visual_grade",
    ]
    print(vet[pcols].round(2).to_string(index=True))
    print("\nAuto-grade counts:", vet["auto_grade"].value_counts().to_dict())
    print("Visual-grade counts:", vet["visual_grade"].value_counts().to_dict())

    # Save CSV + JSON summary
    save_cols = [
        "source_id", "tile", "ra", "dec", "r_trap_pc", "in_jwst_footprint",
        "mag_F106", "mag_F158", "mag_F213", "snr_F106", "snr_F158", "snr_F213",
        "col_106_158_obs", "col_158_213_obs", "honaker_av_fit", "honaker_spt_label",
        "honaker_M_F213_0", "honaker_M_F213_0_zpcal",
        "fwhm_F213_as", "ellip_F213", "fwhm_F158_as", "ellip_F158",
        "peak_snr_F062", "peak_snr_F106", "dpos_158_213_mas", "dpos_106_213_mas",
        "wht_ratio_F158", "wht_ratio_F213", "nan_frac_wide",
        "bright_nbr_sep_as", "bright_nbr_dmag", "bright_nbr_id",
        "auto_grade", "auto_flags", "visual_grade", "visual_note",
    ]
    vet[save_cols].to_csv(TABLE_DIR / "phase7_young_L_pmo_30_vetted.csv", index=False)
    vsum = {
        "n_inspected": int(len(vet)),
        "visual_grade_counts": vet["visual_grade"].value_counts().to_dict(),
        "tier1_gold_outside_jwst": int(((vet["visual_grade"] == "Tier1_Gold") & (~vet["in_jwst_footprint"])).sum()),
        "tier1_gold_inside_jwst": int(((vet["visual_grade"] == "Tier1_Gold") & (vet["in_jwst_footprint"])).sum()),
        "median_fwhm_F213_gold_as": round(float(vet.loc[vet["visual_grade"] == "Tier1_Gold", "fwhm_F213_as"].median()), 3),
        "median_ellip_F213_gold": round(float(vet.loc[vet["visual_grade"] == "Tier1_Gold", "ellip_F213"].median()), 3),
        "demoted_caution_ids": vet.loc[vet["visual_grade"] == "Tier2_Caution", "source_id"].astype(int).tolist(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase7_vetting_summary.json").write_text(json.dumps(vsum, indent=2))

    # Save 3 crisp 10-row x 7-col visual vetting galleries!
    chunks = [
        (0, 10, "fig12a_young_L_pmo_vet_01_10.png", "Brand-New Young L0–L6 PMO Cutout Vetting — Part 1 of 3 (Ranks #01–#10, F213 = 20.93–21.93 AB)"),
        (10, 20, "fig12b_young_L_pmo_vet_11_20.png", "Brand-New Young L0–L6 PMO Cutout Vetting — Part 2 of 3 (Ranks #11–#20, F213 = 22.07–22.86 AB)"),
        (20, 30, "fig12c_young_L_pmo_vet_21_30.png", "Brand-New Young L0–L6 PMO Cutout Vetting — Part 3 of 3 (Ranks #21–#30, F213 = 22.96–23.88 AB)"),
    ]
    for i0, i1, fname, ttl in chunks:
        sub_c = vet.iloc[i0:i1].reset_index(drop=True)
        if len(sub_c) > 0:
            save_gallery_chunk(sub_c, stamps, wide_stamps, FIG_DIR / fname, ttl, rank_start=i0 + 1, half=half, wide_half=wide_half)

    print(f"\n=== PHASE 7 CUTOUT GENERATION COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
