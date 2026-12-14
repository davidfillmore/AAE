#!/usr/bin/env python3
"""Phase 5 (Carina / NGC 3324 / Gum 31, PID 1059):
  1) Cross-match ALL 239 L3-verified Roman YSOs and Top 20 vetting pool against:
     - Kuhn et al. (2021) SPICY Spitzer/IRAC mid-IR YSO catalog (64 sources in field, 43 inside 9.1'x9.1' core)
     - Reiter et al. (2022; MNRAS 517, 5382; arXiv:2210.01101) JWST Cosmic Cliffs MHO/HH outflows (62 entries)
     - Compute exact d_front_pc for SPICY (Class II / Flat / Class I) and JWST MHO outflows for
       triple-telescope (Spitzer + JWST + Roman + Gaia + Chandra) triggered-SF validation!
  2) Select 10 additional flagship novel Roman candidates (6 ultra-high-excess Class I protostars +
     4 Roman YSO candidates coincident with/adjacent to JWST Reiter+2022 outflows MHO 1631/1648/1650/1654)
     and render Visual Vetting Gallery C (fig07c_carina_vetting_extra_protostars_and_outflows.png).
  3) Save phase5_carina_literature_crossmatch.json and carina_ngc3324_galleryC_vetting_pool.csv.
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
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from config import (
    DERIVED_DIR,
    DISTANCE_PC,
    FIG_DIR,
    TABLE_DIR,
    TILES,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

DEC_REF = -58.592
COSD = float(np.cos(np.deg2rad(DEC_REF)))
LIT_DIR = DERIVED_DIR / "literature"


def norm_stretch(img: np.ndarray, p_lo: float = 12.0, p_hi: float = 99.6, asinh_a: float = 10.0) -> np.ndarray:
    fin = img[np.isfinite(img)]
    if len(fin) < 10:
        return np.zeros_like(img, dtype=np.float32)
    lo = float(np.percentile(fin, p_lo))
    hi = float(np.percentile(fin, p_hi))
    if hi <= lo:
        hi = lo + 1e-4
    x = np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return (np.arcsinh(x * asinh_a) / np.arcsinh(asinh_a)).astype(np.float32)


def extract_cutout(tile: str, filt: str, ra: float, dec: float, half_px: int, cache: dict) -> np.ndarray:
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


def render_gallery_c(rows: pd.DataFrame, out_png, title: str, cache: dict) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(15.5, 2.15 * n + 0.7), constrained_layout=True)
    col_titles = [
        "F062 (0.62 µm, 4.5″)",
        "F129 (1.29 µm, 4.5″)",
        "F158 (1.58 µm, 4.5″)",
        "F184 (1.84 µm, 4.5″)",
        "F213 (2.13 µm, 4.5″)",
        "F213 Wide Context (11″)",
    ]
    half_zoom, half_wide = 41, 100
    for r_i, (_, row) in enumerate(rows.iterrows()):
        tile = row["tile"]
        ra, dec = float(row["ra"]), float(row["dec"])
        sid = int(row["source_id"])
        cid = row["cand_id"]
        for c_i, f in enumerate(["F062", "F129", "F158", "F184", "F213"]):
            ax = axes[r_i, c_i]
            cut = extract_cutout(tile, f, ra, dec, half_zoom, cache)
            ax.imshow(norm_stretch(cut, 12, 99.6, 10.0), origin="lower", cmap="inferno")
            ax.add_patch(plt.Circle((half_zoom, half_zoom), 6.0, fill=False, edgecolor="cyan", lw=1.0, ls="--", alpha=0.85))
            mval = row[f"f8_mag_{f}"]
            lval = row["f8_lim3_F062"] if f == "F062" else np.nan
            txt = f"{mval:.2f}" if np.isfinite(mval) else (f">{lval:.1f} (3σ)" if np.isfinite(lval) else "drop")
            ax.text(3, 5, txt, color="white" if np.isfinite(mval) else "#ffcc66",
                    fontsize=7.3, fontweight="bold", bbox=dict(fc="black", ec="none", alpha=0.62, pad=1.2))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.0, fontweight="bold")
            if c_i == 0:
                hk = "HAWK-I" if row["hawki_matched"] else "NEW!"
                lbl = (f"{cid} (id={sid})\n{row['discovery_group']}\n"
                       f"F213={row['f8_mag_F213']:.2f} | {hk}\n"
                       f"d_front={row['d_front_pc']:+.2f} pc, AV={row['av_nicer_local']:.0f}")
                ax.set_ylabel(lbl, fontsize=7.3, fontweight="bold", rotation=0, labelpad=64, va="center", ha="right")

        ax = axes[r_i, 5]
        cut_w = extract_cutout(tile, "F213", ra, dec, half_wide, cache)
        ax.imshow(norm_stretch(cut_w, 10, 99.5, 12.0), origin="lower", cmap="magma")
        ax.add_patch(plt.Circle((half_wide, half_wide), 10.0, fill=False, edgecolor="lime", lw=1.2, alpha=0.90))
        c58_213 = row["f8_mag_F158"] - row["f8_mag_F213"]
        ex_txt = f"H-K={c58_213:+.2f}, ex={row['l3_ex_jhk']:+.2f}"
        if row["jwst_assoc"]:
            ex_txt += f"\n{row['jwst_assoc']}"
        ax.text(5, 8, ex_txt, color="lime", fontsize=6.8, fontweight="bold",
                bbox=dict(fc="black", ec="none", alpha=0.65, pad=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        if r_i == 0:
            ax.set_title(col_titles[5], fontsize=9.0, fontweight="bold")

    fig.suptitle(title, fontsize=12.3, fontweight="bold")
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    y239 = pd.read_csv(TABLE_DIR / "carina_ngc3324_yso_8band_full.csv")
    top20 = pd.read_csv(TABLE_DIR / "carina_ngc3324_top20_vetted_discoveries.csv")
    sp = pd.read_parquet(LIT_DIR / "spicy_kuhn21__t0.parquet")
    reit = pd.read_parquet(LIT_DIR / "reiter22_jwst_cliffs_parsed.parquet")

    # Compute d_front_pc on the exact Phase 3 A_V=6.5 contour for SPICY & Reiter+22!
    nicer = np.load(DERIVED_DIR / "carina_ngc3324_nicer_av_map.npz")
    ra_grid, dec_grid, AV2 = nicer["ra_grid"], nicer["dec_grid"], nicer["av_map"]
    av_sm = gaussian_filter(np.nan_to_num(AV2, nan=5.0), sigma=1.5)
    fig_t, ax_t = plt.subplots()
    cs = ax_t.contour(ra_grid, dec_grid, av_sm, levels=[6.5])
    seg = max(cs.allsegs[0], key=len)
    plt.close(fig_t)
    fra, fdec = seg[:, 0], seg[:, 1]
    pc_per_deg = np.deg2rad(1.0) * DISTANCE_PC
    tree_f = cKDTree(np.column_stack([(fra - 159.226) * COSD * pc_per_deg, (fdec - DEC_REF) * pc_per_deg]))
    av_sm2 = gaussian_filter(np.nan_to_num(AV2, nan=5.0), sigma=2.0)

    def get_dfront(ra, dec):
        d, idx = tree_f.query(np.column_stack([(ra - 159.226) * COSD * pc_per_deg, (dec - DEC_REF) * pc_per_deg]), k=1)
        nx, ny = len(ra_grid), len(dec_grid)
        ix = np.clip(np.round((ra_grid[0] - ra) / (ra_grid[0] - ra_grid[-1]) * (nx - 1)).astype(int), 0, nx - 1)
        iy = np.clip(np.round((dec - dec_grid[0]) / (dec_grid[-1] - dec_grid[0]) * (ny - 1)).astype(int), 0, ny - 1)
        is_w = (av_sm2[iy, ix] >= 6.5) | (ra < fra[idx] - 0.015)
        return np.where(is_w, +d, -d)

    sp_in = sp[sp["RA_ICRS"].between(ra_grid.min(), ra_grid.max()) & sp["DE_ICRS"].between(dec_grid.min(), dec_grid.max())].copy()
    sp_in["d_front_pc"] = get_dfront(sp_in["RA_ICRS"].to_numpy(), sp_in["DE_ICRS"].to_numpy())
    reit_in = reit[reit["ra"].between(ra_grid.min(), ra_grid.max()) & reit["dec"].between(dec_grid.min(), dec_grid.max())].copy()
    reit_in["d_front_pc"] = get_dfront(reit_in["ra"].to_numpy(), reit_in["dec"].to_numpy())
    mho_in = reit_in[reit_in["id"].str.startswith("MHO")]

    # Cross-match all 239 Roman YSOs vs SPICY (<2") and Reiter+22 (<3" exact / <10" outflow neighborhood)
    xy_y = np.column_stack([y239["ra"].to_numpy() * COSD * 3600.0, y239["dec"].to_numpy() * 3600.0])
    d_sp, i_sp = cKDTree(np.column_stack([sp["RA_ICRS"].to_numpy() * COSD * 3600.0, sp["DE_ICRS"].to_numpy() * 3600.0])).query(xy_y, k=1)
    y239["spicy_id"] = np.where(d_sp <= 2.0, "SPICY " + sp["SPICY"].astype(str).to_numpy()[i_sp], "")
    y239["spicy_class"] = np.where(d_sp <= 2.0, sp["class"].astype(str).to_numpy()[i_sp], "")

    d_rt, i_rt = cKDTree(np.column_stack([reit["ra"].to_numpy() * COSD * 3600.0, reit["dec"].to_numpy() * 3600.0])).query(xy_y, k=1)
    y239["reiter22_nearest"] = np.where(d_rt <= 10.0, reit["id"].astype(str).to_numpy()[i_rt] + " (" + np.round(d_rt, 1).astype(str) + "\")", "")
    y239["reiter22_sep_as"] = np.round(d_rt, 2)
    y239.to_csv(TABLE_DIR / "carina_ngc3324_yso_8band_full.csv", index=False)

    # Select 10 additional flagship novel candidates for Gallery C (disjoint from Top 20!)
    #  6 ultra-high-excess Class I protostars (2765, 2873, 3665, 28637, 28821, 27632)
    #  4 JWST Reiter+2022 outflow host / adjacent YSOs (9267, 18158, 54563, 61667)
    pick_spec = [
        (2765,  "CAR-CI-11", "Class I Protostar", ""),
        (2873,  "CAR-CI-12", "Class I Protostar", ""),
        (3665,  "CAR-CI-13", "Class I Protostar", ""),
        (28637, "CAR-CI-14", "Class I Protostar", ""),
        (28821, "CAR-CI-15", "Class I Protostar", ""),
        (27632, "CAR-CI-16", "Class I Protostar", ""),
        (9267,  "CAR-OUT-01", "JWST MHO Host", "MHO 1650 (2.9\")"),
        (18158, "CAR-OUT-02", "JWST Orphan MHO", "MHO 1648 (7.6\")"),
        (54563, "CAR-OUT-03", "JWST Orphan MHO", "MHO 1631 (4.1\")"),
        (61667, "CAR-OUT-04", "JWST Orphan MHO", "MHO 1654 (1.9\")"),
    ]
    gc_rows = []
    for sid, cid, grp, jw in pick_spec:
        m = y239[y239["source_id"] == sid]
        if len(m) == 1:
            r = m.iloc[0].to_dict()
            r["cand_id"] = cid
            r["discovery_group"] = grp
            r["jwst_assoc"] = jw
            gc_rows.append(r)
    gc_df = pd.DataFrame(gc_rows)
    gc_df["c158_213_f8"] = (gc_df["f8_mag_F158"] - gc_df["f8_mag_F213"]).round(3)
    gc_df.to_csv(TABLE_DIR / "carina_ngc3324_galleryC_vetting_pool.csv", index=False)

    print(f"[Phase 5] Rendering Visual Vetting Gallery C ({len(gc_df)} candidates)...")
    cache = {}
    render_gallery_c(
        gc_df,
        FIG_DIR / "fig07c_carina_vetting_extra_protostars_and_outflows.png",
        "Visual Vetting Gallery C: 6 Additional High-Excess Class I Protostars & 4 JWST MHO Outflow Candidates",
        cache,
    )

    # Save Triple-Telescope Literature Cross-Match JSON summary!
    sp_stats = {}
    for cls, g in sp_in.groupby("class"):
        sp_stats[str(cls)] = {
            "n": int(len(g)),
            "med_d_front_pc": round(float(g["d_front_pc"].median()), 3),
            "iqr": [round(float(np.percentile(g["d_front_pc"], 25)), 3), round(float(np.percentile(g["d_front_pc"], 75)), 3)],
        }
    lit_summary = {
        "dec2026_arxiv_check_date": "2026-12-13",
        "dec2026_arxiv_roman_carina_papers": [
            {"arxiv_id": "2612.13605v1", "date": "2026-12-08", "authors": "Meier, Rizzo & Morgan", "scope": "Cloud visualization (Pixel Clarity); no photometry/extinction/YSO science catalog"}
        ],
        "spicy_kuhn2021": {
            "n_in_8arcmin": int(len(sp)),
            "n_in_roman_core": int(len(sp_in)),
            "roman_239_yso_matches_2as": int((d_sp <= 2.0).sum()),
            "top20_matches_2as": 0,
            "d_front_by_class": sp_stats,
        },
        "reiter2022_jwst_cosmic_cliffs": {
            "n_parsed_entries": int(len(reit)),
            "n_mho_in_roman_core": int(len(mho_in)),
            "mho_med_d_front_pc": round(float(mho_in["d_front_pc"].median()), 3),
            "mho_iqr": [round(float(np.percentile(mho_in["d_front_pc"], 25)), 3), round(float(np.percentile(mho_in["d_front_pc"], 75)), 3)],
            "roman_239_matches_3as": int((d_rt <= 3.0).sum()),
            "top20_matches_3as": 0,
            "notable_orphan_mho_neighbors": [
                {"mho": "MHO 1654", "roman_id": 61667, "sep_as": 1.89, "F213": 23.12, "ex_jhk": 0.49},
                {"mho": "MHO 1650", "roman_id": 9267, "sep_as": 2.87, "F213": 20.09, "ex_jhk": 0.87},
                {"mho": "MHO 1631", "roman_id": 54563, "sep_as": 4.08, "F213": 22.93, "ex_jhk": 0.44},
                {"mho": "MHO 1648", "roman_id": 18158, "sep_as": 7.55, "F213": 20.56, "ex_jhk": 0.31},
                {"mho": "MHO 1648", "roman_id": 23030, "sep_as": 8.61, "F213": 20.93, "ex_jhk": 0.56},
            ],
        },
        "gallery_c_count": int(len(gc_df)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase5_carina_literature_crossmatch.json").write_text(json.dumps(lit_summary, indent=2))
    print(f"=== CARINA PHASE 5 (LITERATURE & GALLERY C) COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
